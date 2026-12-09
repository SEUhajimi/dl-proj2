"""GRPO training of a LoRA adapter on Qwen2.5-0.5B-Instruct (minimal, self-contained implementation).

Per step:
  1. take P training questions, sample G completions each (temperature T, <= max_completion_tokens)
  2. reward each completion (default: 1.0 correct, 0.1 formatted-but-wrong, 0.0 otherwise)
  3. group-normalized advantage  A_i = (r_i - mean_group) / (std_group + eps)
  4. loss = -mean_seq[ mean_tok( A_i * ratio_t ) ] + beta * KL_k3(policy || frozen base)
     (one gradient step per batch of samples, so ratio = exp(logp - logp.detach()) = 1 but carries the gradient)
The frozen reference model is the base model itself, obtained by disabling the adapter.
"""
import json, math, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel
# (p2lib is inlined above this line when the script is built for Kaggle)

CFG = dict(
    run_name="e1_baseline",
    template="C",
    lora_r=8, lora_alpha=16, lora_targets=["q_proj", "v_proj"], lora_dropout=0.0,
    init_adapter=None,             # path to an adapter to start from (e.g. SFT warm start)
    group_size=4,                  # G completions per question
    prompts_per_step=8,            # P questions per optimizer step  -> P*G completions
    max_completion_tokens=64,
    temperature=1.0,
    beta=0.04,                     # KL penalty
    lr=5e-5, weight_decay=0.0, warmup_steps=10, grad_clip=1.0,
    epochs=1,
    reward="starter",              # "starter": 1 / 0.1 / 0
    difficulty_weights=None,       # e.g. {"easy":1,"medium":1,"hard":2} -> sampling weights (curriculum / reweighting)
    micro_batch=8,                 # sequences per forward/backward chunk
    eval_every=75,
    max_steps=None,                # cap on optimizer steps (smoke tests)
    loss_type="grpo",              # "grpo": (r-mean)/std, per-sequence token mean | "dapo": (r-mean)/std, token-level
                                   # mean over the whole batch (Yu et al. 2025) | "dr_grpo" (Liu et al. 2025):
                                   # r-mean (no std), token sum / max_completion_tokens (no length normalisation)
    oversample=1,                  # dynamic sampling (DAPO): draw oversample*P questions, train only on groups whose
                                   # rewards are not all equal (up to P groups); 1 = off
    gen_chunk=None,                # prompts per generate() call (None = all at once)
    focus_file=None,               # online difficulty filtering: json from pass_rate.py; train only on questions whose
    focus_max=0.999,               # sampled pass rate <= focus_max (groups that are not all correct carry the signal)
    seed=0,
)
CFG.update(globals().get("CFG_OVERRIDES", {}))
print("CONFIG:", json.dumps(CFG), flush=True)

OUT = os.environ.get("P2_OUT") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "outputs")
os.makedirs(OUT, exist_ok=True)
random.seed(CFG["seed"]); np.random.seed(CFG["seed"]); torch.manual_seed(CFG["seed"])
device = get_device()
if device == "cuda":
    amp = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
else:
    amp = None                      # MPS / CPU: plain fp32
print("device:", device_name(), amp, flush=True)


def autocast():
    import contextlib
    return torch.autocast("cuda", dtype=amp) if amp is not None else contextlib.nullcontext()

# ---------------------------------------------------------------- model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to(device)
base.config.use_cache = True
if CFG["init_adapter"]:
    model = PeftModel.from_pretrained(base, CFG["init_adapter"], is_trainable=True)
else:
    model = get_peft_model(base, LoraConfig(r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"],
                                            target_modules=CFG["lora_targets"], lora_dropout=CFG["lora_dropout"],
                                            bias="none", task_type="CAUSAL_LM"))
n_trainable = count_trainable(model)
print(f"trainable params: {n_trainable:,}", flush=True)
assert n_trainable <= 1_000_000, "over the 1M trainable-parameter limit"
# Reference policy for the KL term = the policy at the start of GRPO.
# Fresh LoRA (B = 0) -> identical to the base model -> just disable the adapter.
# Warm-started (SFT) adapter -> snapshot its weights and swap them in when computing reference log-probs.
import contextlib
_lora = [p for p in model.parameters() if p.requires_grad]
_ref_snapshot = [p.detach().clone() for p in _lora] if CFG["init_adapter"] else None


@contextlib.contextmanager
def reference_policy():
    if _ref_snapshot is None:
        with model.disable_adapter():
            yield
        return
    cur = [p.data.clone() for p in _lora]
    for p, r in zip(_lora, _ref_snapshot):
        p.data.copy_(r)
    try:
        yield
    finally:
        for p, c in zip(_lora, cur):
            p.data.copy_(c)


EOS_IDS = {tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.convert_tokens_to_ids("<|endoftext|>")}

# ---------------------------------------------------------------- data
train = load_split("train"); val = load_split("validation"); test = load_split("test")
if CFG["focus_file"]:
    _pr = {e["expression"]: e["pass_rate"] for e in json.load(open(CFG["focus_file"]))}
    train = [r for r in train if _pr.get(r["expression"], 0.0) <= CFG["focus_max"]]
    print(f"focus: {len(train)} train questions with pass rate <= {CFG['focus_max']}", flush=True)
P, G = CFG["prompts_per_step"], CFG["group_size"]


def epoch_order(epoch):
    rng = random.Random(CFG["seed"] + epoch)
    if CFG["difficulty_weights"]:
        w = [CFG["difficulty_weights"][r["difficulty"]] for r in train]
        return rng.choices(range(len(train)), weights=w, k=len(train))
    idx = list(range(len(train))); rng.shuffle(idx); return idx


PQ = P * CFG["oversample"]          # questions drawn per step
steps_per_epoch = len(train) // PQ
total_steps = steps_per_epoch * CFG["epochs"]
if CFG["max_steps"]:
    total_steps = min(total_steps, CFG["max_steps"])


# ---------------------------------------------------------------- reward
def reward_fn(text, answer):
    pred = parse_answer(text)
    if CFG["reward"] == "starter":
        return 1.0 if pred == answer else (0.1 if pred is not None else 0.0)
    if CFG["reward"] == "binary":
        return 1.0 if pred == answer else 0.0
    raise ValueError(CFG["reward"])


# ---------------------------------------------------------------- helpers
def completion_logprobs(m, seqs, attn, n_comp):
    """log p(token) for the last n_comp positions of each sequence."""
    pos = (attn.cumsum(-1) - 1).clamp(min=0)          # same position ids as generate() uses with left padding
    with autocast():
        logits = m(input_ids=seqs, attention_mask=attn, position_ids=pos, use_cache=False,
                   logits_to_keep=n_comp + 1).logits[:, :-1].float()
    tgt = seqs[:, -n_comp:]
    return torch.gather(F.log_softmax(logits, -1), 2, tgt.unsqueeze(-1)).squeeze(-1)


opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CFG["lr"],
                        weight_decay=CFG["weight_decay"])
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / CFG["warmup_steps"]) *
                                          0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and amp == torch.float16))

log, val_log = [], []


best = {"overall": -1.0, "step": None}


def run_val(step):
    s, recs = evaluate(model, tokenizer, val, template=CFG["template"])
    print_summary(f"val step {step}", s)
    val_log.append({"step": step, **s})
    if step > 0 and s["overall"] > best["overall"]:      # model selection on validation (allowed by the rules)
        best.update(overall=s["overall"], step=step)
        model.save_pretrained(f"{OUT}/adapter_best")
        json.dump(recs, open(f"{OUT}/val_records_best.json", "w"), indent=1)
        print(f"  new best val {s['overall']:.3f} at step {step}", flush=True)
    return s, recs


s0, _ = run_val(0)
t_start = time.time()
step = 0
for epoch in range(CFG["epochs"]):
    order = epoch_order(epoch)
    for b in range(steps_per_epoch):
        if step >= total_steps:
            break
        batch = [train[i] for i in order[b * PQ:(b + 1) * PQ]]
        prompts = [build_prompt(tokenizer, r["expression"], CFG["template"]) for r in batch]

        # 1) sample G completions per prompt
        model.eval()
        tokenizer.padding_side = "left"
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        gens, gc = [], CFG["gen_chunk"] or len(batch)          # generate in chunks of prompts (memory)
        with torch.no_grad(), autocast():
            for c in range(0, len(batch), gc):
                gens.append(model.generate(input_ids=enc["input_ids"][c:c + gc], attention_mask=enc["attention_mask"][c:c + gc],
                                           do_sample=True, temperature=CFG["temperature"], top_p=1.0, top_k=0,
                                           repetition_penalty=1.0, max_new_tokens=CFG["max_completion_tokens"],
                                           num_return_sequences=G, pad_token_id=tokenizer.pad_token_id))
        _L = max(g.shape[1] for g in gens)
        gen = torch.cat([F.pad(g, (0, _L - g.shape[1]), value=tokenizer.pad_token_id) for g in gens], 0)
        L_prompt = enc["input_ids"].shape[1]
        comp = gen[:, L_prompt:]
        n_comp = comp.shape[1]
        # completion mask: tokens up to and including the first EOS
        is_eos = torch.zeros_like(comp, dtype=torch.bool)
        for e in EOS_IDS:
            is_eos |= comp == e
        first = torch.where(is_eos.any(1), is_eos.float().argmax(1), torch.full((comp.shape[0],), n_comp, device=device))
        cmask = (torch.arange(n_comp, device=device)[None] <= first[:, None]).float()
        attn = torch.cat([enc["attention_mask"].repeat_interleave(G, 0), cmask.long()], 1)
        texts = tokenizer.batch_decode(comp, skip_special_tokens=True)

        # 2) rewards and group-normalized advantages
        answers = [r["answer"] for r in batch for _ in range(G)]
        rewards = torch.tensor([reward_fn(t, a) for t, a in zip(texts, answers)], device=device)
        rg = rewards.view(len(batch), G)
        zero_adv_frac = (rg.std(1) < 1e-6).float().mean().item()
        acc_all = sum(parse_answer(t) == a for t, a in zip(texts, answers)) / len(texts)
        reward_all = rewards.mean().item()
        if CFG["oversample"] > 1:                      # dynamic sampling: keep up to P informative groups
            keep = [i for i in range(len(batch)) if rg[i].std() > 1e-6][:P]
            if not keep:
                step += 1; sched.step()
                print(f"step {step}: all groups uniform, skipped", flush=True)
                continue
            rows = torch.tensor([i * G + j for i in keep for j in range(G)], device=device)
            gen, attn, cmask, is_eos = gen[rows], attn[rows], cmask[rows], is_eos[rows]
            texts = [texts[i] for i in rows.tolist()]; answers = [answers[i] for i in rows.tolist()]
            rewards_all, rewards = rewards, rewards[rows]
            rg = rg[keep]
        if CFG["loss_type"] == "dr_grpo":
            adv = (rg - rg.mean(1, keepdim=True)).view(-1)
        else:
            adv = ((rg - rg.mean(1, keepdim=True)) / (rg.std(1, keepdim=True) + 1e-4)).view(-1)

        # 3) policy-gradient + KL loss, in micro-batches
        model.train()
        opt.zero_grad(set_to_none=True)
        kl_sum, n_seq = 0.0, gen.shape[0]
        n_tok = cmask.sum().clamp(min=1)
        for s in range(0, n_seq, CFG["micro_batch"]):
            sl = slice(s, s + CFG["micro_batch"])
            lp = completion_logprobs(model, gen[sl], attn[sl], n_comp)
            if CFG["beta"] > 0:
                with torch.no_grad(), reference_policy():
                    ref_lp = completion_logprobs(model, gen[sl], attn[sl], n_comp)
            else:                                     # no KL term (DAPO / Dr. GRPO): skip the reference pass
                ref_lp = lp.detach()
            m = cmask[sl]
            ratio = torch.exp(lp - lp.detach())
            d = ref_lp - lp
            kl = torch.exp(d) - d - 1
            tok_loss = -(ratio * adv[sl, None]) + CFG["beta"] * kl
            if CFG["loss_type"] == "dapo":           # token-level loss: mean over all completion tokens in the batch
                loss = (tok_loss * m).sum() / n_tok
            else:
                if CFG["loss_type"] == "dr_grpo":
                    seq_loss = (tok_loss * m).sum(1) / CFG["max_completion_tokens"]
                else:
                    seq_loss = (tok_loss * m).sum(1) / m.sum(1).clamp(min=1)
                loss = seq_loss.sum() / n_seq
            scaler.scale(loss).backward()
            kl_sum += ((kl * m).sum(1) / m.sum(1).clamp(min=1)).sum().item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], CFG["grad_clip"])
        scaler.step(opt); scaler.update(); sched.step()
        step += 1

        rec = {"step": step, "reward": reward_all, "acc": acc_all, "kl": kl_sum / n_seq,
               "len": cmask.sum(1).mean().item(), "truncated": (~is_eos.any(1)).float().mean().item(),
               "zero_adv_groups": zero_adv_frac, "groups_used": rg.shape[0], "lr": sched.get_last_lr()[0],
               "time": round(time.time() - t_start, 1)}
        log.append(rec)
        if step % 10 == 0 or step == 1:
            print(f"step {step}/{total_steps} reward {rec['reward']:.3f} acc {rec['acc']:.3f} kl {rec['kl']:.4f} "
                  f"len {rec['len']:.1f} trunc {rec['truncated']:.2f} zero-adv {rec['zero_adv_groups']:.2f} "
                  f"({rec['time']:.0f}s)", flush=True)
        if step % CFG["eval_every"] == 0 and step != total_steps:
            run_val(step)

train_time = time.time() - t_start
final, recs = run_val(step)
print(f"training time: {train_time:.0f}s", flush=True)

# ---------------------------------------------------------------- save
name = CFG["run_name"]
model.save_pretrained(f"{OUT}/adapter_{name}")
json.dump({"config": CFG, "trainable_params": n_trainable, "gpu": device_name(),
           "train_time_s": round(train_time), "val_before": s0, "val_after": final, "val_log": val_log,
           "train_log": log}, open(f"{OUT}/log_{name}.json", "w"), indent=1)
json.dump(recs, open(f"{OUT}/val_records_{name}.json", "w"), indent=1)
write_submission(model, tokenizer, test, f"{OUT}/submission_{name}.csv", template=CFG["template"])

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
r = np.array([x["reward"] for x in log]); k = 10
ax[0].plot(r, alpha=0.3); ax[0].plot(np.convolve(r, np.ones(k) / k, mode="valid"))
ax[0].set(xlabel="step", ylabel="mean reward", title=f"training reward ({name})")
ax[1].plot([v["step"] for v in val_log], [v["overall"] for v in val_log], "o-", label="overall")
for d in ("easy", "medium", "hard"):
    ax[1].plot([v["step"] for v in val_log], [v[d] for v in val_log], ".--", label=d)
ax[1].set(xlabel="step", ylabel="val accuracy", title="validation accuracy"); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{OUT}/curves_{name}.png", dpi=110)
for d in ("easy", "medium", "hard"):
    bad = [x for x in recs if x["difficulty"] == d and not x["correct"]][:2]
    for x in bad:
        print(f"   ✗ [{d}] {x['expression']} = {x['answer']} | pred={x['pred']} | "
              + x["output"].strip().replace("\n", " ⏎ ")[:200], flush=True)
print("DONE", flush=True)
