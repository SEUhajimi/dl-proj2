"""P2: SFT warm start by rejection sampling (RFT / STaR-style) — uses only train questions + train answers.

1. The frozen base model samples K completions per training question (fixed template, temperature T).
2. Keep a completion only if its parsed FINAL answer equals the train label (and it is well-formed).
   Up to `keep_per_q` distinct correct completions per question; shortest first.
3. SFT a fresh LoRA adapter on the kept (prompt, completion) pairs; loss only on completion tokens (+ EOS).
4. Evaluate SFT-only on validation and save the adapter (GRPO then starts from it).
"""
import json, math, os, random, time
from collections import Counter
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
# (p2lib is inlined above this line when the script is built for Kaggle)

SFT_CFG = dict(
    template="C",
    samples_per_q=8, sample_temperature=0.7, sample_max_tokens=128, gen_batch=48,
    keep_per_q=2,
    prefer_steps=True,             # rank correct completions: those that show >= 1 worked step (`a op b = c`) first
    rank="steps",                  # "steps": worked steps first, then shortest | "detail": most `=` first (decomposition)
                                   # | "canonical": standard tens/ones split of 2-digit products first
    repeat=None,                   # reweighting, e.g. {"hard": 2}: repeat kept examples of that difficulty
    sft_data=None,                 # reuse an earlier run's sft_data.json (skip rejection sampling)
    extra_data=None,               # list of earlier sft_data.json files merged into this round's data (STaR accumulation)
    strict=False,                  # keep only traces that pass the format checks (_goat and _canonical); no arithmetic check
    lora_rank_pattern=None, lora_alpha_pattern=None,   # per-module rank/alpha (e.g. MLP r=2, attention r=1)
    sample_adapter=None,           # STaR round 2+: sample with this (earlier SFT) adapter instead of the base model
    lora_r=8, lora_alpha=16, lora_targets=["q_proj", "v_proj"],
    lr=2e-4, epochs=2, batch_size=16, warmup_steps=10,
    limit_q=None,                  # smoke tests: use only the first N train questions
    seed=0,
)
SFT_CFG.update(globals().get("CFG_OVERRIDES", {}).get("sft", {}))
print("SFT CONFIG:", json.dumps(SFT_CFG), flush=True)

OUT = os.environ.get("P2_OUT") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "outputs")
os.makedirs(OUT, exist_ok=True)
random.seed(SFT_CFG["seed"]); torch.manual_seed(SFT_CFG["seed"])
_dev = get_device()
_amp = (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16) if _dev == "cuda" else None


def _ac():
    import contextlib
    return torch.autocast("cuda", dtype=_amp) if _amp is not None else contextlib.nullcontext()


tok = AutoTokenizer.from_pretrained(MODEL_NAME)
tok.padding_side = "left"
sft_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to(_dev)
train_rows = load_split("train"); val_rows = load_split("validation")
if SFT_CFG["limit_q"]:
    train_rows = train_rows[:SFT_CFG["limit_q"]]

# ------------------------------------------------------------------ 1) rejection sampling
t0 = time.time()
_reuse = SFT_CFG["sft_data"]
K = SFT_CFG["samples_per_q"]
kept, n_any = [], Counter()
qpb = max(1, SFT_CFG["gen_batch"] // K)          # questions per generate() call
import re as _re
_MUL2 = _re.compile(r"^(\d\d) \* (\d\d)\b")
_MUL1 = _re.compile(r"^(\d\d) \* (\d)\b")


def _canonical(t):
    """Format check only (no arithmetic): a line that starts with a two-digit product is written with the standard
    tens/ones split -- `A * BC = A * B0 + A * C = ...` (2-digit x 2-digit) or `AB * c = A0 * c + B * c = ...`
    (2-digit x 1-digit). Multiples of ten need no split. Traces without such lines pass."""
    for line in t.split("\n"):
        line = line.strip()
        m = _MUL2.match(line)
        if m:
            a, b = m.groups()
            if b[1] != "0" and not line.startswith(f"{a} * {b} = {a} * {b[0]}0 + {a} * {b[1]}"):
                return False
            continue
        m = _MUL1.match(line)
        if m:
            a, c = m.groups()
            if a[1] != "0" and not line.startswith(f"{a} * {c} = {a[0]}0 * {c} + {a[1]} * {c}"):
                return False
    return True

_ADDSUB = _re.compile(r"(\d+) ([+-]) (\d+) = (\d+)(?: ([+-]) (\d+))?")


def _goat(t):
    """Format check only (no arithmetic): every `A +/- B = ...` where B has two or more non-zero digits must continue
    place value by place value, i.e. `A +/- B = C +/- B'` with B' = B without its leading place (template G)."""
    for m in _ADDSUB.finditer(t):
        b = m.group(3)
        if sum(ch != "0" for ch in b) < 2:
            continue
        rest = str(int(b[1:])) if b[1:].strip("0") else None
        if m.group(6) is None or m.group(5) != m.group(2) or m.group(6) != rest:
            return False
    return True



if SFT_CFG["sample_adapter"]:
    from peft import PeftModel
    sft_model = PeftModel.from_pretrained(sft_model, SFT_CFG["sample_adapter"])
    print("sampling with adapter", SFT_CFG["sample_adapter"], flush=True)
sft_model.eval()
for s in range(0, 0 if _reuse else len(train_rows), qpb):
    rows = train_rows[s:s + qpb]
    prompts = [build_prompt(tok, r["expression"], SFT_CFG["template"]) for r in rows]
    enc = tok(prompts, return_tensors="pt", padding=True).to(_dev)
    with torch.no_grad(), _ac():
        gen = sft_model.generate(**enc, do_sample=True, temperature=SFT_CFG["sample_temperature"], top_p=1.0, top_k=0,
                                 repetition_penalty=1.0, max_new_tokens=SFT_CFG["sample_max_tokens"],
                                 num_return_sequences=K, pad_token_id=tok.pad_token_id)
    texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    for qi, r in enumerate(rows):
        good = []
        for t in texts[qi * K:(qi + 1) * K]:
            t = t.strip()
            if parse_answer(t) == r["answer"] and t not in good:
                good.append(t)
        if SFT_CFG["rank"] == "goat":       # template-G format first; drop non-compliant if a compliant one exists
            good.sort(key=lambda t: (not _goat(t), not _canonical(t), -t.count("="), len(t)))
            if SFT_CFG["strict"]:
                good = [t for t in good if _goat(t) and _canonical(t)]
            elif good and _goat(good[0]):
                good = [t for t in good if _goat(t)]
        elif SFT_CFG["rank"] == "canonical":
            good.sort(key=lambda t: (not _canonical(t), -t.count("="), len(t)))   # standard decomposition first
        elif SFT_CFG["rank"] == "detail":
            good.sort(key=lambda t: (-t.count("="), len(t)))       # most detailed (decomposed) first
        elif SFT_CFG["prefer_steps"]:
            good.sort(key=lambda t: (t.count("=") == 0, len(t)))   # with steps first, then shortest
        else:
            good.sort(key=len)
        for t in good[:SFT_CFG["keep_per_q"]]:
            kept.append({"expression": r["expression"], "difficulty": r["difficulty"], "completion": t})
        n_any[r["difficulty"]] += bool(good)
    if (s // qpb) % 25 == 0:
        print(f"  sampled {s + len(rows)}/{len(train_rows)}  kept {len(kept)}  ({time.time() - t0:.0f}s)", flush=True)
sample_time = time.time() - t0
print(f"template-G place-value format in kept traces: {sum(_goat(k['completion']) for k in kept)}/{len(kept)}", flush=True)
if _reuse:
    kept = json.load(open(_reuse))
    for e in {k["expression"]: k for k in kept}.values():
        n_any[e["difficulty"]] += 1
    print(f"reusing {len(kept)} examples from {_reuse}", flush=True)
if SFT_CFG["extra_data"] or SFT_CFG["strict"]:
    for _p in SFT_CFG["extra_data"] or []:
        kept = kept + json.load(open(_p))
    if SFT_CFG["strict"]:
        kept = [k for k in kept if _goat(k["completion"]) and _canonical(k["completion"])]
    _seen, _per, _m = set(), Counter(), []
    for k in kept:                                   # dedupe, at most 2 * keep_per_q traces per question
        if (k["expression"], k["completion"]) in _seen or _per[k["expression"]] >= 2 * SFT_CFG["keep_per_q"]:
            continue
        _seen.add((k["expression"], k["completion"])); _per[k["expression"]] += 1; _m.append(k)
    kept = _m
    n_any = Counter(e["difficulty"] for e in {k["expression"]: k for k in kept}.values())
    print(f"merged/strict data: {len(kept)} examples", flush=True)
cov = {d: n_any[d] / sum(r["difficulty"] == d for r in train_rows) for d in ("easy", "medium", "hard")}
print(f"rejection sampling: {len(kept)} examples, coverage (≥1 correct) {json.dumps(cov)}, {sample_time:.0f}s", flush=True)
json.dump(kept, open(f"{OUT}/sft_data.json", "w"), indent=1)
for d in ("easy", "medium", "hard"):
    ex = [k for k in kept if k["difficulty"] == d][:2]
    for k in ex:
        print(f"   [{d}] {k['expression']}  ->  " + k["completion"].replace("\n", " ⏎ "), flush=True)

# ------------------------------------------------------------------ 2) SFT (always a fresh adapter on the frozen base)
if SFT_CFG["sample_adapter"]:
    sft_model = sft_model.unload()
sft_model = get_peft_model(sft_model, LoraConfig(r=SFT_CFG["lora_r"], lora_alpha=SFT_CFG["lora_alpha"],
                                                 target_modules=SFT_CFG["lora_targets"], lora_dropout=0.0,
                                                 rank_pattern=SFT_CFG["lora_rank_pattern"] or {},
                                                 alpha_pattern=SFT_CFG["lora_alpha_pattern"] or {},
                                                 bias="none", task_type="CAUSAL_LM"))
print(f"SFT trainable params: {count_trainable(sft_model):,}", flush=True)
assert count_trainable(sft_model) <= 1_000_000, "over the 1M trainable-parameter limit"
im_end = tok.convert_tokens_to_ids("<|im_end|>")
examples = []
_rep = SFT_CFG["repeat"] or {}
kept = [k for k in kept for _ in range(_rep.get(k["difficulty"], 1))]
print(f"SFT examples after reweighting: {len(kept)}", flush=True)
for k in kept:
    p_ids = tok(build_prompt(tok, k["expression"], SFT_CFG["template"]), add_special_tokens=False)["input_ids"]
    c_ids = tok(k["completion"], add_special_tokens=False)["input_ids"] + [im_end]
    examples.append((p_ids, c_ids))

opt = torch.optim.AdamW([p for p in sft_model.parameters() if p.requires_grad], lr=SFT_CFG["lr"])
B = SFT_CFG["batch_size"]
n_steps = SFT_CFG["epochs"] * math.ceil(len(examples) / B)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / SFT_CFG["warmup_steps"]) *
                                          0.5 * (1 + math.cos(math.pi * min(s, n_steps) / n_steps)))
scaler = torch.amp.GradScaler("cuda", enabled=(_amp == torch.float16))
t1 = time.time(); step = 0; sft_log = []
sft_model.train()
for ep in range(SFT_CFG["epochs"]):
    random.shuffle(examples)
    for s in range(0, len(examples), B):
        batch = examples[s:s + B]
        L = max(len(p) + len(c) for p, c in batch)
        C = max(len(c) for p, c in batch)                    # longest completion
        ids = torch.full((len(batch), L), tok.pad_token_id); lab = torch.full((len(batch), C), -100)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (p, c) in enumerate(batch):                    # left padding: completions end at the right edge
            x = p + c
            ids[i, L - len(x):] = torch.tensor(x); att[i, L - len(x):] = 1
            lab[i, C - len(c):] = torch.tensor(c)
        ids, lab, att = ids.to(_dev), lab.to(_dev), att.to(_dev)
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        with _ac():                                           # logits only for the last C+1 positions (memory)
            logits = sft_model(input_ids=ids, attention_mask=att, position_ids=pos,
                               logits_to_keep=C + 1).logits[:, :-1].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lab.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for p in sft_model.parameters() if p.requires_grad], 1.0)
        scaler.step(opt); scaler.update(); sched.step(); step += 1
        sft_log.append(loss.item())
        if step % 50 == 0 or step == 1:
            print(f"  sft step {step}/{n_steps} loss {loss.item():.4f}", flush=True)
sft_time = time.time() - t1

s_sft, recs_sft = evaluate(sft_model, tok, val_rows, template=SFT_CFG["template"])
print_summary("SFT-only", s_sft)
sft_model.save_pretrained(f"{OUT}/adapter_sft")
json.dump({"config": SFT_CFG, "n_examples": len(kept), "coverage": cov, "sample_time_s": round(sample_time),
           "sft_time_s": round(sft_time), "val": s_sft, "loss": sft_log}, open(f"{OUT}/log_sft.json", "w"), indent=1)
json.dump(recs_sft, open(f"{OUT}/val_records_sft.json", "w"), indent=1)

del sft_model, opt
import gc; gc.collect()
if _dev == "cuda":
    torch.cuda.empty_cache()
# GRPO (grpo_train.py, appended after this file) starts from this adapter
CFG_OVERRIDES = {**globals().get("CFG_OVERRIDES", {}), "init_adapter": f"{OUT}/adapter_sft"}
