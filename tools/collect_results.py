"""Collect every run under a runs/ directory into results/runs.csv and results/runs.md.

    python collect_results.py <runs_dir> <out_dir>

SFT runs: validation accuracy of the SFT adapter, number of SFT examples, sampling + SFT time.
GRPO runs: validation accuracy before GRPO (step 0), at the best evaluation step and at the last step, training time.
"""
import csv, json, os, re, sys

runs_dir, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)


def acc(v):
    return [round(v[k], 3) for k in ("overall", "easy", "medium", "hard")] if v else [None] * 4


def lora_desc(c):
    t = c.get("lora_targets") or []
    short = "all-linear" if len(t) == 7 else ",".join(x.split("_")[0] for x in t)
    rp = c.get("lora_rank_pattern")
    return f"{short} r={c.get('lora_r')}" + (" (MLP r=2)" if rp else "") + f" a={c.get('lora_alpha')}"


rows = []
for name in sorted(os.listdir(runs_dir)):
    d = os.path.join(runs_dir, name)
    if not os.path.isdir(d):
        continue
    sft = os.path.join(d, "log_sft.json")
    if os.path.exists(sft):
        j = json.load(open(sft)); c = j["config"]
        init = os.path.basename(os.path.dirname(c["sample_adapter"])) if c.get("sample_adapter") else (
            "reuse " + os.path.basename(os.path.dirname(c["sft_data"])) if c.get("sft_data") else "base")
        rows.append(dict(run=name, kind="SFT", template=c["template"], start=init, lora=lora_desc(c),
                         settings=f"rank={c.get('rank')} k={c.get('samples_per_q')} ep={c['epochs']} lr={c['lr']}"
                                  + (f" repeat={c['repeat']}" if c.get("repeat") else ""),
                         n_examples=j.get("n_examples"),
                         val_start=None, val=acc(j["val"]), val_last=None,
                         time_s=(j.get("sample_time_s") or 0) + (j.get("sft_time_s") or 0)))
    for f in os.listdir(d):
        if f.startswith("log_") and f.endswith(".json") and f != "log_sft.json":
            j = json.load(open(os.path.join(d, f))); c = j["config"]
            vl = j.get("val_log") or []
            if not vl:
                continue
            best = max(vl[1:] or vl, key=lambda v: (round(v["overall"], 4), -v["step"]))
            init = os.path.basename(os.path.dirname(c["init_adapter"])) if c.get("init_adapter") else "base"
            lora = lora_desc(c) if not c.get("init_adapter") else "(from start adapter)"
            rows.append(dict(run=name, kind="GRPO", template=c["template"], start=init, lora=lora,
                             settings=f"G={c['group_size']} P={c['prompts_per_step']} lr={c['lr']} beta={c['beta']} "
                                      f"reward={c['reward']} tok={c['max_completion_tokens']} "
                                      f"loss={c.get('loss_type', 'grpo')} os={c.get('oversample', 1)}"
                                      + (" focus" if c.get("focus_file") else "")
                                      + (f" w={c['difficulty_weights']}" if c.get("difficulty_weights") else "")
                                      + f" best@{best['step']}",
                             n_examples=j.get("trainable_params"),
                             val_start=acc(vl[0]), val=acc(best), val_last=acc(vl[-1]),
                             time_s=j.get("train_time_s")))

with open(os.path.join(out_dir, "runs.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "kind", "template", "start", "lora", "settings", "n_sft_examples_or_params",
                "val_start", "val_best_or_sft (overall/easy/medium/hard)", "val_last", "time_s"])
    for r in rows:
        w.writerow([r["run"], r["kind"], r["template"], r["start"], r["lora"], r["settings"], r["n_examples"],
                    r["val_start"], r["val"], r["val_last"], r["time_s"]])

fmt = lambda v: "–" if not v or v[0] is None else f"{v[0]:.3f} ({v[1]:.2f}/{v[2]:.2f}/{v[3]:.2f})"
with open(os.path.join(out_dir, "runs.md"), "w") as f:
    f.write("| run | kind | tpl | start | settings | val start | val (best / SFT) | val last | time (s) |\n")
    f.write("|---|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r['run']} | {r['kind']} | {r['template']} | {r['start']} | {r['lora']}; {r['settings']} | "
                f"{fmt(r['val_start'])} | {fmt(r['val'])} | {fmt(r['val_last'])} | {r['time_s']} |\n")
tot = sum(r["time_s"] or 0 for r in rows)
print(f"{len(rows)} runs, total logged GPU time {tot / 3600:.1f} h")
