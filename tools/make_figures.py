"""Figures for the report, from the run logs:  python make_figures.py <runs_dir> <fig_dir>"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]          # validated categorical order (blue, orange, aqua, yellow)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 1.6, "savefig.dpi": 300, "savefig.bbox": "tight"})


def J(run, f=None):
    d = os.path.join(R, run)
    f = f or next(x for x in os.listdir(d) if x.startswith("log_") and x.endswith(".json") and x != "log_sft.json")
    return json.load(open(os.path.join(d, f)))


def smooth(y, k=9):
    y = np.asarray(y, float); k = min(k, len(y))
    return np.convolve(np.pad(y, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")


# 1) the pipeline: validation accuracy per stage ------------------------------------------------------------------
stages = [("Base\n(tpl C)", J("e1_baseline")["val_before"]),
          ("GRPO\nbaseline", J("e1_baseline")["val_after"]),
          ("SFT, self-\ngenerated", J("p2a_sftC", "log_sft.json")["val"]),
          ("STaR r2\n(tpl D)", J("p2d_star2", "log_sft.json")["val"]),
          ("LoRA all-\nlinear r=1", J("p2f_all_r1", "log_sft.json")["val"]),
          ("STaR r3\n(tpl E)", J("p4c_E_r3", "log_sft.json")["val"]),
          ("STaR r4 +\nMLP r=2", J("p8b_E_r4_mlp2", "log_sft.json")["val"]),
          ("+ focused\nGRPO", max(J("p11b_focus_lr1e5")["val_log"], key=lambda v: v["overall"]))]
x = np.arange(len(stages))
fig, ax = plt.subplots(figsize=(6.9, 2.3))
for i, (k, lab) in enumerate([("overall", "overall"), ("easy", "easy"), ("medium", "medium"), ("hard", "hard")]):
    y = [s[1][k] for s in stages]
    ax.plot(x, y, marker="o", ms=4.5, color=C[i], label=lab, zorder=3,
            ls="-" if k == "overall" else "--", lw=2.0 if k == "overall" else 1.2,
            markeredgecolor="white", markeredgewidth=0.8)
ax.set_xticks(x); ax.set_xticklabels([f"{s[0]}\n{s[1]['overall']:.3f}" for s in stages], fontsize=7)
ax.set_ylim(0, 1.04); ax.set_ylabel("validation accuracy")
ax.legend(ncol=4, loc="lower right", fontsize=7)
fig.savefig(os.path.join(OUT, "pipeline.png")); plt.close(fig)

# 2) GRPO from the frozen base: reward rises, hard accuracy and length collapse -------------------------------------
e1 = J("e1_baseline"); tl = e1["train_log"]; vl = e1["val_log"]
fig, axs = plt.subplots(1, 3, figsize=(6.9, 1.9))
st = [r["step"] for r in tl]
axs[0].plot(st, smooth([r["reward"] for r in tl]), color=C[0]); axs[0].set_title("training reward (1 / 0.1 / 0)", fontsize=8)
axs[1].plot(st, smooth([r["len"] for r in tl]), color=C[1]); axs[1].set_title("completion length (tokens)", fontsize=8)
for i, k in enumerate(["easy", "medium", "hard"]):
    axs[2].plot([v["step"] for v in vl], [v[k] for v in vl], marker="o", ms=3.5, color=C[i + 1 if i else 0], label=k)
    axs[2].annotate(k, (vl[-1]["step"], vl[-1][k]), textcoords="offset points", xytext=(0, 5), ha="right",
                    fontsize=6.5, color=INK)
axs[2].set_title("validation accuracy", fontsize=8); axs[2].set_ylim(0, 1.08)
for a in axs:
    a.set_xlabel("GRPO step")
fig.tight_layout(w_pad=1.2)
fig.savefig(os.path.join(OUT, "grpo_baseline.png")); plt.close(fig)

# 3) GRPO on the strong SFT model: validation accuracy per evaluation and the share of uninformative groups ----------
runs = [("g_p8b_E_r4_mlp2", "all questions, G=8, lr 1e-5"), ("g2_p8b_gentle", "all, G=8, lr 3e-6, β 0.1"),
        ("p11b_focus_lr1e5", "focused, G=16, lr 1e-5 (final)"), ("p12a_dapo_focus", "focused, DAPO, 512/step")]
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.1))
for i, (r, lab) in enumerate(runs):
    j = J(r); v = j["val_log"]
    axs[0].plot([e["step"] for e in v], [e["overall"] * 300 for e in v], marker="o", ms=3, color=C[i], label=lab,
                lw=2.0 if "final" in lab else 1.2)
    t = j["train_log"]
    axs[1].plot([e["step"] for e in t], smooth([e["zero_adv_groups"] for e in t], 9), color=C[i], label=lab,
                lw=2.0 if "final" in lab else 1.2)
axs[0].set_ylabel("val. correct (of 300)"); axs[0].set_xlabel("GRPO step")
axs[0].set_yticks([294, 295, 296, 297, 298, 299, 300]); axs[0].set_ylim(293.5, 300)
axs[1].set_ylabel("groups with equal rewards"); axs[1].set_xlabel("GRPO step"); axs[1].set_ylim(0, 1)
axs[1].legend(fontsize=6.5, loc="lower right")
fig.tight_layout(w_pad=1.5)
fig.savefig(os.path.join(OUT, "grpo_sft_start.png")); plt.close(fig)

# 4) pass rate of the SFT model on the training questions (16 samples, temperature 1) --------------------------------
pr = json.load(open(os.path.join(R, "p11", "pass_rate_p8b.json")))
fig, ax = plt.subplots(figsize=(3.3, 1.8))
bins = np.arange(0, 17)
cnt = np.array([sum(round(e["pass_rate"] * 16) == b for e in pr) for b in bins])
ax.bar(bins, cnt, color=C[0], width=0.8)
for b, c in zip(bins, cnt):
    if c:
        ax.annotate(str(c), (b, c), textcoords="offset points", xytext=(0, 2), ha="center", fontsize=6, color=INK)
ax.set_yscale("log"); ax.set_ylim(0.7, 6000); ax.set_xlabel("correct samples out of 16"); ax.set_ylabel("train questions")
fig.savefig(os.path.join(OUT, "pass_rate.png")); plt.close(fig)
print("figures written to", OUT)
