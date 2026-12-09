"""E0: frozen Qwen2.5-0.5B-Instruct on the validation set, three prompt templates.
Purpose: base-model accuracy (overall + per difficulty), choose the fixed prompt template, measure generation speed."""
import json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
# (p2lib is inlined above this line when the script is built for Kaggle)

OUT = os.environ.get("P2_OUT") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "outputs")
os.makedirs(OUT, exist_ok=True)
print("device:", device_name(), flush=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to(get_device()).eval()
val = load_split("validation")
print(f"validation: {len(val)} questions", flush=True)

results = {}
for tpl in globals().get("CFG_OVERRIDES", {}).get("templates", ["A", "B", "C"]):
    s, recs = evaluate(model, tokenizer, val, template=tpl)
    print_summary("base", s)
    results[tpl] = s
    json.dump(recs, open(f"{OUT}/e0_val_{tpl}.json", "w"), indent=1)
    # a few failures per difficulty
    for d in ("easy", "medium", "hard"):
        bad = [r for r in recs if r["difficulty"] == d and not r["correct"]][:2]
        for r in bad:
            print(f"   ✗ [{d}] {r['expression']} = {r['answer']} | pred={r['pred']} | "
                  + r["output"].strip().replace("\n", " ⏎ ")[:220], flush=True)
json.dump(results, open(f"{OUT}/e0_summary.json", "w"), indent=1)
