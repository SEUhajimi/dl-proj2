"""Exact inference script for the Kaggle submission.

    python predict.py --adapter <adapter_dir> --template E --out submission.csv

Rules followed: frozen Qwen2.5-0.5B-Instruct + LoRA adapter, one greedy completion per question, at most 128 new
tokens, one fixed prompt template, fixed answer parser (last non-empty line `FINAL: <int>`), no row ID or difficulty
in the prompt, answers taken only from the model's generated text.
Also prints overall / per-difficulty validation accuracy and saves the raw completions.
"""
import argparse, json, os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from p2lib import (MODEL_NAME, load_split, evaluate, print_summary, write_submission, get_device, count_trainable)

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True)
ap.add_argument("--template", default="E")
ap.add_argument("--out", default="submission.csv")
ap.add_argument("--skip_val", action="store_true")
args = ap.parse_args()

torch.manual_seed(0)
dev = get_device()
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to(dev)
model = PeftModel.from_pretrained(base, args.adapter).to(dev)
model.eval()
n_lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
print(f"adapter {args.adapter}  LoRA params {n_lora:,}  template {args.template}  device {dev}", flush=True)
assert n_lora <= 1_000_000

if not args.skip_val:
    s, recs = evaluate(model, tok, load_split("validation"), template=args.template)
    print_summary("validation", s)
    json.dump({"summary": s, "records": recs}, open(os.path.splitext(args.out)[0] + "_val.json", "w"), indent=1)

test = load_split("test")
outs = write_submission(model, tok, test, args.out, template=args.template)
json.dump([{"id": r["id"], "expression": r["expression"], "output": o} for r, o in zip(test, outs)],
          open(os.path.splitext(args.out)[0] + "_test_outputs.json", "w"), indent=1)
print(f"wrote {args.out} ({len(test)} rows)", flush=True)
