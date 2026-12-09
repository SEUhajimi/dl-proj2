"""Sampled pass rate of an adapter on train questions (labels from train.csv only), for online difficulty filtering:
    python pass_rate.py --adapter <dir> --template E --k 16 --temperature 1.0 --out pass_rate.json
"""
import argparse, json, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from p2lib import MODEL_NAME, MAX_NEW_TOKENS, load_split, build_prompt, parse_answer, get_device

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True); ap.add_argument("--template", default="E")
ap.add_argument("--k", type=int, default=16); ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--batch", type=int, default=12); ap.add_argument("--out", required=True)
args = ap.parse_args()
torch.manual_seed(0)
dev = get_device()
tok = AutoTokenizer.from_pretrained(MODEL_NAME); tok.padding_side = "left"
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16).to(dev),
                                  args.adapter).to(dev).eval()
train = load_split("train"); out = []; t0 = time.time()
for s in range(0, len(train), args.batch):
    rows = train[s:s + args.batch]
    enc = tok([build_prompt(tok, r["expression"], args.template) for r in rows], return_tensors="pt", padding=True).to(dev)
    with torch.no_grad():
        gen = model.generate(**enc, do_sample=True, temperature=args.temperature, top_p=1.0, top_k=0,
                             max_new_tokens=MAX_NEW_TOKENS, num_return_sequences=args.k, pad_token_id=tok.pad_token_id)
    texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    for i, r in enumerate(rows):
        c = sum(parse_answer(t) == r["answer"] for t in texts[i * args.k:(i + 1) * args.k])
        out.append({"expression": r["expression"], "difficulty": r["difficulty"], "pass_rate": c / args.k})
    if (s // args.batch) % 25 == 0:
        print(f"{s + len(rows)}/{len(train)}  ({time.time() - t0:.0f}s)", flush=True)
json.dump(out, open(args.out, "w"), indent=0)
for d in ["easy", "medium", "hard"]:
    v = [e["pass_rate"] for e in out if e["difficulty"] == d]
    print(f"{d}: mean pass {sum(v) / len(v):.3f}  all-correct {sum(x == 1 for x in v)}/{len(v)}", flush=True)
