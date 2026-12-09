"""Shared code for Project 2: data, prompt templates, answer parser, batched greedy evaluation, submission writer."""
import os, re, csv, time, json
from collections import defaultdict

import torch

MODEL_NAME = os.environ.get("P2_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")   # local path on servers without HF access
MAX_NEW_TOKENS = 128            # inference rule: at most 128 new tokens, one greedy completion


# ----------------------------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------------------------
def find_data_dir():
    for d in ["/kaggle/input/nyu-dl-f26-project-2", "/kaggle/input/competitions/nyu-dl-f26-project-2", "data", "../data"]:
        if os.path.exists(os.path.join(d, "train.csv")):
            return d
    for root, _, files in os.walk("/kaggle/input"):
        if "train.csv" in files and "test.csv" in files:
            return root
    raise FileNotFoundError("competition data not found")


def load_split(name, data_dir=None):
    data_dir = data_dir or find_data_dir()
    with open(os.path.join(data_dir, f"{name}.csv")) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if "answer" in r and r["answer"] not in (None, ""):
            r["answer"] = int(r["answer"])
    return rows


# ----------------------------------------------------------------------------------------------------------------------
# Prompt templates (fixed; they never depend on the row id or difficulty)
# ----------------------------------------------------------------------------------------------------------------------
SYSTEM = "You are a helpful assistant."

PROMPTS = {
    # minimal instruction
    "A": "Calculate {expr}.\nEnd your response with a separate line of the form FINAL: <integer>.",
    # step-by-step, order of operations, short lines
    "B": ("Solve the arithmetic problem. Follow the order of operations: parentheses first, then multiplication, "
          "then addition and subtraction from left to right. Write one short line per step, like `a op b = c`. "
          "Do not explain in words.\nThe last line must be FINAL: <integer>.\n\nProblem: {expr}"),
    # B + one fixed worked example (the example from the competition description)
    "C": ("Solve the arithmetic problem. Follow the order of operations: parentheses first, then multiplication, "
          "then addition and subtraction from left to right. Write one short line per step, like `a op b = c`. "
          "Do not explain in words.\nThe last line must be FINAL: <integer>.\n\n"
          "Example:\nProblem: (43 - 17) * 6\n43 - 17 = 26\n26 * 6 = 156\nFINAL: 156\n\nProblem: {expr}"),
    # C + explicit decomposition of two-digit multipliers (scratchpad: tens part + ones part)
    "D": ("Solve the arithmetic problem. Follow the order of operations: parentheses first, then multiplication, "
          "then addition and subtraction from left to right. Write one short line per step. "
          "To multiply by a two-digit number, split it into tens and ones. Do not explain in words.\n"
          "The last line must be FINAL: <integer>.\n\n"
          "Example 1:\nProblem: (43 - 17) * 6\n43 - 17 = 26\n26 * 6 = 156\nFINAL: 156\n\n"
          "Example 2:\nProblem: 47 * 38 - 25\n47 * 38 = 47 * 30 + 47 * 8 = 1410 + 376 = 1786\n"
          "1786 - 25 = 1761\nFINAL: 1761\n\nProblem: {expr}"),
    # D with all worked examples taken from train.csv; also shows the split for two-digit x one-digit products
    "E": ("Solve the arithmetic problem. Follow the order of operations: parentheses first, then multiplication, "
          "then addition and subtraction from left to right. Write one short line per step. "
          "To multiply, split a two-digit number into tens and ones (if both numbers have two digits, split the "
          "second one). Do not explain in words.\nThe last line must be FINAL: <integer>.\n\n"
          "Example 1:\nProblem: 19 * 7\n19 * 7 = 10 * 7 + 9 * 7 = 70 + 63 = 133\nFINAL: 133\n\n"
          "Example 2:\nProblem: (36 - 17) * 4\n36 - 17 = 19\n19 * 4 = 10 * 4 + 9 * 4 = 40 + 36 = 76\nFINAL: 76\n\n"
          "Example 3:\nProblem: 76 * 92 - 36\n76 * 92 = 76 * 90 + 76 * 2 = 6840 + 152 = 6992\n"
          "6992 - 36 = 6956\nFINAL: 6956\n\nProblem: {expr}"),
    # E with a finer split: a two-digit x two-digit product is reduced to two-digit x one-digit products
    # (all worked examples from train.csv)
    "F": ("Solve the arithmetic problem. Follow the order of operations: parentheses first, then multiplication, "
          "then addition and subtraction from left to right. Write one short line per step. "
          "To multiply by a one-digit number, split the two-digit number into tens and ones. "
          "To multiply two two-digit numbers, split the second one into tens and ones and multiply each part "
          "separately. Do not explain in words.\nThe last line must be FINAL: <integer>.\n\n"
          "Example 1:\nProblem: (36 - 17) * 4\n36 - 17 = 19\n19 * 4 = 10 * 4 + 9 * 4 = 40 + 36 = 76\nFINAL: 76\n\n"
          "Example 2:\nProblem: 76 * 92 - 36\n76 * 92 = 76 * 90 + 76 * 2\n"
          "76 * 9 = 70 * 9 + 6 * 9 = 630 + 54 = 684\n76 * 2 = 70 * 2 + 6 * 2 = 140 + 12 = 152\n"
          "6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956\n\nProblem: {expr}"),
    # E + Goat-style term-by-term addition/subtraction (Liu & Low 2023; detailed scratchpads, Lee et al. 2023):
    # add or subtract the second number one place value at a time (all worked examples from train.csv)
    "G": ("Solve the arithmetic problem. Follow the order of operations: parentheses first, then multiplication, "
          "then addition and subtraction from left to right. Write one short line per step. "
          "To multiply, split a two-digit number into tens and ones (if both numbers have two digits, split the "
          "second one). To add or subtract a number with two or more digits, do it one place value at a time "
          "(hundreds, then tens, then ones). Do not explain in words.\nThe last line must be FINAL: <integer>.\n\n"
          "Example 1:\nProblem: 19 * 7\n19 * 7 = 10 * 7 + 9 * 7 = 70 + 63\n70 + 63 = 130 + 3 = 133\nFINAL: 133\n\n"
          "Example 2:\nProblem: (36 - 17) * 4\n36 - 17 = 26 - 7 = 19\n19 * 4 = 10 * 4 + 9 * 4 = 40 + 36\n"
          "40 + 36 = 70 + 6 = 76\nFINAL: 76\n\n"
          "Example 3:\nProblem: 76 * 92 - 36\n76 * 92 = 76 * 90 + 76 * 2 = 6840 + 152\n"
          "6840 + 152 = 6940 + 52 = 6990 + 2 = 6992\n6992 - 36 = 6962 - 6 = 6956\nFINAL: 6956\n\nProblem: {expr}"),
}


def build_prompt(tokenizer, expr, template="B"):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": PROMPTS[template].format(expr=expr)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# ----------------------------------------------------------------------------------------------------------------------
# Answer parser (fixed): the last non-empty line must be `FINAL: <integer>`
# ----------------------------------------------------------------------------------------------------------------------
FINAL_RE = re.compile(r"^\s*FINAL:\s*(-?\d+)\s*\.?\s*$")


def parse_answer(text):
    lines = [l for l in text.strip().split("\n") if l.strip()]
    if not lines:
        return None
    m = FINAL_RE.match(lines[-1].replace("**", "").replace("`", ""))
    return int(m.group(1)) if m else None


# ----------------------------------------------------------------------------------------------------------------------
# Batched greedy generation + evaluation
# ----------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def generate(model, tokenizer, prompts, batch_size=64, max_new_tokens=MAX_NEW_TOKENS, amp_dtype=torch.float16):
    tokenizer.padding_side = "left"
    model.eval()
    outs = []
    # sort by length for less padding, then restore order
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    res = [None] * len(prompts)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        ctx = torch.autocast("cuda", dtype=amp_dtype) if model.device.type == "cuda" else torch.no_grad()
        with ctx:
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                 top_p=None, top_k=None, repetition_penalty=1.0, pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, t in zip(idx, texts):
            res[i] = t
    return res


def evaluate(model, tokenizer, rows, template="B", batch_size=64):
    t0 = time.time()
    prompts = [build_prompt(tokenizer, r["expression"], template) for r in rows]
    outs = generate(model, tokenizer, prompts, batch_size=batch_size)
    per = defaultdict(lambda: [0, 0])
    fmt = 0
    records = []
    for r, o in zip(rows, outs):
        pred = parse_answer(o)
        ok = pred is not None and pred == r["answer"]
        fmt += pred is not None
        per[r["difficulty"]][0] += ok
        per[r["difficulty"]][1] += 1
        records.append({"id": r["id"], "expression": r["expression"], "difficulty": r["difficulty"],
                        "answer": r["answer"], "pred": pred, "correct": ok, "output": o})
    n_ok = sum(v[0] for v in per.values())
    summary = {"template": template, "overall": n_ok / len(rows), "format": fmt / len(rows),
               "seconds": round(time.time() - t0, 1),
               **{d: per[d][0] / per[d][1] for d in ("easy", "medium", "hard") if d in per}}
    return summary, records


def print_summary(tag, s):
    print(f"[{tag}] template={s['template']}  overall={s['overall']:.3f}  easy={s.get('easy', 0):.3f}  "
          f"medium={s.get('medium', 0):.3f}  hard={s.get('hard', 0):.3f}  format={s['format']:.3f}  ({s['seconds']}s)",
          flush=True)


def write_submission(model, tokenizer, test_rows, path, template="B"):
    prompts = [build_prompt(tokenizer, r["expression"], template) for r in test_rows]
    outs = generate(model, tokenizer, prompts)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for r, o in zip(test_rows, outs):
            p = parse_answer(o)
            w.writerow([r["id"], p if p is not None else 0])
    return outs


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def device_name():
    d = get_device()
    return torch.cuda.get_device_name() if d == "cuda" else d


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
