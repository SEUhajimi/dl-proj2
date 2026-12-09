# LoRA + GRPO for integer arithmetic on Qwen2.5-0.5B-Instruct

NYU Deep Learning, Fall 2026, Project 2. Kaggle competition
[`nyu-dl-f26-project-2`](https://www.kaggle.com/competitions/nyu-dl-f26-project-2).

The base model Qwen2.5-0.5B-Instruct is frozen. Only LoRA adapters are trained, with at most 1,000,000
trainable parameters, and GRPO is part of the training. Training uses the 1,800 labeled questions of
`train.csv` only. Validation is used for evaluation and model selection, and the test set is never
used for training or selection. At inference the model writes one greedy completion of at most
128 new tokens from a fixed prompt. A fixed parser reads the answer from the last line,
`FINAL: <integer>`. The report is in [`report/report.pdf`](report/report.pdf).

## Final model and results

| | |
|---|---|
| Base model | `Qwen/Qwen2.5-0.5B-Instruct`, frozen |
| LoRA | all linear layers (`q,k,v,o,gate,up,down`), rank 1 in attention (α 8) and rank 2 in the MLP (α 16); **964,608 trainable parameters** |
| Prompt | template E (`p2lib.PROMPTS["E"]`): order of operations, one step per line, tens/ones split of products, three worked training questions |
| Training | 4 rounds of self-generated SFT (rejection sampling / STaR: the model's own solutions to train questions, kept if the final answer equals the label), then GRPO focused on the 157 train questions the SFT model does not always solve (binary reward, G = 16, lr 1e-5, β 0.1) |
| Validation accuracy | **0.997** overall: easy 1.00, medium 1.00, hard 0.99 (299 / 300) |
| Comparison | frozen base 0.390 (template C) · GRPO baseline 0.503 · SFT-only 0.993 · final 0.997 |
| Kaggle public leaderboard | 0.978. The same 600 test answers were submitted as `g2_P8b`; the final model changes no test answer |
| Hardware | 1 × RTX 4090 D (24 GB). Final pipeline ≈ 3 GPU hours; inference on 600 questions ≈ 30 s |

## 1. Predict with the final adapter (no training)

```bash
git clone https://github.com/SEUhajimi/dplearning-proj2.git && cd dplearning-proj2
pip install -r requirements.txt          # plus a CUDA build of PyTorch
# competition CSVs into data/ (Kaggle API token needed)
kaggle competitions download -c nyu-dl-f26-project-2 -p data && unzip -o data/nyu-dl-f26-project-2.zip -d data
python predict.py --adapter final_adapter --template E --out submission.csv
```

`predict.py` loads the frozen base model and the adapter, then asserts that the LoRA parameters
number at most 1M. It prints the validation accuracy overall and per difficulty, and writes
`submission.csv`. It also saves the raw completions (`*_val.json`, `*_test_outputs.json`). The
committed outputs of this command are in [`submission/`](submission/). If the Hugging Face hub is
not reachable, set `P2_MODEL=/local/path/to/Qwen2.5-0.5B-Instruct`.

## 2. Train the final model from scratch

```bash
bash scripts/reproduce_final.sh
```

The script runs the steps of the final pipeline with the exact settings of the submitted run:
1. Three STaR rounds.
2. SFT on the round-3 data.
3. GRPO on that model.
4. A fourth STaR round, sampled with the GRPO model.
5. SFT with MLP rank 2.
6. Measure the sampled pass rate on train.
7. Focused GRPO.
8. Predict.

Every step writes `runs/<name>/`, which holds the adapter, `log.txt`, a JSON log with the
configuration and training/validation history, and the validation records. Sampling is stochastic,
so a re-run matches the stored numbers only up to a question or two.

## 3. Scripts

| Script | What it does |
|---|---|
| [`p2lib.py`](p2lib.py) | data loading, prompt templates A–G, the answer parser, batched greedy evaluation, the submission writer |
| [`sft_rft.py`](sft_rft.py) | self-generated SFT: sample *k* completions per train question (optionally with an earlier adapter = STaR), keep the correct ones, train a fresh LoRA adapter. Settings in `SFT_CFG` |
| [`grpo_train.py`](grpo_train.py) | our GRPO implementation: group-normalized advantages, k3 KL to a reference, starter/binary reward, dynamic sampling, difficulty weights, DAPO token-level loss, focused training (`focus_file`). Settings in `CFG` |
| [`pass_rate.py`](pass_rate.py) | sampled pass rate of an adapter on every train question (used by focused GRPO) |
| [`predict.py`](predict.py) | the exact inference used for the submission |
| [`e0_base_eval.py`](e0_base_eval.py) | the frozen base model on the validation set with each template |
| [`run_job.py`](run_job.py), [`run.sh`](run.sh) | run one experiment with JSON config overrides: `./run.sh <name> <script> '<json>'` |
| [`scripts/experiments/`](scripts/experiments/) | the queue scripts that ran the experiments of the report, as they were run on the server |
| [`tools/`](tools/) | `collect_results.py` (table of all runs) and `make_figures.py` (report figures), both from `results/` without a GPU |

## 4. Results of all runs

[`results/runs.md`](results/runs.md) lists every run with its settings, its validation accuracy
(overall / easy / medium / hard) and its training time. `results/<run>/` holds the logs of each run:
- `log_*.json`: configuration and training/validation history
- `val_records*.json`: every validation completion
- `log.txt`

For the runs of the final pipeline it also holds the self-generated SFT data (`sft_data.json`).
To regenerate the table and the figures:

```bash
python tools/collect_results.py results results
python tools/make_figures.py results report/figures
```

## Repository layout

| Path | Contents |
|---|---|
| `final_adapter/` | the submitted LoRA adapter (`adapter_config.json`, `adapter_model.safetensors`) |
| `submission/` | `submission.csv` and the raw validation and test completions of the final model |
| `results/` | logs of all runs, `runs.md`, `runs.csv` |
| `report/` | `report.tex`, `refs.bib`, figures, AAAI-21 style files, `report.pdf` |
