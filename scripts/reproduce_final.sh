#!/bin/bash
# Re-creates the final model from scratch, step by step, with the exact settings of the submitted run
# (about 3 GPU hours on one RTX 4090). Each step writes runs/<name>/ (adapter, logs, validation records).
#
#   bash scripts/reproduce_final.sh            # from the repository root, data/ must contain the competition CSVs
#
# Optional: P2_MODEL=/path/to/Qwen2.5-0.5B-Instruct if the Hugging Face hub is not reachable.
set -e
cd "$(dirname "$0")/.."
export USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-python}
R=$PWD/runs
ALL='["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]'
run() { mkdir -p runs/$1; $PY -u run_job.py "$1" "$2" "$3" 2>&1 | tee runs/$1/log.txt; }

# 1-3) STaR rounds 1-3 with template E: sample 16 completions per train question (T=0.7), keep up to 2 whose final
#      answer equals the train label (standard tens/ones decomposition first), fresh LoRA SFT (all linear layers, r=1)
S='"template":"E","samples_per_q":16,"gen_batch":96,"keep_per_q":2,"rank":"canonical","lora_r":1,"lora_alpha":2,"lora_targets":'"$ALL"',"lr":0.0002,"epochs":2,"batch_size":8,"seed":0'
run p4a_E_r1 sft_rft.py '{"sft":{'"$S"'}}'
run p4b_E_r2 sft_rft.py '{"sft":{'"$S"',"sample_adapter":"'$R'/p4a_E_r1/adapter_sft"}}'
run p4c_E_r3 sft_rft.py '{"sft":{'"$S"',"sample_adapter":"'$R'/p4b_E_r2/adapter_sft"}}'

# 4) SFT on the round-3 data: alpha 8, 4 epochs, hard examples twice
run p6d_E_a8_ep4_hx2 sft_rft.py '{"sft":{"template":"E","sft_data":"'$R'/p4c_E_r3/sft_data.json","repeat":{"hard":2},"lora_r":1,"lora_alpha":8,"lora_targets":'"$ALL"',"lr":0.0002,"epochs":4,"batch_size":8,"seed":0}}'

# 5) GRPO on it (binary reward, dynamic sampling); its best checkpoint samples the next STaR round
run p7a_grpo_p6d grpo_train.py '{"template":"E","init_adapter":"'$R'/p6d_E_a8_ep4_hx2/adapter_sft","group_size":8,"prompts_per_step":8,"max_completion_tokens":128,"micro_batch":8,"temperature":1.0,"beta":0.04,"lr":1e-05,"epochs":3,"reward":"binary","difficulty_weights":{"easy":1,"medium":2,"hard":3},"eval_every":25,"oversample":3,"seed":0}'

# 6) STaR round 4, sampled with the GRPO model
run p8a_E_r4 sft_rft.py '{"sft":{"template":"E","samples_per_q":16,"gen_batch":96,"keep_per_q":2,"rank":"canonical","repeat":{"hard":2},"sample_adapter":"'$R'/p7a_grpo_p6d/adapter_best","lora_r":1,"lora_alpha":8,"lora_targets":'"$ALL"',"lr":0.0002,"epochs":4,"batch_size":8,"seed":0}}'

# 7) final SFT: round-4 data, attention r=1 and MLP r=2 (964,608 LoRA parameters)
run p8b_E_r4_mlp2 sft_rft.py '{"sft":{"template":"E","sft_data":"'$R'/p8a_E_r4/sft_data.json","repeat":{"hard":2},"lora_r":1,"lora_alpha":8,"lora_targets":'"$ALL"',"lora_rank_pattern":{"gate_proj":2,"up_proj":2,"down_proj":2},"lora_alpha_pattern":{"gate_proj":16,"up_proj":16,"down_proj":16},"lr":0.0002,"epochs":4,"batch_size":8,"seed":0}}'

# 8) sampled pass rate of the SFT model on every train question (16 samples, T=1; train labels only)
mkdir -p runs/p11
$PY -u pass_rate.py --adapter $R/p8b_E_r4_mlp2/adapter_sft --template E --k 16 --temperature 1.0 --out $R/p11/pass_rate_p8b.json

# 9) final GRPO, focused on the train questions the SFT model does not always solve (G=16, binary reward)
run p11b_focus_lr1e5 grpo_train.py '{"template":"E","init_adapter":"'$R'/p8b_E_r4_mlp2/adapter_sft","focus_file":"'$R'/p11/pass_rate_p8b.json","group_size":16,"prompts_per_step":8,"oversample":2,"max_completion_tokens":128,"micro_batch":8,"temperature":1.0,"beta":0.1,"lr":1e-05,"reward":"binary","eval_every":10,"epochs":20,"max_steps":120,"seed":0}'

# 10) submission from the best validation checkpoint
$PY predict.py --adapter $R/p11b_focus_lr1e5/adapter_best --template E --out runs/submission.csv
