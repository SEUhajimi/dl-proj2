#!/bin/bash
# P12: GRPO with the settings commonly used in the literature, on the best SFT model (P8b):
#   DAPO (Yu et al. 2025): token-level loss, no KL, dynamic sampling, G=16, larger batch (32 prompts x 16 = 512 / step)
#   LoRA Without Regret (Thinking Machines 2025): LoRA LR ~10x full-FT GRPO LR (1e-6) -> 1e-5; rank 1 suffices for RL
#   online difficulty filtering: only train questions the SFT model sometimes gets wrong (from P11 pass rates)
cd /root/autodl-tmp/p2
R=/root/autodl-tmp/p2/runs
wg(){ while ! grep -qE "training time|Traceback" runs/$1/log.txt 2>/dev/null; do sleep 30; done; }
B='{"template":"E","group_size":16,"prompts_per_step":32,"oversample":2,"max_completion_tokens":128,"micro_batch":8,"gen_chunk":8,"temperature":1.0,"reward":"binary","loss_type":"dapo","lr":1e-05,"warmup_steps":3,"eval_every":5,"epochs":50,"max_steps":40,"seed":0,"init_adapter":"'$R'/p8b_E_r4_mlp2/adapter_sft"'
./run.sh p12a_dapo_focus grpo_train.py "$B"',"beta":0.0,"focus_file":"'$R'/p11/pass_rate_p8b.json"}'; sleep 60; wg p12a_dapo_focus
./run.sh p12b_dapo_focus_kl grpo_train.py "$B"',"beta":0.04,"focus_file":"'$R'/p11/pass_rate_p8b.json"}'; sleep 60; wg p12b_dapo_focus_kl
./run.sh p12c_dapo_full grpo_train.py "$B"',"beta":0.0}'; sleep 60; wg p12c_dapo_full
