#!/bin/bash
# P11: online difficulty filtering for GRPO on the best SFT model (P8b): measure the sampled pass rate on train,
#      then run GRPO only on questions the model still sometimes gets wrong, with larger groups (G=16)
cd /root/autodl-tmp/p2
R=/root/autodl-tmp/p2/runs
export P2_MODEL=/root/autodl-tmp/ms/models/Qwen--Qwen2.5-0.5B-Instruct/snapshots/master USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/p11
/root/miniconda3/bin/python -u pass_rate.py --adapter $R/p8b_E_r4_mlp2/adapter_sft --template E --k 16 --temperature 1.0 --out $R/p11/pass_rate_p8b.json > runs/p11/pass_rate.log 2>&1
wg(){ while ! grep -qE "training time|Traceback" runs/$1/log.txt 2>/dev/null; do sleep 30; done; }
B='{"template":"E","group_size":16,"prompts_per_step":8,"max_completion_tokens":128,"micro_batch":8,"temperature":1.0,"beta":0.1,"reward":"binary","eval_every":10,"oversample":2,"seed":0,"epochs":20,"max_steps":120,"focus_file":"'$R'/p11/pass_rate_p8b.json","init_adapter":"'$R'/p8b_E_r4_mlp2/adapter_sft"'
./run.sh p11a_focus_lr5e6 grpo_train.py "$B"',"lr":5e-06}'; sleep 60; wg p11a_focus_lr5e6
./run.sh p11b_focus_lr1e5 grpo_train.py "$B"',"lr":1e-05}'; sleep 60; wg p11b_focus_lr1e5
