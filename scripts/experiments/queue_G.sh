#!/bin/bash
# Template G (Goat-style place-value addition/subtraction): round 1 sampled with the P7a model (base model rarely follows G), rounds 2-3 STaR (P6d SFT recipe) -> GRPO
cd /root/autodl-tmp/p2
R=/root/autodl-tmp/p2/runs
ALL='["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]'
S='"template":"G","samples_per_q":16,"gen_batch":96,"keep_per_q":2,"rank":"canonical","repeat":{"hard":2},"lora_r":1,"lora_alpha":8,"lora_targets":'"$ALL"',"lr":0.0002,"epochs":4,"batch_size":8,"seed":0'
G='{"template":"G","group_size":8,"prompts_per_step":8,"max_completion_tokens":128,"micro_batch":8,"temperature":1.0,"beta":0.04,"lr":1e-05,"epochs":3,"reward":"binary","difficulty_weights":{"easy":1,"medium":2,"hard":3},"eval_every":25,"oversample":3,"seed":0'
ws(){ while ! grep -qE "SFT-only|Traceback" runs/$1/log.txt 2>/dev/null; do sleep 30; done; }
wg(){ while ! grep -qE "training time|Traceback" runs/$1/log.txt 2>/dev/null; do sleep 30; done; }
./run.sh p9a_G_r1 sft_rft.py '{"sft":{'"$S"',"sample_adapter":"'$R'/p7a_grpo_p6d/adapter_best"}}'; sleep 60; ws p9a_G_r1
./run.sh p9b_G_r2 sft_rft.py '{"sft":{'"$S"',"sample_adapter":"'$R'/p9a_G_r1/adapter_sft"}}'; sleep 60; ws p9b_G_r2
./run.sh p9c_G_r3 sft_rft.py '{"sft":{'"$S"',"sample_adapter":"'$R'/p9b_G_r2/adapter_sft"}}'; sleep 60; ws p9c_G_r3
./run.sh g_p9c_G_r3 grpo_train.py "$G"',"init_adapter":"'$R'/p9c_G_r3/adapter_sft"}'; sleep 60; wg g_p9c_G_r3
