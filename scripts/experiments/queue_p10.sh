#!/bin/bash
# P10: template G with format-enforced STaR (rank "goat": keep only place-value add/sub traces when one exists),
#      sampled with the P9c (template-G) model, mixed-rank LoRA (attn r=1, MLP r=2) as in P8b -> GRPO
cd /root/autodl-tmp/p2
R=/root/autodl-tmp/p2/runs
ALL='["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]'
MIX='"lora_rank_pattern":{"gate_proj":2,"up_proj":2,"down_proj":2},"lora_alpha_pattern":{"gate_proj":16,"up_proj":16,"down_proj":16}'
S='"template":"G","samples_per_q":24,"gen_batch":96,"keep_per_q":2,"rank":"goat","repeat":{"hard":2},"lora_r":1,"lora_alpha":8,"lora_targets":'"$ALL"','"$MIX"',"lr":0.0002,"epochs":4,"batch_size":8,"seed":0'
G='{"template":"G","group_size":8,"prompts_per_step":8,"max_completion_tokens":128,"micro_batch":8,"temperature":1.0,"beta":0.04,"lr":1e-05,"epochs":3,"reward":"binary","difficulty_weights":{"easy":1,"medium":2,"hard":3},"eval_every":25,"oversample":3,"seed":0'
ws(){ while ! grep -qE "SFT-only|Traceback" runs/$1/log.txt 2>/dev/null; do sleep 30; done; }
wg(){ while ! grep -qE "training time|Traceback" runs/$1/log.txt 2>/dev/null; do sleep 30; done; }
./run.sh p10a_G_goat sft_rft.py '{"sft":{'"$S"',"sample_adapter":"'$R'/p9c_G_r3/adapter_sft"}}'; sleep 60; ws p10a_G_goat
./run.sh p10b_G_goat_r2 sft_rft.py '{"sft":{'"$S"',"sample_adapter":"'$R'/p10a_G_goat/adapter_sft"}}'; sleep 60; ws p10b_G_goat_r2
./run.sh g_p10b grpo_train.py "$G"',"init_adapter":"'$R'/p10b_G_goat_r2/adapter_sft"}'; sleep 60; wg g_p10b
