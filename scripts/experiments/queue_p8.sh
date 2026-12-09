#!/bin/bash
# P8: STaR round 4 (sample with the P7a GRPO model) -> SFT (r=1 all-linear, and mixed MLP r=2) -> GRPO
cd /root/autodl-tmp/p2
R=/root/autodl-tmp/p2/runs
ALL='["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]'
G='{"template":"E","group_size":8,"prompts_per_step":8,"max_completion_tokens":128,"micro_batch":8,"temperature":1.0,"beta":0.04,"lr":1e-05,"epochs":3,"reward":"binary","difficulty_weights":{"easy":1,"medium":2,"hard":3},"eval_every":25,"oversample":3,"seed":0'
ws(){ while ! grep -qE "SFT-only|Traceback" runs/$1/log.txt 2>/dev/null; do sleep 30; done; }
wg(){ while ! grep -qE "training time|Traceback" runs/$1/log.txt 2>/dev/null; do sleep 30; done; }
# a) round-4 sampling + SFT, same recipe as P6d
./run.sh p8a_E_r4 sft_rft.py '{"sft":{"template":"E","samples_per_q":16,"gen_batch":96,"keep_per_q":2,"rank":"canonical","repeat":{"hard":2},"sample_adapter":"'$R'/p7a_grpo_p6d/adapter_best","lora_r":1,"lora_alpha":8,"lora_targets":'"$ALL"',"lr":0.0002,"epochs":4,"batch_size":8,"seed":0}}'
sleep 60; ws p8a_E_r4
# b) same data, mixed rank: attention r=1, MLP r=2 (964,608 params)
./run.sh p8b_E_r4_mlp2 sft_rft.py '{"sft":{"template":"E","repeat":{"hard":2},"sft_data":"'$R'/p8a_E_r4/sft_data.json","lora_r":1,"lora_alpha":8,"lora_targets":'"$ALL"',"lora_rank_pattern":{"gate_proj":2,"up_proj":2,"down_proj":2},"lora_alpha_pattern":{"gate_proj":16,"up_proj":16,"down_proj":16},"lr":0.0002,"epochs":4,"batch_size":8,"seed":0}}'
sleep 60; ws p8b_E_r4_mlp2
# c) mixed rank on the P4c (round-3) data, to separate the data effect from the capacity effect
./run.sh p8c_E_r3_mlp2 sft_rft.py '{"sft":{"template":"E","repeat":{"hard":2},"sft_data":"'$R'/p4c_E_r3/sft_data.json","lora_r":1,"lora_alpha":8,"lora_targets":'"$ALL"',"lora_rank_pattern":{"gate_proj":2,"up_proj":2,"down_proj":2},"lora_alpha_pattern":{"gate_proj":16,"up_proj":16,"down_proj":16},"lr":0.0002,"epochs":4,"batch_size":8,"seed":0}}'
sleep 60; ws p8c_E_r3_mlp2
# GRPO on each
for d in p8a_E_r4 p8b_E_r4_mlp2 p8c_E_r3_mlp2; do
  ./run.sh g_$d grpo_train.py "$G"',"init_adapter":"'$R/$d'/adapter_sft"}'; sleep 60; wg g_$d
done
