#!/bin/bash
cd /root/autodl-tmp/p2
B='{"template":"E","group_size":8,"prompts_per_step":8,"max_completion_tokens":128,"micro_batch":8,"temperature":1.0,"beta":0.04,"lr":1e-05,"epochs":3,"reward":"binary","difficulty_weights":{"easy":1,"medium":2,"hard":3},"eval_every":25,"oversample":3,"seed":0'
w(){ while ! grep -qE "training time|Traceback" runs/$1/log.txt 2>/dev/null; do sleep 30; done; }
./run.sh p7a_grpo_p6d grpo_train.py "$B"',"init_adapter":"/root/autodl-tmp/p2/runs/p6d_E_a8_ep4_hx2/adapter_sft"}'; sleep 60; w p7a_grpo_p6d
./run.sh p7b_grpo_p6c grpo_train.py "$B"',"init_adapter":"/root/autodl-tmp/p2/runs/p6c_E_hardx2/adapter_sft"}'; sleep 60; w p7b_grpo_p6c
