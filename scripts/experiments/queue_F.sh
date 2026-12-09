#!/bin/bash
# template F STaR chain (all-linear LoRA r=1), 3 rounds
cd "$(dirname "$0")"
LORA='"lora_r":1,"lora_alpha":2,"lora_targets":["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]'
COMMON='"template":"F","samples_per_q":16,"gen_batch":96,"rank":"canonical","batch_size":8,'"$LORA"
wait_for() { while ! grep -qE "SFT-only|Traceback" runs/$1/log.txt 2>/dev/null; do sleep 20; done; sleep 10; }
./run.sh p5a_F_r1 sft_rft.py "{\"sft\":{$COMMON}}"; sleep 5; wait_for p5a_F_r1
./run.sh p5b_F_r2 sft_rft.py "{\"sft\":{$COMMON,\"sample_adapter\":\"$PWD/runs/p5a_F_r1/adapter_sft\"}}"; sleep 5; wait_for p5b_F_r2
./run.sh p5c_F_r3 sft_rft.py "{\"sft\":{$COMMON,\"sample_adapter\":\"$PWD/runs/p5b_F_r2/adapter_sft\"}}"; sleep 5; wait_for p5c_F_r3
echo ALLDONE
