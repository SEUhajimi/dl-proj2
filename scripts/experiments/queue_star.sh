#!/bin/bash
# STaR chain with template E and all-linear LoRA r=1:  round 1 (base samples) -> round 2 -> round 3 (each samples with the previous adapter)
cd "$(dirname "$0")"
LORA='"lora_r":1,"lora_alpha":2,"lora_targets":["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]'
COMMON='"template":"E","samples_per_q":16,"gen_batch":96,"rank":"canonical","batch_size":8,'"$LORA"
wait_for() { while ! grep -qE "SFT-only|Traceback" runs/$1/log.txt 2>/dev/null; do sleep 20; done; sleep 10; }
./run.sh p4a_E_r1 sft_rft.py "{\"sft\":{$COMMON}}";                                                   sleep 5; wait_for p4a_E_r1
./run.sh p4b_E_r2 sft_rft.py "{\"sft\":{$COMMON,\"sample_adapter\":\"$PWD/runs/p4a_E_r1/adapter_sft\"}}"; sleep 5; wait_for p4b_E_r2
./run.sh p4c_E_r3 sft_rft.py "{\"sft\":{$COMMON,\"sample_adapter\":\"$PWD/runs/p4b_E_r2/adapter_sft\"}}"; sleep 5; wait_for p4c_E_r3
echo ALLDONE
