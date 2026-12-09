#!/bin/bash
# SFT sweeps on the template-E round-3 data (P4c), one at a time next to the template-F chain
cd "$(dirname "$0")"
T='"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"'
D="$PWD/runs/p4c_E_r3/sft_data.json"
B='"template":"E","batch_size":8,"lora_r":1,"lora_targets":['"$T"'],"sft_data":"'"$D"'"'
wait_for() { while ! grep -qE "SFT-only|Traceback" runs/$1/log.txt 2>/dev/null; do sleep 20; done; sleep 10; }
./run.sh p6a_E_alpha8      sft_rft.py "{\"sft\":{$B,\"lora_alpha\":8}}";                       sleep 5; wait_for p6a_E_alpha8
./run.sh p6b_E_ep4         sft_rft.py "{\"sft\":{$B,\"lora_alpha\":2,\"epochs\":4}}";          sleep 5; wait_for p6b_E_ep4
./run.sh p6c_E_hardx2      sft_rft.py "{\"sft\":{$B,\"lora_alpha\":2,\"repeat\":{\"hard\":2}}}"; sleep 5; wait_for p6c_E_hardx2
./run.sh p6d_E_a8_ep4_hx2  sft_rft.py "{\"sft\":{$B,\"lora_alpha\":8,\"epochs\":4,\"repeat\":{\"hard\":2}}}"; sleep 5; wait_for p6d_E_a8_ep4_hx2
echo ALLDONE
