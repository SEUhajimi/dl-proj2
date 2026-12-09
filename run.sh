#!/bin/bash
# usage: ./run.sh <name> <script[+script]> '<json cfg>'     (runs in background, log in runs/<name>/log.txt)
set -e
cd "$(dirname "$0")"
mkdir -p runs/$1
# P2_MODEL: optional local path of Qwen2.5-0.5B-Instruct (default: the Hugging Face hub id)
export USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CFG="${3:-}"; [ -z "$CFG" ] && CFG="{}"
nohup ${PY:-python} -u run_job.py "$1" "$2" "$CFG" > runs/$1/log.txt 2>&1 &
echo "started $1 (pid $!)"
