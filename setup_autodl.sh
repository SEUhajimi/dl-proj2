#!/bin/bash
# one-time setup on the AutoDL instance
set -e
cd "$(dirname "$0")"
export HF_ENDPOINT=https://hf-mirror.com HF_HOME=/root/autodl-tmp/hf
pip install -q -U "transformers>=4.51" "peft>=0.14" accelerate matplotlib 2>&1 | tail -2
python -c "import torch,transformers,peft;print('torch',torch.__version__,'transformers',transformers.__version__,'peft',peft.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name())"
python -c "from huggingface_hub import snapshot_download;print(snapshot_download('Qwen/Qwen2.5-0.5B-Instruct'))"
nvidia-smi --query-gpu=name,memory.total --format=csv
