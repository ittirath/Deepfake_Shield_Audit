#!/bin/bash
#SBATCH --job-name=smoke-kuma
#SBATCH --partition=l40s
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out

source ~/miniforge3/etc/profile.d/conda.sh
conda activate dfrap
nvidia-smi --query-gpu=name --format=csv
python -c "import torch; print('torch', torch.__version__, '| built for', torch.cuda.get_arch_list(), '| this GPU', torch.cuda.get_device_capability())"
time python scripts/smoke_test.py
