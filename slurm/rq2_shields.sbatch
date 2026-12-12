#!/bin/bash
# DF-RAP shields for the RQ2 purifier (validation first, then training). Resumable: just resubmit if it stops.
#   sbatch slurm/rq2_shields.sbatch          (from the repo root)
#SBATCH --job-name=rq2-shields
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

source ~/miniforge3/etc/profile.d/conda.sh
conda activate dfrap
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/rq2_shields.py --part all
