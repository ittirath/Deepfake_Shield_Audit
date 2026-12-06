#!/bin/bash
# Train the RQ2 purifier. Resumable: resubmit with the same RUN to continue.
#   sbatch slurm/rq2_train.sbatch                         main run (A_main)
#   sbatch --export=ALL,ARGS="--run smoke --epochs 1 --limit 200" slurm/rq2_train.sbatch
#SBATCH --job-name=rq2-train
#SBATCH --account=cs-433
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

source ~/miniforge3/etc/profile.d/conda.sh
conda activate dfrap
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/rq2_train.py ${ARGS:-}
