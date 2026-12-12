#!/bin/bash
# RQ2 test evaluation (scripts/rq2_eval.py). Resumable: resubmit the same command if it stops.
#   sbatch slurm/rq2_eval.sbatch                                                         full run, best.pt of A_main
#   sbatch --export=ALL,ARGS="--untrained --limit 5 --out results/rq2_check" slurm/rq2_eval.sbatch   wiring check
#
# Cluster settings: Kuma (academic QOS). For Izar, while it lasts: --partition=gpu --qos=normal, no other change.
#SBATCH --job-name=rq2-eval
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

source ~/miniforge3/etc/profile.d/conda.sh
conda activate dfrap
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/rq2_eval.py ${ARGS:-}
