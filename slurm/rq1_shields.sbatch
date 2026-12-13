#!/bin/bash
#SBATCH --job-name=rq1-shields
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
source ~/miniforge3/etc/profile.d/conda.sh
conda activate dfrap
python - <<'PY'
import sys; sys.path.insert(0, "src")
import pandas as pd, dfrap_api as api, rq1
simG = api.load_simswap(); ComG, ComG_woj = api.load_comgan()
sources = sorted(pd.read_csv("configs/pairs.csv").source_hq.unique())
rq1.generate_shields(sources, simG, ComG, ComG_woj, "data/rq1/shields", seed_base=0)
PY
