#!/bin/bash
# Runs notebooks/06_rq2_results.ipynb from top to bottom on a GPU and saves it WITH its outputs (graphs + pictures).
# Figures are also written as PNGs to results/rq2/figures/.
#   sbatch slurm/rq2_figures.sbatch
# One-time setup on the login node (see the notebook's first cell):
#   ~/miniforge3/bin/pip install nbconvert nbclient ipykernel
#   conda activate dfrap && python -m ipykernel install --user --name dfrap
#SBATCH --job-name=rq2-figures
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

~/miniforge3/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=dfrap --ExecutePreprocessor.timeout=1200 \
    notebooks/06_rq2_results.ipynb && echo "notebook executed: notebooks/06_rq2_results.ipynb"
ls -la results/rq2/figures/
