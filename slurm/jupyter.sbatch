#!/bin/bash
# Jupyter on a GPU node, to run notebooks 04–05 interactively.
#   sbatch slurm/jupyter.sbatch     then:  cat logs/jupyter-<jobid>.out   → it prints the URL to paste in VS Code
# One-time setup on the frontend (Jupyter server in the *base* env, so the pinned dfrap env stays untouched):
#   ~/miniforge3/bin/pip install jupyterlab
#SBATCH --job-name=jupyter
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

PORT=$((8800 + RANDOM % 200))
TOKEN=$(python3 -c "import secrets; print(secrets.token_hex(16))")
echo "VS Code (Remote-SSH on Izar) → open the notebook → Select Kernel → Existing Jupyter Server → paste:"
echo "    http://$(hostname):${PORT}/?token=${TOKEN}"
echo "then choose the kernel 'dfrap'. Stop the job when done: scancel ${SLURM_JOB_ID}"
~/miniforge3/bin/jupyter lab --no-browser --ip=0.0.0.0 --port=${PORT} --ServerApp.token=${TOKEN} \
    --notebook-dir="$HOME/deepfake-shield-audit"
