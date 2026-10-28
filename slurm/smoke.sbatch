#!/bin/bash
# Smoke test (CLAUDE.md Section 5.6, step 1) on one A6000 of GPU52.
# Submit from the repo root on the GAIVI login node:  sbatch slurm/smoke.sbatch
#SBATCH --job-name=loradiv-smoke
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%j.out

set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div

export HF_HOME=/general/nafisazad/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export LORADIV_RUNS_DIR=/data/nafisazad/lora-div/runs
export TMPDIR=$HOME/tmp

cd "$HOME/lora-div"
echo "commit: $(git rev-parse HEAD)"
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

python -m loradiv.smoke --backend hf
