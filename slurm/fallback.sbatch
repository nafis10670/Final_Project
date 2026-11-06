#!/bin/bash
# Reduced-scale fallback (CLAUDE.md Section 5.6, step 6) on one A6000 of GPU52: must finish in under 2 hours.
# Submit from the repo root on the GAIVI login node:  sbatch slurm/fallback.sbatch
#SBATCH --job-name=loradiv-fallback
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%j.out

set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div
export LORADIV_VLLM_PYTHON=$HOME/.conda/envs/lora-div-vllm-cu129/bin/python

export HF_HOME=/general/nafisazad/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export LORADIV_RUNS_DIR=/data/nafisazad/lora-div/runs
export TMPDIR=$HOME/tmp

cd "$HOME/lora-div"
echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

python -m loradiv.fallback --backend vllm
