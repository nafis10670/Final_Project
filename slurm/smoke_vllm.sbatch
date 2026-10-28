#!/bin/bash
# Smoke test with the vLLM backend (CLAUDE.md Section 5.6, step 1) on one A6000 of GPU52.
# Training, log-probs, and rewards run in lora-div; generation runs in lora-div-vllm-cu129.
# Submit from the repo root on the GAIVI login node:  sbatch slurm/smoke_vllm.sbatch
#SBATCH --job-name=loradiv-smoke-vllm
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
VLLM_PYTHON=$HOME/.conda/envs/lora-div-vllm-cu129/bin/python

export HF_HOME=/general/nafisazad/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export LORADIV_RUNS_DIR=/data/nafisazad/lora-div/runs
export TMPDIR=$HOME/tmp

cd "$HOME/lora-div"
echo "commit: $(git rev-parse HEAD)"
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total --format=csv
$VLLM_PYTHON -c "import torch, vllm; print('vllm', vllm.__version__, '| torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

python -m loradiv.smoke --backend vllm --vllm-python "$VLLM_PYTHON"
