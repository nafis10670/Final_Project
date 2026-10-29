#!/bin/bash
# Training timing and memory measurement (CLAUDE.md Section 5.6, step 1): sets per_device_batch_size and
# replaces the proposal's estimated 7 s/step. LoRA r=64 and full fine-tuning, effective batch 32, one A6000.
# No checkpoints; results go to $LORADIV_RUNS_DIR/timing/<timestamp>/timing.json.
# Submit from the repo root on the GAIVI login node:  sbatch slurm/timing.sbatch
#SBATCH --job-name=loradiv-timing
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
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
echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total --format=csv

python -m pytest tests/test_train_plan.py tests/test_timing.py -q
python -m loradiv.timing --config configs/base.yaml
