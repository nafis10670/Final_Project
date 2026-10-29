#!/bin/bash
# Full-scale step-0 evaluation of the untuned model (CLAUDE.md Section 5.4; Section 5.6 step 1 timings and
# step 3's early warning). It is the reference every trained checkpoint is compared against.
# 200 prompts x 16 samples, max_new_tokens 1024, vLLM generation, 8B reward model; one A6000 of GPU52.
# Resumable: every stage skips if its .done marker exists, so a requeued job continues where it stopped.
# Submit from the repo root on the GAIVI login node:  sbatch slurm/step0.sbatch
#SBATCH --job-name=loradiv-step0
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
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
nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total --format=csv

python -m pytest tests/test_evaluate_metrics.py -q   # includes the new start_reference_run test
python -m loradiv.evaluate --config configs/base.yaml --step0
