#!/bin/bash
# Paper scope, Qwen2.5-1.5B-Instruct (docs/decisions_paper.md P1, job A): training memory and speed on one A6000.
# loradiv.timing with configs/paper/q1.5b_base.yaml, unchanged from the semester timing job (563690):
#   LoRA r=64 and full fine-tuning, effective batch 32, gradient checkpointing on, fp32 weights + bf16 autocast (D25).
#   1. Memory probe: 2 optimizer steps on the 32 longest training pairs at per-device batch 1, 2, 4, 8, 16
#      (stops at the first out-of-memory error).
#   2. Throughput at the largest batch under 90% of GPU memory: 20 steps on the 10k subset, one held-out evaluation.
# No checkpoints. Output: $LORADIV_RUNS_DIR/timing/<timestamp>/timing.json (config.yaml there names the model).
# Submit from the repo root on the GAIVI login node:  sbatch slurm/paper_timing.sbatch
# Llama-3.2-1B (P33):  sbatch --job-name=l1b-timing slurm/paper_timing.sbatch configs/paper/l1b_base.yaml
# OLMo-2-7B-SFT (P57; more RAM for the fp32 7B load; full fine-tuning is expected not to fit on one GPU):
#   sbatch --job-name=o7bsft-timing --mem=128G --time=03:00:00 slurm/paper_timing.sbatch configs/paper/o7bsft_base.yaml
#SBATCH --job-name=q1.5b-timing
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

export HF_HOME=/general/nafisazad/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export HF_HUB_OFFLINE=1   # models are pre-downloaded at the pinned revisions (Llama is gated, P31)
export LORADIV_RUNS_DIR=/data/nafisazad/lora-div/runs
export TMPDIR=$HOME/tmp PIP_CACHE_DIR=$HOME/.cache/pip CONDA_PKGS_DIRS=$HOME/.conda/pkgs   # /tmp quota is 2 GB
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS"
CFG=${1:-configs/paper/q1.5b_base.yaml}   # P33: any paper base config, for example configs/paper/l1b_base.yaml

cd "$HOME/lora-div"
echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}  config: $CFG"
nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total --format=csv

python -m pytest -q tests   # full suite: shared code must keep passing (CLAUDE.md Section 8)

# P34: original/* (Meta-format Llama weights) is never downloaded, so it is excluded here too.
# Download the pinned 1.5B snapshot once (a no-op if the cache already has it; the HF cache locks per file).
python -c "
from huggingface_hub import snapshot_download
from loradiv.utils import load_config
m = load_config('$CFG')['model']
print('model snapshot:', snapshot_download(m['name'], revision=m['revision'], ignore_patterns=['original/*']))"

python -m loradiv.timing --config "$CFG"
