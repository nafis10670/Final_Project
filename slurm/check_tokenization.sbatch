#!/bin/bash
# Tokenization check for a new model family (docs/decisions_paper.md P28 to P31; loradiv/check_tokenization.py).
# CPU only: the tokenizer tests, then the eval-prompt, length (P30) and TRL tokenization checks. No training step.
# Submit from the repo root on the GAIVI login node:
#   sbatch slurm/check_tokenization.sbatch configs/paper/l1b_base.yaml /data/nafisazad/lora-div/checks/l1b_tokenization
#SBATCH --job-name=check-tokenization
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%j.out

set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div
export HF_HOME=/general/nafisazad/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export HF_HUB_OFFLINE=1   # the model and dataset are pre-downloaded at the pinned revisions
export TMPDIR=$HOME/tmp
mkdir -p "$TMPDIR"

CONFIG=$1
OUT=$2

cd "$HOME/lora-div"
echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
python -m pytest tests/test_tokenizer_fixes.py tests/test_paper_configs.py -q -rs
python -m loradiv.check_tokenization --config "$CONFIG" --out "$OUT"
