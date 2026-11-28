#!/bin/bash
# Prompt overlap with a model's own preference data (docs/decisions_paper.md P39; loradiv/check_overlap.py). CPU only.
# The external dataset must already be in the Hugging Face cache (download it on the login node first).
# Submit from the repo root on the GAIVI login node:
#   sbatch slurm/check_overlap.sbatch configs/paper/o1b_base.yaml allenai/olmo-2-0425-1b-preference-mix \
#          c6454f3d364622718a8ecd3d307e524febbba569 /data/nafisazad/lora-div/checks/o1b_overlap
#SBATCH --job-name=check-overlap
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%j.out

set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div
export HF_HOME=/general/nafisazad/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export HF_HUB_OFFLINE=1   # everything is pre-downloaded at pinned revisions
export TMPDIR=$HOME/tmp
mkdir -p "$TMPDIR"

cd "$HOME/lora-div"
echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
python -m pytest tests/test_check_overlap.py -q
python -m loradiv.check_overlap --config "$1" --dataset "$2" --revision "$3" --out "$4"
