#!/bin/bash
# Study data files, part 1 (CLAUDE.md Section 5.6, step 1), CPU only:
#   1. data/train_subset_ids.json (10k pairs) and data/val_ids.json (500 pairs)  [loradiv.data subsets]
#   2. data/uf_eval_candidates.jsonl, the 250 UltraFeedback candidates for Nafis's review  [loradiv.data candidates]
#   3. downloads the 8B reward model into the HF cache, for the full-scale step-0 evaluation.
# After Nafis's review: `loradiv.data finalize`, then `loradiv.data leakage` (a separate job).
# Both data commands refuse to overwrite existing files.
# Submit from the repo root on the GAIVI login node:  sbatch slurm/data.sbatch
#SBATCH --job-name=loradiv-data
#SBATCH --partition=general
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%j.out

set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div
export HF_HOME=/general/nafisazad/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TMPDIR=$HOME/tmp

cd "$HOME/lora-div"
echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"

python -m pytest tests/test_data.py -q   # the filter and draw tests must pass before any file is written
python -m loradiv.data subsets --config configs/base.yaml
python -m loradiv.data candidates --config configs/base.yaml
sha256sum data/*

python - <<'EOF'
import yaml
from huggingface_hub import snapshot_download
r = yaml.safe_load(open("configs/base.yaml"))["reward"]
path = snapshot_download(r["model"], revision=r["revision"])
print("reward model cached at", path)
EOF
du -sh "$HF_HOME"
