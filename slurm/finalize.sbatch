#!/bin/bash
# Study data files, part 2 (CLAUDE.md Section 5.6, step 1), CPU only, after Nafis's review of the candidates:
#   1. data/eval_prompts.jsonl: 100 NoveltyBench + the first 100 accepted UltraFeedback prompts  [loradiv.data finalize]
#   2. data/leakage_report.json: D19 exact and embedding check against train + val prompts       [loradiv.data leakage]
# Submit from the repo root on the GAIVI login node:  sbatch slurm/finalize.sbatch
#SBATCH --job-name=loradiv-finalize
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

for f in data/eval_prompts.jsonl data/leakage_report.json; do
    if [ -e "$f" ]; then echo "$f exists; not overwriting"; exit 1; fi
done

python -m pytest tests/test_data.py -q
python -m loradiv.data finalize --config configs/base.yaml
wc -l data/eval_prompts.jsonl
python -m loradiv.data leakage --config configs/base.yaml
sha256sum data/*
