#!/bin/bash
# Grows data/uf_eval_candidates.jsonl from 250 to data.uf_eval.n_candidates rows (D20 amendment, Oct 28), CPU only.
# The first 250 rows are checked to be unchanged before anything is written; new rows have "accept": null.
# Submit from the repo root on the GAIVI login node:  sbatch slurm/extend_candidates.sbatch
#SBATCH --job-name=loradiv-extend
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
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

python -m pytest tests/test_data.py -q
sha256sum data/uf_eval_candidates.jsonl
python -m loradiv.data extend --config configs/base.yaml
sha256sum data/uf_eval_candidates.jsonl
wc -l data/uf_eval_candidates.jsonl
