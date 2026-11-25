#!/bin/bash
# Long-context embedding check (D52): re-embed the saved generations of a run list with one long-context model
# (loradiv/long_context.py) and write per-prompt diversity to /data/nafisazad/lora-div/long_context/<key>/.
# Reads existing run directories only. Resumable: a finished checkpoint (meta.json present) is skipped.
# Submit from the repo root on the GAIVI login node, one job per model key (gte or qwen3):
#   timing:  sbatch --export=ALL,MAX_EVALS=1 slurm/long_context.sbatch gte configs/semester/long_context_runs.txt
#   full:    sbatch slurm/long_context.sbatch gte configs/semester/long_context_runs.txt
#   sharded: sbatch --array=0-1 slurm/long_context.sbatch gte configs/semester/long_context_runs.txt
#            (task i embeds checkpoints i, i+N, ... of the run list, N = number of array tasks)
#SBATCH --job-name=long-context
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%A_%a.out

set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div
export HF_HOME=/general/nafisazad/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export HF_HUB_OFFLINE=1   # models are pre-downloaded at the pinned revisions; no Hub calls
export TMPDIR=$HOME/tmp PIP_CACHE_DIR=$HOME/.cache/pip CONDA_PKGS_DIRS=$HOME/.conda/pkgs   # /tmp quota is 2 GB
mkdir -p "$TMPDIR"

KEY=$1
RUN_LIST=$2
EXTRA=()
if [ -n "${MAX_EVALS:-}" ]; then EXTRA=(--max-evals "$MAX_EVALS"); fi
if [ -n "${SLURM_ARRAY_TASK_COUNT:-}" ]; then
    EXTRA+=(--shard "$SLURM_ARRAY_TASK_ID" --num-shards "$SLURM_ARRAY_TASK_COUNT")
fi

cd "$HOME/lora-div"
echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-}  key: $KEY  run list: $RUN_LIST"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

python -m pytest tests/test_long_context.py -q
python -m loradiv.long_context --key "$KEY" --run-list "$RUN_LIST" --runs-dir /data/nafisazad/lora-div/runs \
    --out-root /data/nafisazad/lora-div/long_context "${EXTRA[@]}"
