#!/bin/bash
# LR tuning (CLAUDE.md Section 5.6, step 2): 5 configurations x 3 learning rates (D29), each trained to 25% of the
# full-length schedule (D18). One array task per config file, one A6000 each, at most 4 at a time on GPU52.
# Selection afterwards: held-out DPO loss at the stop step (val_log.jsonl in each run directory).
# Resumable: a requeued task resumes its run from the latest checkpoint.
# Submit from the repo root on the GAIVI login node:  sbatch slurm/lr_tuning.sbatch
#SBATCH --job-name=loradiv-lrtune
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=0-14%4
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%A_%a.out

set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div

export HF_HOME=/general/nafisazad/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export LORADIV_RUNS_DIR=/data/nafisazad/lora-div/runs
export TMPDIR=$HOME/tmp

cd "$HOME/lora-div"
CONFIGS=(configs/semester/lr_tuning/*.yaml)
if [ "${#CONFIGS[@]}" -ne 15 ]; then echo "expected 15 configs, found ${#CONFIGS[@]}"; exit 1; fi
CFG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}

echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  config: $CFG"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

python -m pytest tests/test_train_plan.py tests/test_lr_tuning_configs.py -q
python -m loradiv.train --config "$CFG"
