#!/bin/bash
# Ablation LR tuning (D39): A1 (beta 0.05 and 0.5 for r=4, r=64, full fine-tuning) and A2 (r=16 attention-only,
# MLP-only), 3 learning rates each, 24 runs, each trained to 25% of the full-length schedule (D18).
# One array task per line of the run list, one A6000 each, at most 4 at a time on GPU52.
# Selection afterwards: held-out DPO loss at the stop step (val_log.jsonl), the D29 rule.
# Resumable: a requeued task resumes its run from the latest checkpoint.
# Submit from the repo root on the GAIVI login node:
#   sbatch slurm/lr_tuning_ablation.sbatch configs/semester/lr_tuning_ablation_runs.txt
#SBATCH --job-name=loradiv-lrtune-abl
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=0-23%4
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
RUN_LIST=$1
CFG=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$RUN_LIST")
if [ -z "$CFG" ]; then echo "no line $((SLURM_ARRAY_TASK_ID + 1)) in $RUN_LIST"; exit 1; fi

echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  config: $CFG"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

python -m pytest tests/test_train_plan.py tests/test_lr_tuning_ablation_configs.py -q
python -m loradiv.train --config "$CFG"
