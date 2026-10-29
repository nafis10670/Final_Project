#!/bin/bash
# LR tuning extension (D29 amended): 3 runs one grid step above the top-edge winners of job 563928
# (LoRA r=16 at 1e-4, r=4 and r=1 at 3e-4). Same short-run setup and selection as slurm/lr_tuning.sbatch.
# Submit from the repo root on the GAIVI login node:  sbatch slurm/lr_tuning_ext.sbatch
#SBATCH --job-name=loradiv-lrtune-ext
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=0-2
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
CONFIGS=(configs/semester/lr_tuning_ext/*.yaml)
if [ "${#CONFIGS[@]}" -ne 3 ]; then echo "expected 3 configs, found ${#CONFIGS[@]}"; exit 1; fi
CFG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}

echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  config: $CFG"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

python -m pytest tests/test_train_plan.py tests/test_lr_tuning_configs.py -q
python -m loradiv.train --config "$CFG"
