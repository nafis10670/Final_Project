#!/bin/bash
# Paper scope, Qwen2.5-1.5B-Instruct (docs/decisions_paper.md P5): LR tuning, D29 rule. 5 arms x 3 learning rates,
# each trained to 25% of the full-length schedule (step 157, D18). One array task per line of a run list,
# one A6000 per task. Full fine-tuning runs one at a time (P5). No checkpoints are saved.
# Selection afterwards: held-out DPO loss at step 157 (val_log.jsonl). Run directories: q1.5b_lrtune_<arm>_b0.1_s0_<hash>.
# Submit from the repo root on the GAIVI login node, as two arrays:
#   sbatch --array=0-2%1  slurm/paper_lr_tuning.sbatch configs/paper/q1.5b_lr_tuning_full_runs.txt
#   sbatch --array=0-11%3 slurm/paper_lr_tuning.sbatch configs/paper/q1.5b_lr_tuning_lora_runs.txt
# D29 edge extension (P6; one full fine-tuning run and one LoRA run):
#   sbatch --array=0-1%2 slurm/paper_lr_tuning.sbatch configs/paper/q1.5b_lr_tuning_ext_runs.txt
# Ablation LR tuning (P14; A1 beta 0.05 and 0.5, A2 placement; 6 full fine-tuning runs and 18 LoRA runs):
#   sbatch --array=0-5%1  slurm/paper_lr_tuning.sbatch configs/paper/q1.5b_lr_tuning_ablation_full_runs.txt
#   sbatch --array=0-17%3 slurm/paper_lr_tuning.sbatch configs/paper/q1.5b_lr_tuning_ablation_lora_runs.txt
# Ablation D29 edge extension (P15; one full fine-tuning run and five LoRA runs):
#   sbatch --array=0-5%4  slurm/paper_lr_tuning.sbatch configs/paper/q1.5b_lr_tuning_ablation_ext_runs.txt
# OLMo-2-1B-SFT, second family (P44): full fine-tuning one at a time, LoRA three at a time:
#   sbatch --array=0-2%1  slurm/paper_lr_tuning.sbatch configs/paper/o1bsft_lr_tuning_full_runs.txt
#   sbatch --array=0-11%3 slurm/paper_lr_tuning.sbatch configs/paper/o1bsft_lr_tuning_lora_runs.txt
# OLMo-SFT D29 edge extension (P46; one full fine-tuning run and one LoRA run). --job-name overrides the 1.5B name below:
#   sbatch --array=0-1%2 --job-name=o1bsft-lrtune slurm/paper_lr_tuning.sbatch configs/paper/o1bsft_lr_tuning_ext_runs.txt
# OLMo-2-7B-SFT LoRA (P60): about 2.4 h per run (157 steps x 43.6 s x 1.22, P58), so a longer --time and more RAM
# (the fp32 7B model is loaded on the CPU first):
#   sbatch --array=0-11%4 --job-name=o7bsft-lrtune --time=04:00:00 --mem=128G slurm/paper_lr_tuning.sbatch configs/paper/o7bsft_lr_tuning_lora_runs.txt
# OLMo-2-7B-SFT D29 edge extension (P61; r=16 at 3e-4, r=1 at 1e-3):
#   sbatch --array=0-1%2 --job-name=o7bsft-lrtune --time=04:00:00 --mem=128G slurm/paper_lr_tuning.sbatch configs/paper/o7bsft_lr_tuning_ext_runs.txt
#SBATCH --job-name=q1.5b-lrtune
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%A_%a.out

set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div

export HF_HOME=/general/nafisazad/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export LORADIV_RUNS_DIR=/data/nafisazad/lora-div/runs
export TMPDIR=$HOME/tmp PIP_CACHE_DIR=$HOME/.cache/pip CONDA_PKGS_DIRS=$HOME/.conda/pkgs   # /tmp quota is 2 GB
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS"

cd "$HOME/lora-div"
RUN_LIST=$1
CFG=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$RUN_LIST")
if [ -z "$CFG" ]; then echo "no line $((SLURM_ARRAY_TASK_ID + 1)) in $RUN_LIST"; exit 1; fi

echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  config: $CFG"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

python -m pytest tests/test_train_plan.py tests/test_paper_configs.py -q
python -m loradiv.train --config "$CFG"
