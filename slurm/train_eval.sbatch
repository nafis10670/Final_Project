#!/bin/bash
# Train one full-length run, then evaluate its 6 checkpoints against the step-0 reference (CLAUDE.md Sections
# 5.3, 5.4, 5.6). Job array: task i takes line i of a run list, one A6000 per task, at most 4 at a time on GPU52.
# Resumable: training resumes from its latest checkpoint, training is skipped if it already finished, and each
# evaluation stage skips itself if its .done marker exists.
# Submit from the repo root on the GAIVI login node, with the array size equal to the list length:
#   sbatch --array=0-4%4 slurm/train_eval.sbatch configs/semester/pilot_runs.txt
#   sbatch --array=0-9%4 slurm/train_eval.sbatch configs/semester/main_rest_runs.txt
#   sbatch --array=0-23%4 slurm/train_eval.sbatch configs/semester/ablation_runs.txt   (A1 then A2)
#SBATCH --job-name=loradiv-train-eval
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%A_%a.out

set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div
export LORADIV_VLLM_PYTHON=$HOME/.conda/envs/lora-div-vllm-cu129/bin/python

export HF_HOME=/general/nafisazad/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export LORADIV_RUNS_DIR=/data/nafisazad/lora-div/runs
export TMPDIR=$HOME/tmp
REF_EVAL_DIR=$LORADIV_RUNS_DIR/ref_a4f963/eval/step_0   # step-0 reference, job 563663

cd "$HOME/lora-div"
RUN_LIST=$1
mapfile -t CONFIGS < <(grep -v '^\s*$' "$RUN_LIST")
if [ "$SLURM_ARRAY_TASK_ID" -ge "${#CONFIGS[@]}" ]; then
    echo "task $SLURM_ARRAY_TASK_ID but $RUN_LIST has ${#CONFIGS[@]} configs"; exit 1
fi
CFG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}

echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  config: $CFG"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

python -m pytest tests/test_train_plan.py tests/test_main_configs.py tests/test_ablation_configs.py -q
RUN_DIR=$(python -m loradiv.train --config "$CFG" --print-run-dir)
echo "run dir: $RUN_DIR"

if grep -qs '"finished"' "$RUN_DIR/status.json"; then
    echo "training already finished; going to evaluation"
else
    python -m loradiv.train --config "$CFG"
fi
if ! grep -qs '"finished"' "$RUN_DIR/status.json"; then
    echo "training did not finish (stopped by SIGTERM?); not evaluating"; exit 1
fi

python -m loradiv.evaluate --config "$RUN_DIR/config.yaml" --run-dir "$RUN_DIR" --reference-eval-dir "$REF_EVAL_DIR"
echo "done: $RUN_DIR"
