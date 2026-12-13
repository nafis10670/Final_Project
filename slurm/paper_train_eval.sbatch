#!/bin/bash
# Paper scope (docs/decisions_paper.md P7, P48): train one full-length run, then evaluate its 9 checkpoints against
# the step-0 reference of the same model. The reference is chosen from the config's run_tag (q1.5b: Qwen2.5-1.5B;
# o1bsft: OLMo-2-1B-SFT), and the job stops if its model differs from the run's model.
# Job array: task i takes line i of a run list, one A6000 per task.
# Resumable: training resumes from its latest checkpoint, and each evaluation stage skips itself if done.
# Storage (P5, P7): one full fine-tuning job at a time. Copy, verify and delete its checkpoints (D35) before the
# next one starts, so submit one full fine-tuning seed per job. A new full fine-tuning run refuses to start if
# /data already holds more than MAX_USED_MB, because one such run peaks at about 59 GB.
# Submit from the repo root on the GAIVI login node:
#   sbatch --array=0-1%2 slurm/paper_train_eval.sbatch configs/paper/q1.5b_pilot_lora_runs.txt
#   sbatch --array=<seed> slurm/paper_train_eval.sbatch configs/paper/q1.5b_pilot_full_runs.txt
#   sbatch --array=0-9%4 slurm/paper_train_eval.sbatch configs/paper/q1.5b_main_rest_runs.txt
# Ablations A1 and A2 (P16): LoRA runs as one array; full fine-tuning one seed at a time, D35 between them:
#   sbatch --array=0-17%3 slurm/paper_train_eval.sbatch configs/paper/q1.5b_ablation_lora_runs.txt
#   sbatch --array=<i> slurm/paper_train_eval.sbatch configs/paper/q1.5b_ablation_full_runs.txt
# OLMo-2-1B-SFT pilot (P48); --job-name overrides the 1.5B name below:
#   sbatch --array=0-1%2 --job-name=o1bsft-train-eval slurm/paper_train_eval.sbatch configs/paper/o1bsft_pilot_lora_runs.txt
#   sbatch --array=<seed> --job-name=o1bsft-train-eval slurm/paper_train_eval.sbatch configs/paper/o1bsft_pilot_full_runs.txt
# OLMo-2-7B-SFT LoRA main sweep (P64, P65): about 15.5 GPU-h per run (13 checkpoints), so a longer --time and more RAM. Each LoRA
# checkpoint is merged into a temporary 15 GB bf16 copy for evaluation (D26), and array tasks evaluate at about the
# same time, so the merged copies go to /general (SCRATCH_DIR) and at most 3 tasks run at once:
#   sbatch --array=0-11%3 --job-name=o7bsft-train-eval --time=20:00:00 --mem=128G \
#     --export=ALL,SCRATCH_DIR=/general/nafisazad/lora-div/scratch slurm/paper_train_eval.sbatch configs/paper/o7bsft_main_lora_runs.txt
# OLMo-2-7B-SFT full fine-tuning evaluation (P71): training runs first with slurm/paper_train_fsdp.sbatch (4 GPUs);
# this job finds training finished and evaluates the 13 checkpoints (no merge needed). Same STORE_DIR as training:
#   sbatch --array=<seed> --job-name=o7bsft-eval-full --time=12:00:00 --mem=128G --dependency=afterok:<train job> \
#     --export=ALL,STORE_DIR=/CSSAI/nafisazad/lora-div slurm/paper_train_eval.sbatch configs/paper/o7bsft_main_full_runs.txt
#SBATCH --job-name=q1.5b-train-eval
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
export LORADIV_VLLM_PYTHON=$HOME/.conda/envs/lora-div-vllm-cu129/bin/python   # same vLLM env as the semester runs

export HF_HOME=/general/nafisazad/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
# P22: STORE_DIR selects the file system for this run (default /data). Pass another with
#   sbatch --export=ALL,STORE_DIR=/general/nafisazad/lora-div ...   (each file system has its own 100 GB quota)
# The run ID does not depend on the path (config_hash skips "paths").
STORE_DIR=${STORE_DIR:-/data/nafisazad/lora-div}
export LORADIV_RUNS_DIR=$STORE_DIR/runs
mkdir -p "$LORADIV_RUNS_DIR"
export TMPDIR=$HOME/tmp PIP_CACHE_DIR=$HOME/.cache/pip CONDA_PKGS_DIRS=$HOME/.conda/pkgs   # /tmp quota is 2 GB
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS"
# P11: vLLM, Triton and TorchInductor compile caches go to a per-task folder on /data, removed when the task ends.
# In ~/.cache/vllm they grew to 18 GB and filled the 100 GB /home quota (job 592301, tasks 6 to 8).
JOB_CACHE=/data/nafisazad/lora-div/cache/$SLURM_JOB_ID
export VLLM_CACHE_ROOT=$JOB_CACHE/vllm TRITON_CACHE_DIR=$JOB_CACHE/triton TORCHINDUCTOR_CACHE_DIR=$JOB_CACHE/inductor
mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
trap 'rm -rf "$JOB_CACHE"' EXIT
MAX_USED_MB=35000   # 35 GB + a 59 GB peak stays under the 100 GB quota of the file system
QUOTA_DIR=$(dirname "$STORE_DIR")   # the user's top folder on that file system (/data/nafisazad or /general/nafisazad)

cd "$HOME/lora-div"
RUN_LIST=$1
CFG=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$RUN_LIST")
if [ -z "$CFG" ]; then echo "no line $((SLURM_ARRAY_TASK_ID + 1)) in $RUN_LIST"; exit 1; fi

echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  config: $CFG"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

python -m pytest tests/test_train_plan.py tests/test_paper_configs.py -q
RUN_DIR=$(python -m loradiv.train --config "$CFG" --print-run-dir)
echo "run dir: $RUN_DIR"

# P48: step-0 reference of the same model, chosen by run_tag; never a reference of another model.
RUN_TAG=$(python -c "import sys; from loradiv.utils import load_config, resolve_config; print(resolve_config(load_config(sys.argv[1]))['run_tag'])" "$CFG")
case "$RUN_TAG" in
    q1.5b)  REF_RUN=/data/nafisazad/lora-div/runs/q1.5b_ref_52b8a2 ;;    # job 586777 (P3)
    o1bsft) REF_RUN=/data/nafisazad/lora-div/runs/o1bsft_ref_0f3782 ;;   # P41
    o7bsft) REF_RUN=/data/nafisazad/lora-div/runs/o7bsft_ref_9d815a ;;   # P58
    *) echo "no step-0 reference for run_tag $RUN_TAG"; exit 1 ;;
esac
REF_EVAL_DIR=$REF_RUN/eval/step_0
python - "$CFG" "$REF_RUN/config.yaml" <<'PY'
import sys, yaml
from loradiv.utils import load_config, resolve_config
run = resolve_config(load_config(sys.argv[1]))["model"]
ref = yaml.safe_load(open(sys.argv[2]))["model"]
if (run["name"], run["revision"]) != (ref["name"], ref["revision"]):
    sys.exit(f"reference model {ref['name']}@{ref['revision']} differs from run model {run['name']}@{run['revision']}")
print(f"reference: {sys.argv[2]} ({ref['name']}@{ref['revision']})")
PY

USED_MB=$(du -sm "$QUOTA_DIR" | cut -f1)
echo "$QUOTA_DIR: $USED_MB MB"
case "$(basename "$CFG")" in
    full_*)
        if [ ! -d "$RUN_DIR/checkpoints" ] && [ "$USED_MB" -gt "$MAX_USED_MB" ]; then
            echo "refusing to start a full fine-tuning run: $USED_MB MB used, limit $MAX_USED_MB MB (P7)"; exit 1
        fi ;;
esac

if grep -qs '"finished"' "$RUN_DIR/status.json"; then
    echo "training already finished; going to evaluation"
else
    python -m loradiv.train --config "$CFG"
fi
if ! grep -qs '"finished"' "$RUN_DIR/status.json"; then
    echo "training did not finish (stopped by SIGTERM?); not evaluating"; exit 1
fi

# P64: SCRATCH_DIR (optional) holds the temporary merged LoRA weights, one subfolder per run; default: the run folder.
SCRATCH_ARGS=()
if [ -n "${SCRATCH_DIR:-}" ]; then SCRATCH_ARGS=(--scratch-dir "$SCRATCH_DIR/$(basename "$RUN_DIR")"); fi
python -m loradiv.evaluate --config "$RUN_DIR/config.yaml" --run-dir "$RUN_DIR" --reference-eval-dir "$REF_EVAL_DIR" "${SCRATCH_ARGS[@]}"
echo "done: $RUN_DIR"
