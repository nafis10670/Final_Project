#!/bin/bash
# Paper scope (docs/decisions_paper.md P59): train ONE full fine-tuning run with FSDP over the 4 A6000s of GPU52.
# Training only. Evaluation runs afterwards on one GPU with slurm/paper_train_eval.sbatch, which sees that training
# has finished and goes straight to evaluation (submit it with --dependency=afterok:<this job id>).
# The config must set training.fsdp_gpus: 4 and training.save_resume_state: false (P59). The run saves no resume
# state, so it cannot resume: if the job stops, the run starts over in a new run directory (ask Nafis first).
# The CSSAI partition has no time limit (P59); --time is a generous cap, set per submission.
# Optional checkpoint spill across folders (each file system has its own 100 GB quota), in GB, for example:
#   sbatch --export=ALL,LORADIV_SPILL="checkpoints=55,/general/nafisazad/lora-div/spill=40" ...
# Keep room on the run's folder for one fp32 save (about 29 GB for 7B) above its budget: each checkpoint is written
# in fp32 first, then converted to bf16 (about 15 GB) and maybe moved. Spilled checkpoints are symlinks, so D35
# copies need rsync -L (copy the files, not the links).
# Submit from the repo root on the GAIVI login node:
#   sbatch --job-name=o7bsft-train-fsdp --time=48:00:00 slurm/paper_train_fsdp.sbatch <config.yaml>
# 7B full fine-tuning LR tuning (P70), one job per learning rate (each needs all 4 GPUs, so they run one after
# another; about 4.8 h each: 1.8 h reference precompute plus 157 steps at 65.6 s, P69):
#   for c in $(cat configs/paper/o7bsft_lr_tuning_full_runs.txt); do
#     sbatch --job-name=o7bsft-lrtune-full --time=08:00:00 slurm/paper_train_fsdp.sbatch "$c"; done
# 7B full fine-tuning main seeds (P71), one seed at a time, checkpoints on /CSSAI (P70; about 14.8 h each, P69),
# evaluation chained on one GPU (afterok), D35 copy-off before the next seed:
#   sbatch --job-name=o7bsft-train-fsdp --time=20:00:00 --export=ALL,STORE_DIR=/CSSAI/nafisazad/lora-div \
#     slurm/paper_train_fsdp.sbatch configs/paper/o7bsft_main/full_s<seed>.yaml
#SBATCH --job-name=train-fsdp
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=320G
#SBATCH --time=48:00:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%j.out

set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div

export HF_HOME=/general/nafisazad/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # P68: less fragmentation (job 660164 had 2.7 GiB reserved but unused)
STORE_DIR=${STORE_DIR:-/data/nafisazad/lora-div}   # P22
export LORADIV_RUNS_DIR=$STORE_DIR/runs
mkdir -p "$LORADIV_RUNS_DIR"
export TMPDIR=$HOME/tmp PIP_CACHE_DIR=$HOME/.cache/pip CONDA_PKGS_DIRS=$HOME/.conda/pkgs   # /tmp quota is 2 GB
mkdir -p "$TMPDIR"
JOB_CACHE=/data/nafisazad/lora-div/cache/$SLURM_JOB_ID   # P11: compile caches off /home
export TRITON_CACHE_DIR=$JOB_CACHE/triton TORCHINDUCTOR_CACHE_DIR=$JOB_CACHE/inductor
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
trap 'rm -rf "$JOB_CACHE"' EXIT

cd "$HOME/lora-div"
CFG=$1
echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: $SLURM_JOB_ID  config: $CFG  spill: ${LORADIV_SPILL:-none}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

python -m pytest tests/test_train_plan.py tests/test_checkpoints.py tests/test_paper_configs.py tests/test_fsdp_fields.py tests/test_shared_dataset.py -q
python - "$CFG" <<'PY'
import sys
from loradiv.utils import load_config, resolve_config
t = resolve_config(load_config(sys.argv[1]))["training"]
if t.get("fsdp_gpus", 1) != 4 or t.get("save_resume_state", True):
    sys.exit("this script needs training.fsdp_gpus: 4 and training.save_resume_state: false (P59)")
PY
RUN_DIR=$(python -m loradiv.train --config "$CFG" --print-run-dir)
echo "run dir: $RUN_DIR"
du -sm "$(dirname "$STORE_DIR")" | awk '{print "used on the run folder: " $1 " MB"}'

torchrun --standalone --nproc_per_node=4 -m loradiv.train --config "$CFG"
grep -qs '"finished"' "$RUN_DIR/status.json" || { echo "training did not finish"; exit 1; }
echo "done: $RUN_DIR"
