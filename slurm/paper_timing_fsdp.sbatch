#!/bin/bash
# Paper scope (docs/decisions_paper.md P59, P60): full fine-tuning timing with FSDP over the 4 A6000s of GPU52
# (loradiv.timing_fsdp). Probes per-device batch 1, 2, 4, 8 in separate torchrun calls and stops at the first that
# fails (out of memory), then times the largest one under the D28 limit, including one P59 checkpoint save.
# The job fails (non-zero exit) if no batch size fits or the throughput step fails (P61: job 656935 showed
# COMPLETED after a failure). The throughput setup time includes the reference log-prob precompute (P62).
# P68: each probe prints GPU memory after the reference is freed, once the policy is sharded, after steps 1 to 3,
# and (on out of memory) PyTorch's memory summary, so a failure shows where the memory went.
# Writes <runs>/timing/<date>_fsdp/: config.yaml, provenance.json, probe_b<b>.json, throughput.json.
# The save test needs about 29 GB free on /data for a few minutes (fp32, then bf16, then deleted).
# Submit from the repo root on the GAIVI login node:
#   sbatch --job-name=o7bsft-timing-fsdp slurm/paper_timing_fsdp.sbatch configs/paper/o7bsft_base.yaml
#SBATCH --job-name=timing-fsdp
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=320G
#SBATCH --time=06:00:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%j.out

set -uo pipefail   # no -e: a probe that runs out of memory is an expected result, handled below

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div

export HF_HOME=/general/nafisazad/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # P68: less fragmentation (job 660164 had 2.7 GiB reserved but unused)
export LORADIV_RUNS_DIR=/data/nafisazad/lora-div/runs
export TMPDIR=$HOME/tmp PIP_CACHE_DIR=$HOME/.cache/pip CONDA_PKGS_DIRS=$HOME/.conda/pkgs   # /tmp quota is 2 GB
mkdir -p "$TMPDIR"
JOB_CACHE=/data/nafisazad/lora-div/cache/$SLURM_JOB_ID   # P11: compile caches off /home
export TRITON_CACHE_DIR=$JOB_CACHE/triton TORCHINDUCTOR_CACHE_DIR=$JOB_CACHE/inductor
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
trap 'rm -rf "$JOB_CACHE"' EXIT

cd "$HOME/lora-div"
CFG=$1
OUT=$LORADIV_RUNS_DIR/timing/$(date +%Y%m%d_%H%M%S)_fsdp
echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: $SLURM_JOB_ID  config: $CFG  out: $OUT"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
python -m pytest tests/test_train_plan.py tests/test_checkpoints.py tests/test_paper_configs.py tests/test_fsdp_fields.py tests/test_shared_dataset.py -q || exit 1

for B in 1 2 4 8; do
    echo "=== probe per-device batch $B"
    if ! torchrun --standalone --nproc_per_node=4 -m loradiv.timing_fsdp --config "$CFG" --out-dir "$OUT" --probe "$B"; then
        echo "probe batch $B failed (out of memory or another error; see above); larger sizes are not tried"
        break
    fi
done
echo "=== throughput"
torchrun --standalone --nproc_per_node=4 -m loradiv.timing_fsdp --config "$CFG" --out-dir "$OUT" --throughput || { echo "throughput failed"; exit 1; }
echo "done: $OUT"
