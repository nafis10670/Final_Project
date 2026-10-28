#!/bin/bash
# Replaces torchcodec in lora-div-vllm-cu129 with its CPU build (CPU only, no GPU requested).
# Why: the default PyPI torchcodec 0.17.0 links CUDA 13 (libnvrtc.so.13), which GPU52's driver cannot run,
# and `from vllm import LLM` imports it (smoke job 562458). vLLM uses it only to decode audio inputs.
# Also scans every shared library in the env for missing CUDA 13 libraries, then tests the vLLM import.
# Submit from the repo root on the GAIVI login node:  sbatch slurm/fix_torchcodec.sbatch
#SBATCH --job-name=fix-torchcodec
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%j.out

set -euo pipefail

# GAIVI /tmp has a 2 GB quota
export TMPDIR=$HOME/tmp
export PIP_CACHE_DIR=$HOME/.cache/pip

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div-vllm-cu129

echo "== before =="
pip show torchcodec | grep -E "^(Name|Version)"
pip install --force-reinstall --no-deps "torchcodec==0.17.0+cpu" --index-url https://download.pytorch.org/whl/cpu
echo "== after =="
pip show torchcodec | grep -E "^(Name|Version)"

echo "== shared libraries with a missing CUDA 13 dependency (should be none) =="
SITE=$CONDA_PREFIX/lib/python3.11/site-packages
find "$SITE" -name "*.so*" -type f | while read -r f; do
    ldd "$f" 2>/dev/null | grep -E "\.so\.13 => not found" | sed "s|^|$f:|" || true
done | sort -u > "$TMPDIR/cuda13_missing_$SLURM_JOB_ID.txt"
if [ -s "$TMPDIR/cuda13_missing_$SLURM_JOB_ID.txt" ]; then
    cat "$TMPDIR/cuda13_missing_$SLURM_JOB_ID.txt"
else
    echo "none"
fi

echo "== import test =="
python -c "import torchcodec; from vllm import LLM, SamplingParams; print('vllm import ok, torchcodec', torchcodec.__version__)"
