#!/bin/bash
# Builds the vLLM environment `lora-div-vllm-cu129` with CUDA 12.9 builds (CPU only, no GPU requested).
# Why cu129: GPU52's driver (565.57.01) supports CUDA <= 12.7, so the default CUDA 13 wheels cannot run;
# CUDA 12.x minor-version compatibility lets 12.9 builds run on any R525+ driver.
# No vLLM release ships a cu126 wheel; +cu129 is the only CUDA 12 build.
# Submit from the repo root on the GAIVI login node:  sbatch slurm/install_vllm_cu129.sbatch
#SBATCH --job-name=install-vllm-cu129
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%j.out

set -euo pipefail

# GAIVI /tmp has a 2 GB quota
export TMPDIR=$HOME/tmp
export PIP_CACHE_DIR=$HOME/.cache/pip
export CONDA_PKGS_DIRS=$HOME/.conda/pkgs

VLLM_WHEEL=https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl
TORCH_INDEX=https://download.pytorch.org/whl/cu129

source /apps/anaconda3/etc/profile.d/conda.sh
conda create -y -n lora-div-vllm-cu129 python=3.11   # fails if the env already exists, so nothing is overwritten
conda activate lora-div-vllm-cu129

# torch first, from the cu129 index, at the versions vLLM 0.32.0 pins
pip install torch==2.13.0+cu129 torchvision==0.28.0+cu129 torchaudio==2.11.0+cu129 --index-url $TORCH_INDEX
pip install "vllm @ $VLLM_WHEEL" pandas pyarrow pyyaml --extra-index-url $TORCH_INDEX

echo "== versions =="
python -c "import torch, transformers, vllm; print('vllm', vllm.__version__); print('torch', torch.__version__, 'built for CUDA', torch.version.cuda); print('transformers', transformers.__version__)"
echo "== CUDA 13 packages (should be none) =="
pip freeze | grep -i -E "cu13|cuda-toolkit" || echo "none"
echo "== pip freeze =="
pip freeze
