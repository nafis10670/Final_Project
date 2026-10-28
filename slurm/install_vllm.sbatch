#!/bin/bash
# Builds the separate vLLM environment `lora-div-vllm` (CPU only, no GPU requested).
# evaluate.py runs generation with it when configs set generation.python to its interpreter.
# Submit from the repo root on the GAIVI login node:  sbatch slurm/install_vllm.sbatch
#SBATCH --job-name=install-vllm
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

source /apps/anaconda3/etc/profile.d/conda.sh
conda create -y -n lora-div-vllm python=3.11   # fails if the env already exists, so nothing is overwritten
conda activate lora-div-vllm

pip install vllm pandas pyarrow pyyaml

echo "== versions =="
python -c "import torch, transformers, vllm; print('vllm', vllm.__version__); print('torch', torch.__version__, 'built for CUDA', torch.version.cuda); print('transformers', transformers.__version__)"
echo "== pip freeze =="
pip freeze
