#!/bin/bash
# CPU-only checks on a compute node (the login node cannot import NumPy):
#   1. the unit tests, with the lora-div environment's package versions;
#   2. the KL diagnostic (loradiv.check_kl) on any eval directories given as arguments.
# Submit from the repo root on the GAIVI login node:
#   sbatch slurm/checks.sbatch [<eval dir> ...]
#SBATCH --job-name=loradiv-checks
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%j.out

set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div
export HF_HOME=/general/nafisazad/hf
export TMPDIR=$HOME/tmp

cd "$HOME/lora-div"
echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"

python -m pytest tests/ -q
if [ "$#" -gt 0 ]; then
    python -m loradiv.check_kl "$@"
fi
