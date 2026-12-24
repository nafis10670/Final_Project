#!/bin/bash
# Paper scope, OLMo-2-7B-SFT: margin for the cosine_distance_v2 robustness check (P36, P53, P75). CPU only.
# Reads step 0 and the 3 full fine-tuning runs; it reads no LoRA run.
# Writes per_prompt_v2.parquet, report.json, report.md to /data/nafisazad/lora-div/analysis/paper_o7bsft_v2_margin_<job id>/.
# Submit from the repo root on the GAIVI login node:
#   sbatch slurm/paper_v2_margin.sbatch
#SBATCH --job-name=o7bsft-v2-margin
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%j.out

set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div
export TMPDIR=$HOME/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.

cd "$HOME/lora-div"
echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"

python analysis/2026-12-23_paper_o7bsft_v2_margin/v2_margin.py \
    --runs-dir /CSSAI/nafisazad/lora-div/runs \
    --runs o7bsft_full_b0.1_s0_b85f26 o7bsft_full_b0.1_s1_b5ae4c o7bsft_full_b0.1_s2_87c916 \
    --reference-eval-dir /data/nafisazad/lora-div/runs/o7bsft_ref_9d815a/eval/step_0 \
    --out "/data/nafisazad/lora-div/analysis/paper_o7bsft_v2_margin_${SLURM_JOB_ID}" --workers 4
