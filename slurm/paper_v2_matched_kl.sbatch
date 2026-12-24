#!/bin/bash
# Paper scope, OLMo-2-7B-SFT: cosine_distance_v2 matched-KL robustness check (P36, P53, P76). CPU only.
# Reads the per-sample files of step 0 and the 15 main-sweep runs (LoRA on /data, full fine-tuning on /CSSAI).
# Writes per_prompt_v2.parquet, rates.csv, summary.csv, diff_curves.csv, report.md to
# /data/nafisazad/lora-div/analysis/paper_o7bsft_v2_matched_kl_<job id>/.
# Submit from the repo root on the GAIVI login node:
#   sbatch slurm/paper_v2_matched_kl.sbatch
#SBATCH --job-name=o7bsft-v2-matched-kl
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%j.out

set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div
export TMPDIR=$HOME/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.

cd "$HOME/lora-div"
echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"

python analysis/2026-12-24_paper_o7bsft_v2_matched_kl/v2_matched_kl.py \
    --runs-dir /data/nafisazad/lora-div/runs /CSSAI/nafisazad/lora-div/runs \
    --arms configs/paper/o7bsft_main_arms.txt \
    --reference-eval-dir /data/nafisazad/lora-div/runs/o7bsft_ref_9d815a/eval/step_0 \
    --analysis-config configs/paper/o7bsft_analysis.yaml \
    --out "/data/nafisazad/lora-div/analysis/paper_o7bsft_v2_matched_kl_${SLURM_JOB_ID}" --workers 4
