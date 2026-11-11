#!/bin/bash
# Paper scope, Qwen2.5-1.5B-Instruct: pilot go/no-go report (CLAUDE.md Section 5.6 step 3; docs/decisions_paper.md P1).
# CPU only. Reads only the 5 pilot runs (full fine-tuning s0 to s2, r=4 s0, r=64 s0) and the 1.5B step-0 reference;
# it reads no other main-sweep run (P10). Same checks as the semester report (loradiv/analysis/pilot_check.py).
# Writes curves.csv, report.json, report.md to /data/nafisazad/lora-div/analysis/<date>_paper_q1.5b_pilot_check_<job id>/.
# Submit from the repo root on the GAIVI login node:
#   sbatch slurm/paper_pilot_check.sbatch
#SBATCH --job-name=q1.5b-pilot-check
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%j.out

set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div
export LORADIV_RUNS_DIR=/data/nafisazad/lora-div/runs
export TMPDIR=$HOME/tmp

cd "$HOME/lora-div"
echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"

python -m pytest tests/test_pilot_check.py tests/test_paper_configs.py -q
python -m loradiv.analysis.pilot_check --runs-list configs/paper/q1.5b_pilot_runs.txt \
    --reference-eval-dir "$LORADIV_RUNS_DIR/q1.5b_ref_52b8a2/eval/step_0" \
    --out "/data/nafisazad/lora-div/analysis/$(date +%Y-%m-%d)_paper_q1.5b_pilot_check_${SLURM_JOB_ID}"
