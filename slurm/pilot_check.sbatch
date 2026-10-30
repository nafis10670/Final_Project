#!/bin/bash
# Pilot go/no-go report (CLAUDE.md Section 5.6, step 3), CPU only. Reads the 5 evaluated pilot runs and the step-0
# reference; writes curves.csv, report.json, report.md to /data/nafisazad/lora-div/analysis/<date>_pilot_check_<job id>/.
# Submit after the pilot array, so it starts only if every pilot task succeeded:
#   sbatch --dependency=afterok:<pilot array job id> slurm/pilot_check.sbatch
#SBATCH --job-name=loradiv-pilot-check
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

python -m pytest tests/test_pilot_check.py -q
python -m loradiv.analysis.pilot_check --runs-list configs/semester/pilot_runs.txt \
    --reference-eval-dir "$LORADIV_RUNS_DIR/ref_a4f963/eval/step_0" \
    --out "/data/nafisazad/lora-div/analysis/$(date +%Y-%m-%d)_pilot_check_${SLURM_JOB_ID}"
