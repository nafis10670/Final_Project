#!/bin/bash
# Paper scope, Qwen2.5-1.5B-Instruct (docs/decisions_paper.md P1, job B): full-scale step-0 evaluation of the
# untuned 1.5B model. It is the reference every 1.5B checkpoint is compared against, it measures generation,
# log-prob, reward and embedding throughput at full scale (timing.json), and it is the D6 early warning:
# is 1.5B Instruct already low in diversity?
# Frozen protocol (CLAUDE.md Section 5.4): 200 prompts x 16 samples, temperature 1.0, top_p 1.0, top_k off,
# repetition penalty 1.0, max_new_tokens 1024, vLLM generation, HF teacher-forced log-probs, 8B reward model.
# Run directory: $LORADIV_RUNS_DIR/q1.5b_ref_<config hash>/ (scope.txt says "paper").
# Resumable: every stage skips if its .done marker exists.
# Submit from the repo root on the GAIVI login node:  sbatch slurm/paper_step0.sbatch
# Llama-3.2-1B (P33):  sbatch --job-name=l1b-step0 slurm/paper_step0.sbatch configs/paper/l1b_base.yaml
# OLMo-2-7B-SFT (P57):  sbatch --job-name=o7bsft-step0 --mem=96G --time=06:00:00 slurm/paper_step0.sbatch configs/paper/o7bsft_base.yaml
#SBATCH --job-name=q1.5b-step0
#SBATCH --partition=CSSAI
#SBATCH --nodelist=GPU52
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%j.out

set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div
export LORADIV_VLLM_PYTHON=$HOME/.conda/envs/lora-div-vllm-cu129/bin/python   # same vLLM env as the semester runs

export HF_HOME=/general/nafisazad/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export HF_HUB_OFFLINE=1   # models are pre-downloaded at the pinned revisions (Llama is gated, P31)
export LORADIV_RUNS_DIR=/data/nafisazad/lora-div/runs
export TMPDIR=$HOME/tmp PIP_CACHE_DIR=$HOME/.cache/pip CONDA_PKGS_DIRS=$HOME/.conda/pkgs   # /tmp quota is 2 GB
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS"
CFG=${1:-configs/paper/q1.5b_base.yaml}   # P33: any paper base config, for example configs/paper/l1b_base.yaml
REF_05B=$LORADIV_RUNS_DIR/ref_a4f963/eval/step_0   # 0.5B step 0 (job 563663), for the printout only

cd "$HOME/lora-div"
echo "commit: $(git rev-parse HEAD)  dirty files: $(git status --porcelain | wc -l)"
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}  config: $CFG"
nvidia-smi --query-gpu=index,name,driver_version,memory.used,memory.total --format=csv

python -m pytest -q tests   # full suite: shared code must keep passing (CLAUDE.md Section 8)

python -c "
from huggingface_hub import snapshot_download
from loradiv.utils import load_config
m = load_config('$CFG')['model']
print('model snapshot:', snapshot_download(m['name'], revision=m['revision'], ignore_patterns=['original/*']))"

# The run ID names the model (<run_tag>_ref_<hash>, e.g. q1.5b_ref_52b8a2); evaluate.py's default would be ref_<hash>.
REF_ID=$(python -c "
from loradiv.utils import load_config, make_run_id, resolve_config
cfg = resolve_config(load_config('$CFG'))
print(make_run_id(cfg['run_tag'] + '_ref', cfg))")
RUN_DIR=$LORADIV_RUNS_DIR/$REF_ID
echo "run dir: $RUN_DIR"

python -m loradiv.evaluate --config "$CFG" --step0 --run-dir "$RUN_DIR"

# D6 early warning: step-0 diversity of 1.5B next to 0.5B (context only; never one comparison, D1).
python -c "
import json
rows = [('0.5B ref_a4f963', '$REF_05B'), ('$REF_ID', '$RUN_DIR/eval/step_0')]
keys = ['cosine_distance_v1', 'vendi_v1', 'ead_v1', 'distinct1_v1', 'distinct2_v1', 'mean_n_tokens', 'kl']
for name, d in rows:
    m = json.load(open(d + '/metrics.json'))
    means = m['per_prompt_means']
    print(name, {k: (round(means[k]['mean'], 4), round(means[k]['se'], 4)) for k in keys if k in means},
          'truncation', round(m['truncation_rate'], 4), 'seq_gap', m.get('sampler_recompute_seq_gap'))
    print('  timing', json.load(open(d + '/timing.json')))"
echo "done: $RUN_DIR"
