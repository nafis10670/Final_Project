#!/bin/bash
# Read-only diagnostic (CPU only): repeated prompt_id values in UltraFeedback train_prefs.
# Found by data job 562535 (draw_subsets: "duplicate example IDs"). Writes nothing except the SLURM log.
# Submit from the repo root on the GAIVI login node:  sbatch slurm/diag_duplicates.sbatch
#SBATCH --job-name=diag-duplicates
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/data/nafisazad/lora-div/slurm/%x-%j.out

set -euo pipefail

source /apps/anaconda3/etc/profile.d/conda.sh
conda activate lora-div
export HF_HOME=/general/nafisazad/hf
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TMPDIR=$HOME/tmp

cd "$HOME/lora-div"
echo "commit: $(git rev-parse HEAD)  host: $(hostname)"

python - <<'EOF'
import collections, json
from loradiv import data
from loradiv.utils import load_config, resolve_config

cfg = resolve_config(load_config("configs/base.yaml"))
d, t = cfg["data"], cfg["training"]
rows = data._load_split(d["dataset"], d["train_split"], d["dataset_revision"])

counts = collections.Counter(r["prompt_id"] for r in rows)
repeated = {k for k, v in counts.items() if v > 1}
groups = collections.defaultdict(list)
for r in rows:
    if r["prompt_id"] in repeated:
        groups[r["prompt_id"]].append(r)

def same(rs, key):
    return len({json.dumps(key(r), sort_keys=True) for r in rs}) == 1

out = {
    "rows": len(rows), "unique_ids": len(counts), "repeated_ids": len(repeated),
    "rows_with_repeated_ids": sum(counts[k] for k in repeated),
    "max_rows_per_id": max(counts.values()),
    "groups_same_prompt_text": sum(same(rs, lambda r: r["prompt"]) for rs in groups.values()),
    "groups_same_chosen_and_rejected": sum(same(rs, lambda r: [r["chosen"], r["rejected"]]) for rs in groups.values()),
    "groups_same_scores": sum(same(rs, lambda r: [r["score_chosen"], r["score_rejected"]]) for rs in groups.values()),
}

# The D16 filter, then what option A (drop every repeated prompt_id) would remove from the kept rows.
kept, filter_counts = data.filter_pairs(rows, data._tokenizer(cfg), t["max_length"], t["max_prompt_length"])
out["d16_filter_counts"] = filter_counts
out["kept_rows_with_repeated_ids"] = sum(k in repeated for k in kept)
out["kept_after_option_A"] = sum(k not in repeated for k in kept)
out["needed"] = d["subset_size"] + d["val_size"]
print(json.dumps(out, indent=2))
EOF
