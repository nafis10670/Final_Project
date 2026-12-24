"""OLMo-2-7B-SFT: noise numbers and the D38 margin for cosine_distance_v2 (P36, P45, P53). Step 0 and full fine-tuning only.

Same method as OLMo-2-1B-SFT (analysis/2026-12-01_paper_o1bsft_v2_margin/v2_margin.py). It reads only the runs named
on the command line and refuses any run that is not full fine-tuning. For step 0 and the 9 standard checkpoints
(P65, P74) of each run: degeneration flags (window 32, threshold -6) and per-prompt cosine_distance_v2. Prompts kept:
at least k = 4 clean samples at every one of these checkpoints. Then the D8 noise numbers on step 0 against the final
checkpoint, and delta_v2 = 20% of the mean drop (the D38 rule).

Runs on GAIVI, where the per-sample files are: slurm/paper_v2_margin.sbatch.
Outputs in --out (a new folder): per_prompt_v2.parquet, report.json, report.md.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from loradiv.analysis.matched_kl import checkpoint_steps
from loradiv.analysis.select_metric import metric_summary
from loradiv.degeneration import MIN_CLEAN, flag_samples, load_eval_dir, per_prompt_v2, shared_prompts


def checkpoint_table(job):
    """Per-prompt cosine_distance_v2, clean-sample count and empty-response count for one checkpoint."""
    eval_dir, run, step = job
    _, lps, emb = load_eval_dir(eval_dir)
    flags = flag_samples(lps)
    t = per_prompt_v2(flags, emb)
    t["n_empty"] = flags.groupby("prompt_id", sort=True)["n_tokens"].apply(lambda s: int((s <= 1).sum())).to_numpy()
    t["run"], t["step"] = run, step
    return t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="full fine-tuning run IDs")
    parser.add_argument("--reference-eval-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    jobs, finals = [(args.reference_eval_dir, "step0", 0)], {}
    for r in args.runs:
        treatment = yaml.safe_load((args.runs_dir / r / "config.yaml").read_text())["treatment"]
        if treatment["type"] != "full":
            raise SystemExit(f"{r} is not a full fine-tuning run; LoRA stays unread until delta_v2 is recorded")
        steps = checkpoint_steps(args.runs_dir / r)
        finals[r] = steps[-1]
        jobs += [(args.runs_dir / r / "eval" / f"step_{s}", r, s) for s in steps]
    args.out.mkdir(parents=True)   # fails if the folder exists: analysis outputs are write-once

    with ProcessPoolExecutor(args.workers) as pool:   # checkpoints are independent
        tables = list(pool.map(checkpoint_table, jobs))
    long = pd.concat(tables, ignore_index=True)
    long.to_parquet(args.out / "per_prompt_v2.parquet", index=False)

    keep = shared_prompts(tables, k=MIN_CLEAN)

    def values(run, step):
        return long[(long.run == run) & (long.step == step)].set_index("prompt_id").loc[keep, "cosine_distance_v2"].to_numpy()

    s = metric_summary(values("step0", 0), np.stack([values(r, finals[r]) for r in args.runs]), 10000, 0)
    sums = long.groupby(["run", "step"])[["n_samples", "n_clean", "n_empty"]].sum().reset_index()
    rates = pd.DataFrame({"run": sums.run, "step": sums.step, "degenerate_rate": 1 - sums.n_clean / sums.n_samples,
                          "empty_rate": sums.n_empty / sums.n_samples}).round(4)
    report = {"k": MIN_CLEAN, "n_prompts_kept": len(keep), "n_prompts_total": int(long.prompt_id.nunique()),
              **s, "delta_v2_d38": round(0.2 * s["mean_drop"], 4), "rates": rates.to_dict(orient="records")}
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    lines = ["# cosine_distance_v2 margin (step 0 and full fine-tuning only)", "",
             f"Runs: {', '.join(args.runs)}", "",
             f"Prompts kept (>= {MIN_CLEAN} clean samples at every checkpoint): {len(keep)} of {report['n_prompts_total']}", "",
             f"Step 0: {s['step0']:.4f}; final by seed: {', '.join(f'{v:.4f}' for v in s['final_by_seed'])}",
             f"Mean drop {s['mean_drop']:.4f} (SE {s['drop_se']:.4f}, score {s['score']:.2f}); seed SD {s['seed_sd']:.4f}; "
             f"arm-difference SE {s['arm_diff_se']:.4f}; min delta (90%) {s['min_delta_90']:.4f}",
             f"**D38 delta_v2 = 20% of the drop = {report['delta_v2_d38']}**", "",
             "## Degenerate and empty rates", "", "```", rates.to_string(index=False), "```", ""]
    (args.out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
