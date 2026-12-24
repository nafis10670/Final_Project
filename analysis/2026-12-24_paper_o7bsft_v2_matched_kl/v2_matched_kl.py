"""OLMo-2-7B-SFT matched-KL robustness test on cosine_distance_v2 (docs/decisions_paper.md P36, P45, P53, P76).

Same method as OLMo-2-1B-SFT (analysis/2026-12-01_paper_o1bsft_v2_matched_kl/v2_matched_kl.py). It uses
loradiv.analysis.matched_kl.compare (KL axis, grid from step 0 to the shared reach, first crossing, hierarchical
bootstrap with shared prompt draws) and the 9 standard checkpoints (P65, P74), with two changes:
  - metric: cosine_distance_v2, the v1 metric over non-degenerate samples (window 32, threshold -6, P53);
  - prompts: only those with >= 4 clean samples at step 0 and at every used checkpoint of all runs (P45).
KL stays the estimator over all samples (P36). For comparison, cosine_distance_v1 is rerun on the same prompts, so a
change from the primary test can be split into "fewer prompts" and "degenerate samples removed".
A robustness check only: it never replaces the primary verdict (P77).

Runs on GAIVI, where the per-sample files are: slurm/paper_v2_matched_kl.sbatch.
Outputs in --out (a new folder): per_prompt_v2.parquet, rates.csv, summary.csv, diff_curves.csv, report.md.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import loradiv.analysis.matched_kl as mk
from loradiv.degeneration import MIN_CLEAN, flag_samples, load_eval_dir, per_prompt_v2, shared_prompts

COLUMNS = ("kl", "cosine_distance_v1", "cosine_distance_v2")


def find_run(run_id, runs_dirs):
    """The folder of a run: it must be in exactly one of `runs_dirs` (LoRA on /data, full fine-tuning on /CSSAI)."""
    found = [d / run_id for d in runs_dirs if (d / run_id).is_dir()]
    if len(found) != 1:
        raise SystemExit(f"{run_id}: found in {len(found)} of the runs folders, expected 1")
    return found[0]


def checkpoint_table(eval_dir):
    """Per prompt: n_samples, n_clean, n_empty, cosine_distance_v2, plus kl and cosine_distance_v1 from the run's metrics."""
    _, lps, emb = load_eval_dir(eval_dir)
    flags = flag_samples(lps)
    t = per_prompt_v2(flags, emb).set_index("prompt_id")
    t["n_empty"] = flags.groupby("prompt_id")["n_tokens"].apply(lambda s: int((s <= 1).sum()))
    m = pd.read_parquet(Path(eval_dir) / "metrics_per_prompt.parquet").set_index("prompt_id")
    return t.join(m[["kl", "cosine_distance_v1"]])


def compare_job(job):
    """One comparison: an arm against full fine-tuning, for one metric."""
    arm, metric, arm_runs, ref_runs, st = job
    s, c = mk.compare(arm_runs, ref_runs, "kl", metric, st["grid_points"], st["bootstrap"]["n_resamples"],
                      st["bootstrap"]["seed"], st["interval_level"], st["prompt_resampling"])
    v = mk.verdict(s["lo"], s["hi"], st["delta_v2"]) if metric == "cosine_distance_v2" else "same prompts, for comparison"
    return {"arm": arm, "metric": metric, **s, "verdict": v}, c.assign(arm=arm, metric=metric)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--arms", type=Path, required=True)
    parser.add_argument("--reference-eval-dir", type=Path, required=True)
    parser.add_argument("--analysis-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    settings = yaml.safe_load(args.analysis_config.read_text())
    if settings.get("delta_v2") is None:
        raise SystemExit("delta_v2 is not set in the analysis config; it must be fixed before LoRA _v2 values are read")
    pairs = mk.read_arms(args.arms)
    folders = {run_id: find_run(run_id, args.runs_dir) for _, run_id in pairs}
    for arm, run_id in pairs:   # label check before any evaluation output is read
        mk.check_arm_label(arm, yaml.safe_load((folders[run_id] / "config.yaml").read_text()), settings["delta_v2"])
    args.out.mkdir(parents=True)   # fails if the folder exists: analysis outputs are write-once

    # Every checkpoint is independent, so the tables are built in parallel; the order is kept.
    steps = {r: mk.checkpoint_steps(folders[r]) for _, r in pairs}
    dirs = [args.reference_eval_dir] + [folders[r] / "eval" / f"step_{s}" for _, r in pairs for s in steps[r]]
    with ProcessPoolExecutor(args.workers) as pool:
        built = list(pool.map(checkpoint_table, dirs))
    step0, rest = built[0], iter(built[1:])
    for t in built[1:]:
        assert list(t.index) == list(step0.index), "prompt set differs from step 0"
    tables = {r: [step0] + [next(rest) for _ in steps[r]] for _, r in pairs}

    rates = pd.DataFrame([{"arm": arm, "run_id": r, "step": s,
                           "degenerate_rate": 1 - t.n_clean.sum() / t.n_samples.sum(),
                           "empty_rate": t.n_empty.sum() / t.n_samples.sum()}
                          for arm, r in pairs for s, t in zip([0] + steps[r], tables[r])])
    rates.to_csv(args.out / "rates.csv", index=False)
    long = pd.concat([t.reset_index().assign(run_id=r, step=s) for _, r in pairs for s, t in zip([0] + steps[r], tables[r])])
    long.to_parquet(args.out / "per_prompt_v2.parquet", index=False)

    keep = shared_prompts([t.reset_index() for t in built], k=MIN_CLEAN)
    by_arm = {}
    for arm, r in pairs:
        by_arm.setdefault(arm, []).append(
            {c: np.stack([t.loc[keep, c].to_numpy(dtype=float) for t in tables[r]]) for c in COLUMNS})
    ref_arm = settings["reference_arm"]
    jobs = [(arm, metric, by_arm[arm], by_arm[ref_arm], settings)
            for arm in by_arm if arm != ref_arm for metric in ("cosine_distance_v2", "cosine_distance_v1")]
    with ProcessPoolExecutor(args.workers) as pool:   # each comparison keeps its own fixed seed
        results = list(pool.map(compare_job, jobs))
    summary = pd.DataFrame([s for s, _ in results])
    summary.to_csv(args.out / "summary.csv", index=False)
    pd.concat([c for _, c in results], ignore_index=True).to_csv(args.out / "diff_curves.csv", index=False)

    cols = ["arm", "metric", "D", "se", "lo", "hi", "grid_max", "n_resamples_partial", "verdict"]
    mean_rates = rates.pivot_table(index="step", columns="arm", values=["degenerate_rate", "empty_rate"]).round(4)
    lines = ["# Matched-KL robustness test: cosine_distance_v2", "",
             "**Robustness check. Not the primary verdict.**", "",
             f"Runs: {args.arms}; standard checkpoints {steps[pairs[0][1]]}.",
             f"delta_v2 = {settings['delta_v2']}; interval {settings['interval_level']}; "
             f"{settings['bootstrap']['n_resamples']} resamples, prompts drawn {settings['prompt_resampling']}; "
             f"prompts kept (>= {MIN_CLEAN} clean everywhere): {len(keep)} of {len(step0)}.", "",
             "```", summary[cols].round(4).to_string(index=False), "```", "",
             "## Degenerate rate and empty-response rate (mean over seeds)", "", "```", mean_rates.to_string(), "```", ""]
    (args.out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
