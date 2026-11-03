"""Primary-metric selection (D8) and the noise numbers for the equivalence margin delta (CLAUDE.md Section 5.5, item 6).

Uses only step 0 (the reference run) and the full fine-tuning runs. It refuses to load a LoRA run.

Command line (needs only NumPy, pandas and PyYAML; runs on a compute node or on the Mac from backups):
    python -m loradiv.analysis.select_metric --runs-dir <runs_dir> \
        --runs full_b0.1_s0_be13d0 full_b0.1_s1_93d2d1 full_b0.1_s2_0980e9 \
        --reference-eval-dir <runs_dir>/ref_a4f963/eval/step_0 --out <analysis dir>/<date>_select_metric

Per candidate metric:
  drop(seed, prompt) = step-0 value - final-checkpoint value, for the same prompt.
  score = mean drop over seeds and prompts / its hierarchical bootstrap SE (resample seeds, then prompts per seed).
Rule (D8): drop candidates with score <= 0; the highest score wins; if the top two are within 10% of the top
score and one of them is cosine distance, cosine distance wins.

For delta, per metric: the hierarchical bootstrap SE of the full fine-tuning final value (3 seeds), the implied
SE of a difference between two arms of 3 seeds each (sqrt(2) times that, assuming equal noise), and the smallest
delta for which a 90% or 95% interval centered on 0 fits inside [-delta, +delta]. Nafis picks delta.

Outputs in --out: report.json, report.md.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from loradiv.utils import atomic_write_json, atomic_write_text

CANDIDATES = ["cosine_distance_v1", "vendi_v1", "ead_v1", "distinct1_v1", "distinct2_v1"]
PREFERRED = "cosine_distance_v1"
TIE_MARGIN = 0.10


# ---------------------------------------------------------------- statistics

def hierarchical_bootstrap_means(values, n_resamples, seed):
    """Bootstrap distribution of the grand mean of `values` (n_seeds x n_prompts).

    Each resample draws seeds with replacement, then, for each drawn seed, prompts with replacement.
    """
    values = np.asarray(values, dtype=np.float64)
    n_seeds, n_prompts = values.shape
    rng = np.random.default_rng(seed)
    out = np.empty(n_resamples)
    for b in range(n_resamples):
        seeds = rng.integers(0, n_seeds, size=n_seeds)
        out[b] = np.mean([values[s, rng.integers(0, n_prompts, size=n_prompts)].mean() for s in seeds])
    return out


def metric_summary(step0, finals, n_resamples, seed):
    """D8 score and delta noise numbers for one metric. step0: (n_prompts,); finals: (n_seeds, n_prompts)."""
    step0, finals = np.asarray(step0, dtype=np.float64), np.asarray(finals, dtype=np.float64)
    drops = step0[None, :] - finals
    drop_se = hierarchical_bootstrap_means(drops, n_resamples, seed).std(ddof=1)
    final_se = hierarchical_bootstrap_means(finals, n_resamples, seed).std(ddof=1)
    mean_drop = drops.mean()
    arm_diff_se = math.sqrt(2) * final_se
    return {"step0": float(step0.mean()), "final_by_seed": [float(v) for v in finals.mean(axis=1)],
            "seed_sd": float(finals.mean(axis=1).std(ddof=1)),
            "mean_drop": float(mean_drop), "drop_se": float(drop_se),
            "score": float(mean_drop / drop_se) if drop_se > 0 else float("nan"),
            "final_se": float(final_se), "arm_diff_se": float(arm_diff_se),
            "min_delta_90": float(1.645 * arm_diff_se), "min_delta_95": float(1.96 * arm_diff_se)}


def select_primary(scores, preferred=PREFERRED, tie_margin=TIE_MARGIN):
    """Apply the D8 rule to {metric: score}; returns the chosen metric, or None if no score is above 0."""
    eligible = {m: s for m, s in scores.items() if s > 0}
    if not eligible:
        return None
    ranked = sorted(eligible, key=eligible.get, reverse=True)
    if len(ranked) > 1 and preferred in ranked[:2]:
        top, second = eligible[ranked[0]], eligible[ranked[1]]
        if top - second <= tie_margin * top:
            return preferred
    return ranked[0]


# ---------------------------------------------------------------- reading run outputs

def load_full_run_final(run_dir):
    """Per-prompt metrics at the final checkpoint of one full fine-tuning run; refuses any other treatment."""
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    if cfg["treatment"]["type"] != "full":
        raise SystemExit(f"{run_dir.name} is not a full fine-tuning run; D8 must never load a LoRA run")
    stop = json.loads((run_dir / "planned_steps.json").read_text())["stop_step"]
    return pd.read_parquet(run_dir / "eval" / f"step_{stop}" / "metrics_per_prompt.parquet").set_index("prompt_id")


def build_report(runs_dir, runs, reference_eval_dir, n_resamples, seed):
    ref = pd.read_parquet(Path(reference_eval_dir) / "metrics_per_prompt.parquet").set_index("prompt_id").sort_index()
    finals = [load_full_run_final(Path(runs_dir) / r).sort_index() for r in runs]
    for f in finals:
        assert list(f.index) == list(ref.index), "prompt sets differ between step 0 and a final checkpoint"
    metrics = {m: metric_summary(ref[m].to_numpy(), np.stack([f[m].to_numpy() for f in finals]), n_resamples, seed)
               for m in CANDIDATES}
    primary = select_primary({m: s["score"] for m, s in metrics.items()})
    return {"runs": list(runs), "reference_eval_dir": str(reference_eval_dir), "n_prompts": len(ref),
            "bootstrap": {"n_resamples": n_resamples, "seed": seed}, "metrics": metrics, "primary_metric": primary}


def report_markdown(report):
    lines = ["# Primary-metric selection (D8) and delta noise", "",
             f"Full fine-tuning runs: {', '.join(report['runs'])}; {report['n_prompts']} prompts; "
             f"{report['bootstrap']['n_resamples']} hierarchical bootstrap resamples (seed {report['bootstrap']['seed']}).", "",
             f"**Primary metric: {report['primary_metric']}**", "",
             "| Metric | Step 0 | Final (by seed) | Mean drop | Drop SE | Score |", "|---|---|---|---|---|---|"]
    for m, s in report["metrics"].items():
        finals = ", ".join(f"{v:.4f}" for v in s["final_by_seed"])
        lines.append(f"| {m} | {s['step0']:.4f} | {finals} | {s['mean_drop']:.4f} | {s['drop_se']:.4f} | {s['score']:.2f} |")
    lines += ["", "## Noise numbers for delta (full fine-tuning, final checkpoint)", "",
              "| Metric | Seed SD | Final SE | Arm-difference SE | Min delta (90%) | Min delta (95%) |",
              "|---|---|---|---|---|---|"]
    for m, s in report["metrics"].items():
        lines.append(f"| {m} | {s['seed_sd']:.4f} | {s['final_se']:.4f} | {s['arm_diff_se']:.4f} | "
                     f"{s['min_delta_90']:.4f} | {s['min_delta_95']:.4f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="run IDs of the full fine-tuning runs")
    parser.add_argument("--reference-eval-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; analysis outputs are write-once")
    report = build_report(args.runs_dir, args.runs, args.reference_eval_dir, args.n_resamples, args.seed)
    out.mkdir(parents=True)
    atomic_write_json(out / "report.json", report)
    atomic_write_text(out / "report.md", report_markdown(report))
    print(report_markdown(report))


if __name__ == "__main__":
    main()
