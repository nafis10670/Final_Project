"""Report on the computed metrics beyond the primary one (B1 to B3; exploratory).

Command line (needs NumPy, pandas, PyYAML and matplotlib):
    python -m loradiv.analysis.metrics_report --runs-dir backups/gaivi/runs \
        --reference-eval-dir backups/gaivi/runs/ref_a4f963/eval/step_0 --out analysis/<date>_metrics_report

  B1. Quality-conditioned diversity (CLAUDE.md Section 5.4). Per prompt, tau(x) is the median reward of the
      reference model's 16 samples (frozen at step 0). pass_rate is the fraction of samples with reward >= tau(x);
      cond_cosine_distance_v1 is cosine distance among the passing samples only (prompts with >= 2 passing samples;
      other prompts are left out of that checkpoint's mean). Both go through the matched-KL comparison of
      matched_kl.py with the study's bootstrap settings.
  B2. Across-input diversity (D13): for sample index k, the metric over sample k of all 200 prompts, averaged over k.
      It is one number per checkpoint, so prompts cannot be resampled: each run's values are interpolated onto the
      shared KL grid (first crossing, no extrapolation), D = mean over the grid of the seed-mean difference, and the
      interval resamples seeds only (3 per arm), so it is crude.
  B3. Non-primary per-input metrics (Vendi, EAD, distinct-1, distinct-2) on the KL axis, from the earlier
      matched_kl.py analyses. Units differ between metrics, so each D is also given relative to the reference
      arm's own diversity drop over the shared range (reference curve at KL 0 minus at the end of the range);
      it is left blank where the reference does not drop (EAD for full fine-tuning at beta 0.05).

Outputs in --out: b1_quality_conditioned.csv, b2_across_input.csv, b3_other_metrics.csv, report.md, inputs.txt,
figures/*.pdf and *.png.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from loradiv.analysis.length_confound import DEFAULT_COMPARISONS, read_comparisons, curves_figure, forest, load_comparisons
from loradiv.analysis.matched_kl import compare, interpolate_first_crossing, shared_grid
from loradiv.utils import atomic_write_text

COLUMNS = ["kl", "pass_rate", "cond_cosine_distance_v1"]
ACROSS = ["across_cosine_distance_v1", "across_vendi_v1"]
OTHER = ["vendi_v1", "ead_v1", "distinct1_v1", "distinct2_v1", "cosine_distance_v1"]


def add_across_input(comparisons, runs_dir, reference_eval_dir):
    """Add each run's across-input values, one per checkpoint (step 0 first), as (n_steps, 1) arrays."""
    ref = json.loads((Path(reference_eval_dir) / "metrics.json").read_text())
    done = set()
    for _, by_arm, _, _ in comparisons:
        for runs in by_arm.values():
            for run in runs:
                if run["run_id"] in done:
                    continue
                done.add(run["run_id"])
                steps = [json.loads((Path(runs_dir) / run["run_id"] / "eval" / f"step_{s}" / "metrics.json").read_text())
                         for s in run["steps"][1:]]
                for m in ACROSS:
                    run[m] = np.array([[ref[m]]] + [[s[m]] for s in steps], dtype=float)


def b1_table(comparisons, settings):
    rows = []
    for name, by_arm, reference, _ in comparisons:
        for arm in [a for a in by_arm if a != reference]:
            for metric in ("cond_cosine_distance_v1", "pass_rate"):
                s, c = compare(by_arm[arm], by_arm[reference], "kl", metric, settings["grid_points"],
                               settings["bootstrap"]["n_resamples"], settings["bootstrap"]["seed"],
                               settings["interval_level"], settings["prompt_resampling"])
                rows.append({"comparison": name, "arm": arm, "reference": reference, "metric": metric, "D": s["D"],
                             "lo": s["lo"], "hi": s["hi"], "kl_max": s["grid_max"],
                             "ref_start": float(c["ref_curve"].iloc[0]), "ref_end": float(c["ref_curve"].iloc[-1])})
    return pd.DataFrame(rows)


def across_curve(runs, metric, grid, picks):
    """Mean over the picked seeds of each run's run-level metric interpolated onto the KL grid."""
    return np.mean([interpolate_first_crossing(runs[i]["kl"].mean(axis=1), runs[i][metric][:, 0], grid)
                    for i in picks], axis=0)


def b2_table(comparisons, settings):
    rows = []
    tail = 100 * (1 - settings["interval_level"]) / 2
    for name, by_arm, reference, _ in comparisons:
        for arm in [a for a in by_arm if a != reference]:
            a_runs, r_runs = by_arm[arm], by_arm[reference]
            grid = shared_grid(a_runs + r_runs, "kl", settings["grid_points"])
            for metric in ACROSS:
                diff = across_curve(a_runs, metric, grid, range(len(a_runs))) - across_curve(r_runs, metric, grid, range(len(r_runs)))
                rng = np.random.default_rng(settings["bootstrap"]["seed"])
                boot = [np.nanmean(across_curve(a_runs, metric, grid, rng.integers(0, len(a_runs), len(a_runs)))
                                   - across_curve(r_runs, metric, grid, rng.integers(0, len(r_runs), len(r_runs))))
                        for _ in range(settings["bootstrap"]["n_resamples"])]
                lo, hi = np.percentile(boot, [tail, 100 - tail])
                ref_curve = across_curve(r_runs, metric, grid, range(len(r_runs)))
                rows.append({"comparison": name, "arm": arm, "reference": reference, "metric": metric,
                             "D": float(np.mean(diff)), "lo_seed_only": float(lo), "hi_seed_only": float(hi),
                             "kl_max": float(grid[-1]), "ref_start": float(ref_curve[0]), "ref_end": float(ref_curve[-1])})
    return pd.DataFrame(rows)


def b3_table(comparisons):
    rows = []
    for name, _, reference, folder in comparisons:
        s = pd.read_csv(Path(folder) / "summary.csv")
        d = pd.read_csv(Path(folder) / "diff_curves.csv")
        for _, r in s[(s["axis"] == "kl") & s["metric"].isin(OTHER)].iterrows():
            c = d[(d["axis"] == "kl") & (d["metric"] == r["metric"]) & (d["arm"] == r["arm"])]
            drop = float(c["ref_curve"].iloc[0] - c["ref_curve"].iloc[-1])
            scale = drop if drop > 0 else np.nan   # no relative D when the reference's diversity does not drop
            rows.append({"comparison": name, "arm": r["arm"], "reference": reference, "metric": r["metric"],
                         "D": r["D"], "lo": r["lo"], "hi": r["hi"], "kl_max": r["grid_max"], "ref_drop": drop,
                         "D_rel": r["D"] / scale, "lo_rel": r["lo"] / scale, "hi_rel": r["hi"] / scale})
    return pd.DataFrame(rows)


def figures(comparisons, b1, b3, delta, out):
    for name, by_arm, reference, _ in comparisons:
        curves_figure(name, by_arm, reference, "kl", "pass_rate", "KL from the reference (nats)",
                      "Pass rate (reward >= step-0 median)", "Pass rate against KL", out)
        curves_figure(name, by_arm, reference, "kl", "cond_cosine_distance_v1", "KL from the reference (nats)",
                      "Cosine distance among passing samples", "Quality-conditioned diversity against KL", out)
    t = b1[b1["metric"] == "cond_cosine_distance_v1"]
    forest([(f"{r.comparison}: {r.arm} vs {r.reference}", {"d": (r.D, r.lo, r.hi)}) for r in t.itertuples()],
           [("d", None)], "D: cosine distance among passing samples at matched KL (arm minus reference)",
           f"B1: quality-conditioned diversity (90% intervals; gray band: +/- delta = {delta}, for scale)", delta, out,
           "b1_quality_conditioned")
    t = b3[b3["metric"].isin(["vendi_v1", "ead_v1", "cosine_distance_v1"])]
    rows = []
    for (comp, arm, ref), g in t.groupby(["comparison", "arm", "reference"], sort=False):
        g = g.set_index("metric")
        rows.append((f"{comp}: {arm} vs {ref}", {m: (g.loc[m, "D_rel"], g.loc[m, "lo_rel"], g.loc[m, "hi_rel"])
                                                 for m in ("cosine_distance_v1", "vendi_v1", "ead_v1")}))
    forest(rows, [("cosine_distance_v1", "cosine distance (primary)"), ("vendi_v1", "Vendi"), ("ead_v1", "EAD")],
           "D relative to the reference's diversity drop over the shared KL range",
           "B3: metrics side by side, D / reference total drop (0 = same as reference; 0.05 = mean gap of 5% of its drop)", None, out,
           "b3_relative_d")


def table(df, cols, fmt):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(r[c]) else fmt.get(c, "{}").format(r[c]) for c in cols) + " |")
    return lines


def report(b1, b2, b3, settings):
    f4 = "{:+.4f}"
    lines = ["# Computed metrics beyond the primary one (B1 to B3; exploratory)", "",
             f"B1: {settings['bootstrap']['n_resamples']} hierarchical resamples, shared prompt draws, "
             f"{settings['interval_level']:.0%} intervals. B2: seed-only intervals (3 seeds per arm).", "",
             "## B1. Quality-conditioned diversity and pass rate at matched KL", ""]
    lines += table(b1, ["comparison", "arm", "metric", "D", "lo", "hi", "kl_max", "ref_start", "ref_end"],
                   {"D": f4, "lo": f4, "hi": f4, "kl_max": "{:.2f}", "ref_start": "{:.4f}", "ref_end": "{:.4f}"})
    lines += ["", "## B2. Across-input diversity at matched KL", ""]
    lines += table(b2, ["comparison", "arm", "metric", "D", "lo_seed_only", "hi_seed_only", "kl_max", "ref_start", "ref_end"],
                   {"D": f4, "lo_seed_only": f4, "hi_seed_only": f4, "kl_max": "{:.2f}", "ref_start": "{:.4f}",
                    "ref_end": "{:.4f}"})
    lines += ["", "## B3. Per-input metrics on the KL axis (D relative to the reference's drop)", ""]
    lines += table(b3, ["comparison", "arm", "metric", "D", "lo", "hi", "ref_drop", "D_rel", "lo_rel", "hi_rel"],
                   {"D": f4, "lo": f4, "hi": f4, "ref_drop": "{:.4f}", "D_rel": "{:+.3f}", "lo_rel": "{:+.3f}",
                    "hi_rel": "{:+.3f}"})
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--reference-eval-dir", required=True)
    parser.add_argument("--analysis-config", default="configs/analysis.yaml")
    parser.add_argument("--comparisons", default=DEFAULT_COMPARISONS, help="comparisons file (default: semester)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; analysis outputs are write-once")
    settings = yaml.safe_load(Path(args.analysis_config).read_text())
    import matplotlib
    matplotlib.use("Agg")

    comparison_list = read_comparisons(args.comparisons)
    comparisons = load_comparisons(args.runs_dir, args.reference_eval_dir, settings["delta"], COLUMNS, comparison_list)
    add_across_input(comparisons, args.runs_dir, args.reference_eval_dir)
    b1, b2, b3 = b1_table(comparisons, settings), b2_table(comparisons, settings), b3_table(comparisons)

    out.mkdir(parents=True)
    (out / "figures").mkdir()
    b1.to_csv(out / "b1_quality_conditioned.csv", index=False)
    b2.to_csv(out / "b2_across_input.csv", index=False)
    b3.to_csv(out / "b3_other_metrics.csv", index=False)
    figures(comparisons, b1, b3, settings["delta"], out / "figures")
    (out / "inputs.txt").write_text(f"runs_dir: {args.runs_dir}\nreference_eval_dir: {args.reference_eval_dir}\n"
                                    f"analysis_config: {args.analysis_config}\n"
                                    + "".join(f"{n}: {a} (reference {r}; earlier analysis {e})\n"
                                              for n, a, r, e in comparison_list))
    text = report(b1, b2, b3, settings)
    atomic_write_text(out / "report.md", text)
    print(text)


if __name__ == "__main__":
    main()
