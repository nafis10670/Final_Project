"""The remaining analyses promised in CLAUDE.md Section 5.5 (items 2, 3 and 4). All are exploratory: the primary
test stays the matched-KL comparison of matched_kl.py.

Command line (needs NumPy, pandas, PyYAML and matplotlib):
    python -m loradiv.analysis.promised_analyses --runs-dir backups/gaivi/runs \
        --reference-eval-dir backups/gaivi/runs/ref_a4f963/eval/step_0 --out analysis/<date>_promised_analyses

  A1. Matched reward (item 2). matched_kl.py already ran every comparison on the win-rate axis as well; this
      collects those results next to the KL-axis results and draws diversity against win rate.
  A2. Per-prompt KL concentration (item 4). For each run, find where its mean KL first reaches 2, 4 and 6 nats
      (first crossing, D33) and interpolate every prompt's KL and diversity linearly between the two checkpoints
      around it. Measures over the 200 prompts: SD of per-prompt KL, its 90th percentile, the share of total KL
      held by the top 10% of prompts, and the Spearman correlation of per-prompt KL with the per-prompt change
      in diversity from step 0. Arm value = mean over seeds; arm minus reference with a hierarchical bootstrap
      (seeds, then one prompt draw shared by all runs). A level that a run never reaches is skipped.
  A3. Joint KL and reward matching (item 3). On the shared KL grid of matched_kl.py, keep only the points where the
      arm's and the reference's seed-mean win-rate curves are within +/-0.01 of each other; D is the mean diversity
      difference over those points, with the same bootstrap on that fixed point set. Fewer than 5 of the 50 points
      means "no genuine overlap" and no D.

Diversity is cosine_distance_v1 throughout. Outputs in --out: a1_matched_reward.csv, a2_concentration.csv,
a3_joint.csv, report.md, inputs.txt, figures/*.pdf and *.png.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from loradiv.analysis.length_confound import DEFAULT_COMPARISONS, read_comparisons, curves_figure, forest, load_comparisons, spearman
from loradiv.analysis.matched_kl import arm_curve, shared_grid
from loradiv.utils import atomic_write_text

METRIC = "cosine_distance_v1"
COLUMNS = ["kl", "win_rate", METRIC]
LEVELS = [2.0, 4.0, 6.0]
MEASURES = ["sd", "p90", "top10_share", "rho_kl_ddiv"]
CONCENTRATION_RESAMPLES = 2000
JOINT_TOLERANCE, MIN_JOINT_POINTS = 0.01, 5


# ---------------------------------------------------------------- A1

def matched_reward_table(comparisons):
    """Win-rate-axis and KL-axis results of the earlier matched_kl.py analyses, side by side, every metric."""
    rows = []
    for name, _, reference, folder in comparisons:
        s = pd.read_csv(Path(folder) / "summary.csv")
        for (arm, metric), g in s.groupby(["arm", "metric"], sort=False):
            g = g.set_index("axis")
            w, k = g.loc["win_rate"], g.loc["kl"]
            rows.append({"comparison": name, "arm": arm, "reference": reference, "metric": metric,
                         "D_reward": w["D"], "lo_reward": w["lo"], "hi_reward": w["hi"], "win_rate_max": w["grid_max"],
                         "partial_resamples": int(w["n_resamples_partial"]), "D_kl": k["D"], "lo_kl": k["lo"],
                         "hi_kl": k["hi"], "kl_max": k["grid_max"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- A2

def at_mean_kl(run, level, prompts=None):
    """(per-prompt KL, per-prompt diversity change from step 0) where the run's mean KL first reaches `level`.

    Linear interpolation between the two checkpoints around the first crossing (D33). None if never reached.
    """
    kl, div = run["kl"], run[METRIC]
    if prompts is not None:
        kl, div = kl[:, prompts], div[:, prompts]
    m = kl.mean(axis=1)
    for k in range(len(m) - 1):
        if m[k] != m[k + 1] and min(m[k], m[k + 1]) <= level <= max(m[k], m[k + 1]):
            t = (level - m[k]) / (m[k + 1] - m[k])
            return kl[k] + t * (kl[k + 1] - kl[k]), div[k] + t * (div[k + 1] - div[k]) - div[0]
    return None


def concentration(kl_p, ddiv_p):
    """The four A2 measures for one run at one level."""
    top = np.sort(kl_p)[::-1][:max(1, len(kl_p) // 10)]
    return {"sd": float(np.std(kl_p, ddof=1)), "p90": float(np.percentile(kl_p, 90)),
            "top10_share": float(top.sum() / kl_p.sum()), "rho_kl_ddiv": spearman(kl_p, ddiv_p)}


def arm_measures(runs, level, rng=None, prompts=None):
    """Mean over seeds of the A2 measures (seeds resampled if `rng` is given); None if a run misses the level."""
    picks = range(len(runs)) if rng is None else rng.integers(0, len(runs), size=len(runs))
    values = []
    for i in picks:
        point = at_mean_kl(runs[i], level, prompts)
        if point is None:
            return None
        values.append(concentration(*point))
    return {m: float(np.mean([v[m] for v in values])) for m in MEASURES}


def concentration_table(comparisons, n_resamples, seed, level_ci):
    rows = []
    tail = 100 * (1 - level_ci) / 2
    for name, by_arm, reference, _ in comparisons:
        n_prompts = by_arm[reference][0]["kl"].shape[1]
        for arm in [a for a in by_arm if a != reference]:
            for level in LEVELS:
                a, r = arm_measures(by_arm[arm], level), arm_measures(by_arm[reference], level)
                if a is None or r is None:
                    rows += [{"comparison": name, "arm": arm, "reference": reference, "level": level, "measure": m,
                              "status": "level not reached"} for m in MEASURES]
                    continue
                rng, boot, skipped = np.random.default_rng(seed), [], 0
                for _ in range(n_resamples):
                    prompts = rng.integers(0, n_prompts, size=n_prompts)
                    ba, br = arm_measures(by_arm[arm], level, rng, prompts), arm_measures(by_arm[reference], level, rng, prompts)
                    if ba is None or br is None:
                        skipped += 1
                        continue
                    boot.append([ba[m] - br[m] for m in MEASURES])
                lo, hi = np.percentile(np.array(boot), [tail, 100 - tail], axis=0)
                for j, m in enumerate(MEASURES):
                    rows.append({"comparison": name, "arm": arm, "reference": reference, "level": level, "measure": m,
                                 "arm_value": a[m], "ref_value": r[m], "diff": a[m] - r[m], "lo": lo[j], "hi": hi[j],
                                 "skipped_resamples": skipped, "status": "ok"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- A3

def joint_compare(arm_runs, ref_runs, n_points, n_resamples, seed, level_ci):
    """D over the shared-KL grid points where the two seed-mean win-rate curves are within JOINT_TOLERANCE."""
    grid = shared_grid(arm_runs + ref_runs, "kl", n_points)
    gap = arm_curve(arm_runs, "kl", "win_rate", grid) - arm_curve(ref_runs, "kl", "win_rate", grid)
    keep = np.abs(gap) <= JOINT_TOLERANCE
    row = {"n_points": int(keep.sum()), "kl_max": float(grid[-1]), "mean_abs_win_rate_gap": float(np.mean(np.abs(gap))),
           "kept_kl_min": float(grid[keep].min()) if keep.any() else np.nan,
           "kept_kl_max": float(grid[keep].max()) if keep.any() else np.nan}
    if keep.sum() < MIN_JOINT_POINTS:
        return row | {"D": np.nan, "lo": np.nan, "hi": np.nan, "status": "no genuine overlap"}
    diff = arm_curve(arm_runs, "kl", METRIC, grid) - arm_curve(ref_runs, "kl", METRIC, grid)
    rng = np.random.default_rng(seed)
    n_prompts = ref_runs[0]["kl"].shape[1]
    boot = []
    for _ in range(n_resamples):
        shared = rng.integers(0, n_prompts, size=n_prompts)
        d = (arm_curve(arm_runs, "kl", METRIC, grid, rng, shared) - arm_curve(ref_runs, "kl", METRIC, grid, rng, shared))[keep]
        if not np.isnan(d).all():
            boot.append(np.nanmean(d))
    tail = 100 * (1 - level_ci) / 2
    lo, hi = np.percentile(boot, [tail, 100 - tail])
    return row | {"D": float(diff[keep].mean()), "lo": float(lo), "hi": float(hi), "status": "ok"}


def joint_table(comparisons, settings):
    rows = []
    for name, by_arm, reference, _ in comparisons:
        for arm in [a for a in by_arm if a != reference]:
            r = joint_compare(by_arm[arm], by_arm[reference], settings["grid_points"],
                              settings["bootstrap"]["n_resamples"], settings["bootstrap"]["seed"], settings["interval_level"])
            rows.append({"comparison": name, "arm": arm, "reference": reference} | r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures and report

def figures(comparisons, a1, a2, a3, delta, out):
    for name, by_arm, reference, _ in comparisons:
        curves_figure(name, by_arm, reference, "win_rate", METRIC, "Win rate against the reference",
                      "Diversity (mean pairwise cosine distance)", "Diversity against win rate", out)
    t = a1[a1["metric"] == METRIC]
    forest([(f"{r.comparison}: {r.arm} vs {r.reference}",
             {"rw": (r.D_reward, r.lo_reward, r.hi_reward), "kl": (r.D_kl, r.lo_kl, r.hi_kl)}) for r in t.itertuples()],
           [("rw", "matched win rate"), ("kl", "matched KL (primary)")],
           "D: diversity difference (cosine distance; arm minus reference)",
           f"A1: matched win rate next to matched KL (90% intervals; gray band: +/- delta = {delta})", delta, out,
           "a1_matched_reward")
    for measure in MEASURES:
        t = a2[(a2["measure"] == measure) & (a2["status"] == "ok")]
        rows = []
        for (comp, arm, ref), g in t.groupby(["comparison", "arm", "reference"], sort=False):
            g = g.set_index("level")
            rows.append((f"{comp}: {arm} vs {ref}", {lv: (g.loc[lv, "diff"], g.loc[lv, "lo"], g.loc[lv, "hi"])
                                                     for lv in LEVELS if lv in g.index}))
        forest(rows, [(lv, f"mean KL {lv:g} nats") for lv in LEVELS],
               f"Arm minus reference: {measure} of per-prompt KL", f"A2: per-prompt KL concentration, {measure} "
               "(90% hierarchical bootstrap intervals)", None, out, f"a2_{measure}")
    t = a3[a3["status"] == "ok"]
    forest([(f"{r.comparison}: {r.arm} vs {r.reference} ({r.n_points} pts)", {"j": (r.D, r.lo, r.hi)})
            for r in t.itertuples()], [("j", None)], "D at matched KL and win rate (cosine distance; arm minus reference)",
           f"A3: joint KL and win-rate matching (|win-rate gap| <= {JOINT_TOLERANCE}; gray band: +/- delta)", delta, out,
           "a3_joint")


def table(df, cols, fmt):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(r[c]) else fmt.get(c, "{}").format(r[c]) for c in cols) + " |")
    return lines


def report(a1, a2, a3, settings):
    f4 = "{:+.4f}"
    lines = ["# Promised analyses A1 to A3 (exploratory)", "",
             f"Diversity metric: {METRIC}. A1 and A3: {settings['bootstrap']['n_resamples']} hierarchical resamples, "
             f"shared prompt draws, {settings['interval_level']:.0%} intervals. A2: {CONCENTRATION_RESAMPLES} resamples.",
             "", "## A1. Matched win rate next to matched KL (cosine distance)", ""]
    lines += table(a1[a1["metric"] == METRIC], ["comparison", "arm", "D_reward", "lo_reward", "hi_reward", "win_rate_max",
                                                "partial_resamples", "D_kl", "lo_kl", "hi_kl"],
                   {"D_reward": f4, "lo_reward": f4, "hi_reward": f4, "win_rate_max": "{:.3f}",
                    "D_kl": f4, "lo_kl": f4, "hi_kl": f4})
    lines += ["", "## A2. Per-prompt KL concentration (arm minus reference)", ""]
    lines += table(a2, ["comparison", "arm", "level", "measure", "arm_value", "ref_value", "diff", "lo", "hi",
                        "skipped_resamples", "status"],
                   {"level": "{:g}", "arm_value": "{:.4f}", "ref_value": "{:.4f}", "diff": f4, "lo": f4, "hi": f4,
                    "skipped_resamples": "{:.0f}"})
    lines += ["", f"## A3. Joint KL and win-rate matching (|win-rate gap| <= {JOINT_TOLERANCE})", ""]
    lines += table(a3, ["comparison", "arm", "n_points", "kept_kl_min", "kept_kl_max", "kl_max",
                        "mean_abs_win_rate_gap", "D", "lo", "hi", "status"],
                   {"kept_kl_min": "{:.2f}", "kept_kl_max": "{:.2f}", "kl_max": "{:.2f}",
                    "mean_abs_win_rate_gap": "{:.4f}", "D": f4, "lo": f4, "hi": f4})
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
    a1 = matched_reward_table(comparisons)
    a2 = concentration_table(comparisons, CONCENTRATION_RESAMPLES, settings["bootstrap"]["seed"], settings["interval_level"])
    a3 = joint_table(comparisons, settings)

    out.mkdir(parents=True)
    (out / "figures").mkdir()
    a1.to_csv(out / "a1_matched_reward.csv", index=False)
    a2.to_csv(out / "a2_concentration.csv", index=False)
    a3.to_csv(out / "a3_joint.csv", index=False)
    figures(comparisons, a1, a2, a3, settings["delta"], out / "figures")
    (out / "inputs.txt").write_text(f"runs_dir: {args.runs_dir}\nreference_eval_dir: {args.reference_eval_dir}\n"
                                    f"analysis_config: {args.analysis_config}\n"
                                    + "".join(f"{n}: {a} (reference {r}; earlier analysis {e})\n"
                                              for n, a, r, e in comparison_list))
    text = report(a1, a2, a3, settings)
    atomic_write_text(out / "report.md", text)
    print(text)


if __name__ == "__main__":
    main()
