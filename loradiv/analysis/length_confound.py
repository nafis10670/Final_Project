"""Length-confound check, stages L1 to L3 (failure analysis; exploratory).

Command line (needs NumPy, pandas, PyYAML and matplotlib):
    python -m loradiv.analysis.length_confound --runs-dir backups/gaivi/runs \
        --reference-eval-dir backups/gaivi/runs/ref_a4f963/eval/step_0 --out analysis/<date>_length_confound

Why: the sequence-level KL adds the log-ratio over every response token, so at a fixed per-token divergence it
grows with response length. The diversity metrics can also depend on length. If the arms differ in length at
matched KL, part of the matched-KL difference D could be a length effect, not a rank effect.

  L1. Length at matched KL. The matched-KL comparison of matched_kl.py, with mean response length (tokens)
      and truncation rate in place of a diversity metric. D is in tokens (or truncation-rate units).
  L2. Per-token KL axis. The matched comparison of diversity (cosine distance, EAD) with per-token KL as the
      x-axis. Per prompt, per-token KL = sum of the samples' log-ratios / sum of their response lengths.
      The D values on the sequence-KL axis, from the earlier analyses, are shown next to them. The delta
      verdict for cosine distance is a robustness check; the primary test stays on sequence KL (Section 5.5).
  L3. Does diversity move with length?
      a. Across prompts: Spearman correlation of per-prompt diversity with per-prompt mean length, at step 0
         and at each run's final checkpoint (mean over seeds).
      b. Within prompts: for each arm, pool its runs and checkpoints (step 0 included), subtract each
         (run, prompt) mean over checkpoints, and fit diversity = b_len * length / 100 + b_kl * KL by least
         squares. b_len is the diversity change per 100 tokens at fixed KL. Interval: prompt bootstrap, one
         prompt draw shared by all runs of the arm.
      c. Length-implied gap: b_len of the comparison's reference arm times the L1 length difference / 100.
         If it is small next to delta, the length difference cannot explain D.

Bootstrap settings for L1 and L2 come from the analysis config (shared prompt draws, 90% interval).
Outputs in --out: l1_length.csv, l2_per_token_kl.csv, l3_correlations.csv, l3_slopes.csv, l3_implied_gap.csv,
report.md, inputs.txt, figures/*.pdf and *.png.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from loradiv.analysis.matched_kl import check_arm_label, compare, load_run, read_arms, verdict
from loradiv.utils import atomic_write_text

# (name, arms file, reference arm, earlier matched-KL analysis with the sequence-KL D values), one per line of a
# comparisons file. The default file holds the semester comparisons; a paper-scope file lists the 1.5B ones (P14).
DEFAULT_COMPARISONS = "configs/semester/comparisons.txt"


def read_comparisons(path=DEFAULT_COMPARISONS):
    """[(name, arms file, reference arm, earlier folder)] from a file with one comparison per line."""
    lines = [line.split() for line in Path(path).read_text().splitlines() if line.strip() and not line.startswith("#")]
    assert all(len(parts) == 4 for parts in lines), f"{path}: each line needs 4 fields"
    return [tuple(parts) for parts in lines]

COLUMNS = ["kl", "kl_per_token", "mean_n_tokens", "truncation_rate", "cosine_distance_v1", "ead_v1"]
DIVERSITY = ["cosine_distance_v1", "ead_v1"]
SLOPE_RESAMPLES = 1000


# ---------------------------------------------------------------- loading

def load_comparisons(runs_dir, reference_eval_dir, delta, columns=COLUMNS, comparisons=None):
    """[(name, {arm: [run arrays]}, reference arm, earlier folder)]. Each run is read once and shared.

    `comparisons` is a list from read_comparisons(); None means the semester list.
    """
    comparisons = read_comparisons() if comparisons is None else comparisons
    ref = pd.read_parquet(Path(reference_eval_dir) / "metrics_per_prompt.parquet").set_index("prompt_id").sort_index()
    cache, out = {}, []
    for name, arms_file, reference, earlier in comparisons:
        by_arm = {}
        for arm, run_id in read_arms(arms_file):
            run_dir = Path(runs_dir) / run_id
            check_arm_label(arm, yaml.safe_load((run_dir / "config.yaml").read_text()), delta)
            if run_id not in cache:
                cache[run_id] = load_run(run_dir, ref, columns) | {"run_id": run_id}
            by_arm.setdefault(arm, []).append(cache[run_id])
        out.append((name, by_arm, reference, earlier))
    return out


def unique_arms(comparisons):
    """{arm label: runs}, one entry per distinct set of runs (the first label seen names it)."""
    seen, arms = set(), {}
    for _, by_arm, _, _ in comparisons:
        for arm, runs in by_arm.items():
            key = tuple(r["run_id"] for r in runs)
            if key not in seen:
                seen.add(key)
                arms[arm] = runs
    return arms


# ---------------------------------------------------------------- L1 and L2

def matched(comparisons, axis, metrics, settings):
    """matched_kl.compare for every non-reference arm of every comparison, on `axis`, for each metric."""
    rows = []
    for name, by_arm, reference, _ in comparisons:
        for arm in [a for a in by_arm if a != reference]:
            for metric in metrics:
                s, c = compare(by_arm[arm], by_arm[reference], axis, metric, settings["grid_points"],
                               settings["bootstrap"]["n_resamples"], settings["bootstrap"]["seed"],
                               settings["interval_level"], settings["prompt_resampling"])
                s.update(comparison=name, arm=arm, reference=reference, ref_mean=float(c["ref_curve"].mean()))
                rows.append(s)
    return pd.DataFrame(rows)


def add_sequence_kl_d(l2, comparisons, delta, primary):
    """Join the sequence-KL D values of the earlier analyses; add the delta verdict for the primary metric."""
    earlier = []
    for name, _, _, folder in comparisons:
        s = pd.read_csv(Path(folder) / "summary.csv")
        s = s[s["axis"] == "kl"][["arm", "metric", "D", "lo", "hi"]]
        earlier.append(s.rename(columns={"D": "D_seq", "lo": "lo_seq", "hi": "hi_seq"}).assign(comparison=name))
    l2 = l2.merge(pd.concat(earlier), on=["comparison", "arm", "metric"], how="left")
    l2["verdict"] = [verdict(lo, hi, delta) if m == primary else "" for m, lo, hi in zip(l2["metric"], l2["lo"], l2["hi"])]
    return l2


# ---------------------------------------------------------------- L3

def spearman(a, b):
    """Spearman rank correlation of two 1-D arrays, ignoring pairs with a NaN."""
    ok = ~(np.isnan(a) | np.isnan(b))
    ra, rb = pd.Series(a[ok]).rank().to_numpy(), pd.Series(b[ok]).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def correlations(arms, ref_run):
    """L3a: Spearman correlation across prompts of diversity with mean length, at step 0 and final checkpoints."""
    rows = [{"arm": "reference model", "step": "0", "metric": m, "n_runs": 1,
             "rho_mean": spearman(ref_run[m][0], ref_run["mean_n_tokens"][0]), "rho_min": np.nan, "rho_max": np.nan}
            for m in DIVERSITY]
    for arm, runs in arms.items():
        for m in DIVERSITY:
            rho = [spearman(r[m][-1], r["mean_n_tokens"][-1]) for r in runs]
            rows.append({"arm": arm, "step": "final", "metric": m, "n_runs": len(runs),
                         "rho_mean": float(np.mean(rho)), "rho_min": float(min(rho)), "rho_max": float(max(rho))})
    return pd.DataFrame(rows)


def within_prompt_slope(runs, metric, prompts=None):
    """L3b: (b_len per 100 tokens, b_kl per nat, within-prompt correlation of length and KL).

    Pools every (run, prompt, checkpoint) of `runs`; each (run, prompt) series is centered on its mean over
    checkpoints, so only changes within a prompt during training enter the fit. No intercept is needed.
    """
    ys, lens, kls = [], [], []
    for run in runs:
        y, ln, kl = run[metric], run["mean_n_tokens"] / 100, run["kl"]
        if prompts is not None:
            y, ln, kl = y[:, prompts], ln[:, prompts], kl[:, prompts]
        ys.append(y - np.nanmean(y, axis=0))
        lens.append(ln - ln.mean(axis=0))
        kls.append(kl - kl.mean(axis=0))
    y, ln, kl = (np.concatenate([a.ravel() for a in arrays]) for arrays in (ys, lens, kls))
    ok = ~np.isnan(y)
    coef = np.linalg.lstsq(np.column_stack([ln[ok], kl[ok]]), y[ok], rcond=None)[0]
    return float(coef[0]), float(coef[1]), float(np.corrcoef(ln[ok], kl[ok])[0, 1])


def slopes(arms, n_resamples, seed, level):
    """L3b for every arm and diversity metric, with a prompt-bootstrap interval for b_len."""
    rows = []
    tail = 100 * (1 - level) / 2
    for arm, runs in arms.items():
        n_prompts = runs[0]["kl"].shape[1]
        for m in DIVERSITY:
            b_len, b_kl, r_len_kl = within_prompt_slope(runs, m)
            rng = np.random.default_rng(seed)
            boot = [within_prompt_slope(runs, m, rng.integers(0, n_prompts, size=n_prompts))[0]
                    for _ in range(n_resamples)]
            lo, hi = np.percentile(boot, [tail, 100 - tail])
            rows.append({"arm": arm, "metric": m, "b_len_per_100_tokens": b_len, "lo": float(lo), "hi": float(hi),
                         "b_kl_per_nat": b_kl, "within_prompt_corr_len_kl": r_len_kl})
    return pd.DataFrame(rows)


def implied_gap(l1, slope_table, comparisons, arms):
    """L3c: b_len of the reference arm times the L1 length difference (cosine distance units).

    The range uses the ends of both intervals: the smallest and largest of the four products.
    """
    rows = []
    for name, by_arm, reference, _ in comparisons:
        # the slope table names each set of runs once (for example full_b0.1 is listed as full)
        ref_ids = [r["run_id"] for r in by_arm[reference]]
        ref_label = next(a for a, runs in arms.items() if [r["run_id"] for r in runs] == ref_ids)
        s = slope_table[(slope_table["arm"] == ref_label) & (slope_table["metric"] == "cosine_distance_v1")].iloc[0]
        for _, r in l1[(l1["comparison"] == name) & (l1["metric"] == "mean_n_tokens")].iterrows():
            ends = [b * d / 100 for b in (s["lo"], s["hi"]) for d in (r["lo"], r["hi"])]
            rows.append({"comparison": name, "arm": r["arm"], "reference": reference,
                         "D_length_tokens": r["D"], "b_len_reference": s["b_len_per_100_tokens"],
                         "implied_gap": s["b_len_per_100_tokens"] * r["D"] / 100,
                         "implied_lo": min(ends), "implied_hi": max(ends)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def run_curve(run, x, y):
    return run[x].mean(axis=1), np.nanmean(run[y], axis=1)


def curves_figure(name, by_arm, reference, x, y, xlabel, ylabel, title, out):
    """One panel per non-reference arm: its runs against the reference runs. Thin: seeds; thick: seed mean."""
    import matplotlib.pyplot as plt
    from loradiv.analysis.presentation_figures import BLUE, ORANGE, save, style_axes

    arms = [a for a in by_arm if a != reference]
    fig, axes = plt.subplots(1, len(arms), figsize=(3.2 * len(arms) + 0.6, 3.4), sharex=True, sharey=True,
                             squeeze=False)
    for ax, arm in zip(axes[0], arms):
        for label, color, marker in ((reference, ORANGE, "s"), (arm, BLUE, "o")):
            curves = [run_curve(r, x, y) for r in by_arm[label]]
            for cx, cy in curves:
                ax.plot(cx, cy, color=color, lw=0.8, alpha=0.35)
            mx, my = np.mean([c[0] for c in curves], axis=0), np.mean([c[1] for c in curves], axis=0)
            ax.plot(mx, my, color=color, lw=2, marker=marker, ms=4.5, mec="white", mew=0.8, label=label)
        ax.set_title(f"{arm} against {reference}", fontsize=10)
        ax.legend(frameon=False, fontsize=8.5)
        ax.set_xlabel(xlabel, fontsize=9)
        style_axes(ax)
    axes[0, 0].set_ylabel(ylabel, fontsize=9)
    fig.suptitle(f"{title} ({name}; thin lines: seeds, thick: seed mean)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, f"{y}_vs_{x}_{name}")
    plt.close(fig)


def forest(rows, columns, xlabel, title, delta, out, fname):
    """Rows = (label, {column: (D, lo, hi)}); one marker style per column; +/- delta band if delta is given."""
    import matplotlib.pyplot as plt
    from loradiv.analysis.presentation_figures import AQUA, BAND, BLUE, INK, MUTED, ORANGE, save, style_axes

    styles = [(BLUE, "o"), (ORANGE, "s"), (AQUA, "^")]
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(rows) + 1.2))
    if delta is not None:
        ax.axvspan(-delta, delta, color=BAND, lw=0, zorder=0)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    offsets = np.linspace(-0.15, 0.15, len(columns)) if len(columns) > 1 else [0.0]
    for i, (label, values) in enumerate(rows):
        for (col, legend), (color, marker), off in zip(columns, styles, offsets):
            if col not in values or values[col] is None:
                continue
            d, lo, hi = values[col]
            y = -i + off
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(d, y, marker, color=color, ms=6, mec="white", mew=1.2, zorder=3,
                    label=legend if i == 0 else None)
    ax.set_yticks([-i for i in range(len(rows))])
    ax.set_yticklabels([label for label, _ in rows], fontsize=9, color=INK)
    ax.tick_params(axis="y", length=0)
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=9)
    if len(columns) > 1:
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=len(columns))
    ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    save(fig, out, fname)
    plt.close(fig)


def figures(comparisons, l1, l2, delta, out):
    for name, by_arm, reference, _ in comparisons:
        curves_figure(name, by_arm, reference, "kl", "mean_n_tokens", "KL from the reference (nats)",
                      "Mean response length (tokens)", "Response length against KL", out)
        curves_figure(name, by_arm, reference, "kl_per_token", "cosine_distance_v1",
                      "Per-token KL (nats per token)", "Diversity (mean pairwise cosine distance)",
                      "Diversity against per-token KL", out)
    t = l1[l1["metric"] == "mean_n_tokens"]
    forest([(f"{r.comparison}: {r.arm} vs {r.reference}", {"d": (r.D, r.lo, r.hi)}) for r in t.itertuples()],
           [("d", None)], "Length difference at matched sequence KL (tokens; arm minus reference)",
           "L1: response length at matched KL (90% hierarchical bootstrap intervals)", None, out, "l1_length_difference")
    t = l2[l2["metric"] == "cosine_distance_v1"]
    forest([(f"{r.comparison}: {r.arm} vs {r.reference}",
             {"tok": (r.D, r.lo, r.hi), "seq": (r.D_seq, r.lo_seq, r.hi_seq)}) for r in t.itertuples()],
           [("tok", "per-token KL axis"), ("seq", "sequence KL axis (earlier analyses)")],
           "D: diversity difference at matched KL (cosine distance; arm minus reference)",
           f"L2: D on the per-token KL axis next to the sequence KL axis (gray band: +/- delta = {delta})",
           delta, out, "l2_d_by_axis")


# ---------------------------------------------------------------- report

def table(df, cols, fmt):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt.get(c, "{}").format(r[c]) for c in cols) + " |")
    return lines


def report(l1, l2, corr, slope_table, gap, settings):
    f4 = "{:+.4f}"
    lines = ["# Length-confound check (L1 to L3; exploratory)", "",
             f"Bootstrap for L1 and L2: {settings['bootstrap']['n_resamples']} hierarchical resamples, prompts drawn "
             f"{settings['prompt_resampling']}, {settings['interval_level']:.0%} intervals, "
             f"{settings['grid_points']} grid points. L3b: {SLOPE_RESAMPLES} prompt resamples.", "",
             "## L1. Length and truncation at matched sequence KL", ""]
    t = l1.assign(interval=[f"[{lo:+.1f}, {hi:+.1f}]" if m == "mean_n_tokens" else f"[{lo:+.3f}, {hi:+.3f}]"
                            for m, lo, hi in zip(l1["metric"], l1["lo"], l1["hi"])])
    lines += table(t, ["comparison", "arm", "reference", "metric", "D", "interval", "ref_mean", "grid_max"],
                   {"D": "{:+.3f}", "ref_mean": "{:.3f}", "grid_max": "{:.2f}"})
    lines += ["", "## L2. Diversity at matched per-token KL, next to the sequence-KL result", ""]
    t = l2.assign(interval=[f"[{lo:+.4f}, {hi:+.4f}]" for lo, hi in zip(l2["lo"], l2["hi"])],
                  interval_seq=[f"[{lo:+.4f}, {hi:+.4f}]" for lo, hi in zip(l2["lo_seq"], l2["hi_seq"])])
    lines += table(t, ["comparison", "arm", "metric", "D", "interval", "grid_max", "D_seq", "interval_seq", "verdict"],
                   {"D": f4, "D_seq": f4, "grid_max": "{:.4f}"})
    lines += ["", "## L3a. Spearman correlation across prompts: diversity against mean length", ""]
    lines += table(corr, ["arm", "step", "metric", "n_runs", "rho_mean", "rho_min", "rho_max"],
                   {"rho_mean": "{:+.3f}", "rho_min": "{:+.3f}", "rho_max": "{:+.3f}"})
    lines += ["", "## L3b. Within-prompt slope of diversity on length at fixed KL", ""]
    t = slope_table.assign(interval=[f"[{lo:+.5f}, {hi:+.5f}]" for lo, hi in zip(slope_table["lo"], slope_table["hi"])])
    lines += table(t, ["arm", "metric", "b_len_per_100_tokens", "interval", "b_kl_per_nat", "within_prompt_corr_len_kl"],
                   {"b_len_per_100_tokens": "{:+.5f}", "b_kl_per_nat": "{:+.5f}", "within_prompt_corr_len_kl": "{:+.3f}"})
    lines += ["", "## L3c. Length-implied diversity gap (cosine distance units)", ""]
    t = gap.assign(range=[f"[{lo:+.4f}, {hi:+.4f}]" for lo, hi in zip(gap["implied_lo"], gap["implied_hi"])])
    lines += table(t, ["comparison", "arm", "reference", "D_length_tokens", "b_len_reference", "implied_gap", "range"],
                   {"D_length_tokens": "{:+.1f}", "b_len_reference": "{:+.5f}", "implied_gap": f4})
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
    delta = settings["delta"]
    comparison_list = read_comparisons(args.comparisons)
    import matplotlib
    matplotlib.use("Agg")

    comparisons = load_comparisons(args.runs_dir, args.reference_eval_dir, delta, comparisons=comparison_list)
    arms = unique_arms(comparisons)
    l1 = matched(comparisons, "kl", ["mean_n_tokens", "truncation_rate"], settings)
    l2 = add_sequence_kl_d(matched(comparisons, "kl_per_token", DIVERSITY, settings), comparisons, delta,
                           settings["primary_metric"])
    ref_run = next(iter(arms.values()))[0]          # every run's step 0 row is the reference evaluation
    corr = correlations(arms, ref_run)
    slope_table = slopes(arms, SLOPE_RESAMPLES, settings["bootstrap"]["seed"], settings["interval_level"])
    gap = implied_gap(l1, slope_table, comparisons, arms)

    out.mkdir(parents=True)
    (out / "figures").mkdir()
    for fname, df in (("l1_length", l1), ("l2_per_token_kl", l2), ("l3_correlations", corr),
                      ("l3_slopes", slope_table), ("l3_implied_gap", gap)):
        df.to_csv(out / f"{fname}.csv", index=False)
    figures(comparisons, l1, l2, delta, out / "figures")
    (out / "inputs.txt").write_text(f"runs_dir: {args.runs_dir}\nreference_eval_dir: {args.reference_eval_dir}\n"
                                    f"analysis_config: {args.analysis_config}\n"
                                    + "".join(f"{n}: {a} (reference {r}; sequence-KL D from {e})\n"
                                              for n, a, r, e in comparison_list))
    text = report(l1, l2, corr, slope_table, gap, settings)
    atomic_write_text(out / "report.md", text)
    print(text)


if __name__ == "__main__":
    main()
