"""Equal-step against matched-KL comparison (exploratory; motivates the matched-KL design).

Command line (needs NumPy, pandas, PyYAML and matplotlib):
    python -m loradiv.analysis.equal_step --runs-dir backups/gaivi/runs \
        --reference-eval-dir backups/gaivi/runs/ref_a4f963/eval/step_0 --out analysis/<date>_equal_step

Why: a study that compares fine-tuning methods at the same training step (or only at the end of training) mixes
the effect of the update type with how far each arm moves from the reference. This script measures that
comparison on the same runs, so it can be shown next to the matched-KL result of matched_kl.py. Tests: tests/test_equal_step.py.

Every run of a comparison saves checkpoints at the same steps (planned_steps.json), so no interpolation is needed:
  1. At each checkpoint step, an arm's value is the mean over its seeds of the mean over prompts.
  2. diff(step) = arm value minus reference value, for each metric, for KL and for win rate.
  3. Two summaries per metric: "final", diff at the last step (the usual end-of-training comparison), and
     "mean_over_steps", the mean of diff over the checkpoint steps (step 0 left out: there diff is 0).
  4. Hierarchical bootstrap with the settings of the analysis config (seeds drawn within each arm, one shared
     prompt draw per resample for every run), interval level from the config.
  5. The matched-KL D for the same comparison and metric is read from the earlier analysis folder.
The delta verdict on the equal-step values is exploratory: it shows what an equal-step study would conclude.
The primary test stays the matched-KL one (Section 5.5).

Outputs in --out: summary.csv, step_curves.csv, report.md, inputs.txt, figures/*.pdf and *.png.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from loradiv.analysis.length_confound import DEFAULT_COMPARISONS, load_comparisons, read_comparisons
from loradiv.analysis.matched_kl import METRICS, arm_curve, verdict
from loradiv.utils import atomic_write_text

QUANTITIES = METRICS + ["kl", "win_rate"]


def add_step_axis(comparisons):
    """Add a (n_steps, n_prompts) "step" array to every run and check that all runs share the same steps."""
    for name, by_arm, _, _ in comparisons:
        steps = None
        for runs in by_arm.values():
            for run in runs:
                if steps is None:
                    steps = run["steps"]
                assert run["steps"] == steps, f"{name}: {run['run_id']} has different checkpoint steps"
                if "step" not in run:
                    n_prompts = run["kl"].shape[1]
                    run["step"] = np.repeat(np.array(run["steps"], float)[:, None], n_prompts, axis=1)
    return comparisons


def compare_steps(arm_runs, ref_runs, quantity, n_resamples, seed, level):
    """diff(step) for one quantity, its pointwise bootstrap interval, and the two summaries with intervals."""
    steps = np.array(ref_runs[0]["steps"], float)
    arm = arm_curve(arm_runs, "step", quantity, steps)
    ref = arm_curve(ref_runs, "step", quantity, steps)
    rng = np.random.default_rng(seed)
    n_prompts = ref_runs[0]["kl"].shape[1]
    diffs = []
    for _ in range(n_resamples):
        shared = rng.integers(0, n_prompts, size=n_prompts)
        diffs.append(arm_curve(arm_runs, "step", quantity, steps, rng, shared)
                     - arm_curve(ref_runs, "step", quantity, steps, rng, shared))
    diffs = np.array(diffs)
    tail = 100 * (1 - level) / 2
    point_lo, point_hi = np.percentile(diffs, [tail, 100 - tail], axis=0)
    curves = pd.DataFrame({"step": steps.astype(int), "arm_value": arm, "ref_value": ref, "diff": arm - ref,
                           "diff_lo": point_lo, "diff_hi": point_hi})
    summaries = []
    for stat, point, boot in (("final", (arm - ref)[-1], diffs[:, -1]),
                              ("mean_over_steps", (arm - ref)[1:].mean(), diffs[:, 1:].mean(axis=1))):
        lo, hi = np.percentile(boot, [tail, 100 - tail])
        summaries.append({"quantity": quantity, "stat": stat, "D_step": float(point),
                          "se": float(boot.std(ddof=1)), "lo": float(lo), "hi": float(hi)})
    return summaries, curves


def matched_kl_d(folder):
    """{(arm, metric): (D, lo, hi)} on the KL axis from an earlier matched_kl.py folder."""
    s = pd.read_csv(Path(folder) / "summary.csv")
    s = s[s["axis"] == "kl"]
    return {(a, m): (d, lo, hi) for a, m, d, lo, hi in zip(s["arm"], s["metric"], s["D"], s["lo"], s["hi"])}


def run_analysis(comparisons, settings):
    delta, primary = settings["delta"], settings["primary_metric"]
    rows, curves = [], []
    for name, by_arm, reference, earlier in comparisons:
        kl_d = matched_kl_d(earlier)
        for arm in [a for a in by_arm if a != reference]:
            for quantity in QUANTITIES:
                summaries, c = compare_steps(by_arm[arm], by_arm[reference], quantity,
                                             settings["bootstrap"]["n_resamples"], settings["bootstrap"]["seed"],
                                             settings["interval_level"])
                d_kl, lo_kl, hi_kl = kl_d.get((arm, quantity), (np.nan, np.nan, np.nan))
                for s in summaries:
                    s.update(comparison=name, arm=arm, reference=reference, D_kl=d_kl, lo_kl=lo_kl, hi_kl=hi_kl,
                             verdict_step=verdict(s["lo"], s["hi"], delta) if quantity == primary else "",
                             verdict_kl=verdict(lo_kl, hi_kl, delta) if quantity == primary else "")
                    rows.append(s)
                curves.append(c.assign(comparison=name, arm=arm, reference=reference, quantity=quantity))
    first = ["comparison", "arm", "reference", "quantity", "stat"]
    summary = pd.DataFrame(rows)
    return summary[first + [c for c in summary.columns if c not in first]], pd.concat(curves, ignore_index=True)


# ---------------------------------------------------------------- report and figures

# Validated pair from presentation_figures.py (CVD Delta E >= 24.7); marker shape repeats the identity.
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, BAND = "#0b0b0b", "#52514e", "#e4e3df"


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8.5)
    ax.grid(color=BAND, lw=0.6)
    ax.set_axisbelow(True)


def forest(summary, primary, delta, out_dir, label):
    """Primary metric: equal-step D (final step) and matched-KL D with intervals, one row per comparison arm."""
    import matplotlib.pyplot as plt

    s = summary[(summary["quantity"] == primary) & (summary["stat"] == "final")].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(s) + 1.3))
    ax.axvspan(-delta, delta, color=BAND, lw=0, zorder=0)
    ax.axvline(0, color=MUTED, lw=0.8)
    for i, r in s.iterrows():
        y = -i
        ax.plot([r["lo"], r["hi"]], [y + 0.13] * 2, color=ORANGE, lw=2, zorder=2)
        ax.plot(r["D_step"], y + 0.13, "o", color=ORANGE, ms=6, mec="white", mew=1, zorder=3,
                label="equal step (final checkpoint)" if i == 0 else None)
        ax.plot([r["lo_kl"], r["hi_kl"]], [y - 0.13] * 2, color=BLUE, lw=2, zorder=2)
        ax.plot(r["D_kl"], y - 0.13, "s", color=BLUE, ms=6, mec="white", mew=1, zorder=3,
                label="matched KL (primary test)" if i == 0 else None)
    ax.set_yticks(-s.index)
    ax.set_yticklabels([f"{c}: {a} vs {ref}" for c, a, ref in zip(s["comparison"], s["arm"], s["reference"])])
    ax.tick_params(axis="y", length=0)
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Arm minus reference ({primary}); gray band: margin ±{delta}", fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.9 / (0.42 * len(s) + 1.3)),
              ncol=2)
    ax.set_title(f"{label}: the same runs compared at equal training step and at matched KL\n"
                 f"(90% hierarchical bootstrap intervals, 3 seeds per arm)", fontsize=10, loc="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"forest_{primary}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def step_panels(curves, comparison, primary, delta, out_dir, label):
    """One column per arm of one comparison. Top: KL difference against step. Bottom: diversity difference."""
    import matplotlib.pyplot as plt

    c = curves[curves["comparison"] == comparison]
    arms = list(dict.fromkeys(c["arm"]))
    fig, axes = plt.subplots(2, len(arms), figsize=(3.2 * len(arms), 5.6), sharex=True, sharey="row", squeeze=False)
    for col, arm in enumerate(arms):
        for row, (quantity, ylabel) in enumerate((("kl", "KL difference (nats)"),
                                                  (primary, f"{primary} difference"))):
            ax, g = axes[row, col], c[(c["arm"] == arm) & (c["quantity"] == quantity)]
            ax.fill_between(g["step"], g["diff_lo"], g["diff_hi"], color=BLUE, alpha=0.18, lw=0)
            ax.plot(g["step"], g["diff"], color=BLUE, lw=2, marker="o", ms=3.5)
            ax.axhline(0, color=MUTED, lw=0.8)
            if row == 1:
                for sign in (-1, 1):
                    ax.axhline(sign * delta, color=MUTED, lw=0.8, ls="--")
                ax.set_xlabel("Training step", fontsize=9)
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            style_axes(ax)
        axes[0, col].set_title(f"{arm} minus {g['reference'].iloc[0]}", fontsize=10)
    fig.suptitle(f"{label}, {comparison}: arm minus reference at each checkpoint step "
                 f"(band: 90% pointwise interval; dashed: ±delta)", fontsize=9.5, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"steps_{comparison}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def report(summary, settings, label):
    primary = settings["primary_metric"]
    lines = [f"# Equal-step against matched-KL comparison ({label})", "",
             f"Primary metric {primary}; delta = {settings['delta']}; interval level {settings['interval_level']}; "
             f"{settings['bootstrap']['n_resamples']} hierarchical bootstrap resamples (seed "
             f"{settings['bootstrap']['seed']}, one shared prompt draw per resample). Equal-step verdicts are "
             "exploratory: they show what a step-matched study would conclude. The primary test is the matched-KL one.",
             ""]

    def table(df, cols):
        out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in df.iterrows():
            out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return out

    def fmt(df, digits):
        df = df.copy()
        df["equal step"] = [f"{d:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"
                            for d, lo, hi in zip(df["D_step"], df["lo"], df["hi"])]
        df["matched KL"] = [f"{d:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]" if pd.notna(d) else ""
                            for d, lo, hi in zip(df["D_kl"], df["lo_kl"], df["hi_kl"])]
        return df

    for stat, title in (("final", "at the final checkpoint"), ("mean_over_steps", "mean over the checkpoint steps")):
        p = fmt(summary[(summary["quantity"] == primary) & (summary["stat"] == stat)], 4)
        lines += [f"## {primary}: equal step ({title}) and matched KL", ""]
        lines += table(p, ["comparison", "arm", "reference", "equal step", "verdict_step", "matched KL", "verdict_kl"])
        lines.append("")
    for quantity, digits in (("kl", 2), ("win_rate", 3)):
        p = fmt(summary[(summary["quantity"] == quantity) & (summary["stat"] == "final")], digits)
        lines += [f"## {quantity}: arm minus reference at the final checkpoint", ""]
        lines += table(p, ["comparison", "arm", "reference", "equal step"])
        lines.append("")
    p = fmt(summary[summary["quantity"].isin([m for m in METRICS if m != primary]) & (summary["stat"] == "final")], 4)
    lines += ["## Other diversity metrics (exploratory): final checkpoint and matched KL", ""]
    lines += table(p, ["comparison", "arm", "quantity", "equal step", "matched KL"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--reference-eval-dir", required=True)
    parser.add_argument("--analysis-config", default="configs/analysis.yaml")
    parser.add_argument("--comparisons", default=DEFAULT_COMPARISONS, help="comparisons file (default: semester)")
    parser.add_argument("--label", default="Qwen2.5-0.5B-Instruct", help="model name for titles")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; analysis outputs are write-once")
    settings = yaml.safe_load(Path(args.analysis_config).read_text())
    comparison_list = read_comparisons(args.comparisons)
    import matplotlib
    matplotlib.use("Agg")

    columns = ["kl", "win_rate"] + METRICS
    comparisons = add_step_axis(load_comparisons(args.runs_dir, args.reference_eval_dir, settings["delta"],
                                                 columns=columns, comparisons=comparison_list))
    summary, curves = run_analysis(comparisons, settings)

    out.mkdir(parents=True)
    (out / "figures").mkdir()
    summary.to_csv(out / "summary.csv", index=False)
    curves.to_csv(out / "step_curves.csv", index=False)
    forest(summary, settings["primary_metric"], settings["delta"], out / "figures", args.label)
    for name in dict.fromkeys(curves["comparison"]):
        step_panels(curves, name, settings["primary_metric"], settings["delta"], out / "figures", args.label)
    (out / "inputs.txt").write_text(f"runs_dir: {args.runs_dir}\nreference_eval_dir: {args.reference_eval_dir}\n"
                                    f"analysis_config: {args.analysis_config}\ncomparisons: {args.comparisons}\n"
                                    + "".join(f"{n}: {a} (reference {r}; matched-KL D from {e})\n"
                                              for n, a, r, e in comparison_list))
    text = report(summary, settings, args.label)
    atomic_write_text(out / "report.md", text)
    print(text)


if __name__ == "__main__":
    main()
