"""Margin sensitivity of the matched-KL equivalence verdicts (exploratory; the pre-registered delta is unchanged).

Command line (needs pandas, PyYAML and matplotlib):
    python -m loradiv.analysis.margin_sensitivity --out analysis/<date>_margin_sensitivity
    python -m loradiv.analysis.margin_sensitivity --comparisons configs/paper/q1.5b_comparisons.txt \
        --analysis-config configs/paper/q1.5b_analysis.yaml --label Qwen2.5-1.5B-Instruct \
        --out analysis/<date>_paper_q1.5b_margin_sensitivity

Why: delta is 20% of the diversity that full fine-tuning DPO removes (D38, P12). A reader may prefer a stricter
margin. This script reads the committed matched-KL intervals (no new bootstrap) and reports, per comparison:
  - min_margin: the smallest margin m for which the 90% interval lies inside [-m, +m], that is max(|lo|, |hi|),
    in metric units and as a share of the drop;
  - the verdict at margins of 5%, 10%, 15%, 20% and 25% of the drop, and at the pre-registered delta.
The drop is the step-0 value minus the full fine-tuning seed mean at the final checkpoint, read from the
run_curves.csv of the "main" comparison (primary metric). Tests: tests/test_margin_sensitivity.py.

Outputs in --out: margin_sensitivity.csv, report.md, inputs.txt, figures/min_margin.pdf and .png.
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from loradiv.analysis.length_confound import DEFAULT_COMPARISONS, read_comparisons
from loradiv.analysis.matched_kl import verdict
from loradiv.utils import atomic_write_text

SHARES = [0.05, 0.10, 0.15, 0.20, 0.25]


def full_ft_drop(run_curves, metric, reference="full"):
    """Step-0 value minus the reference arm's seed mean at its last checkpoint step."""
    g = run_curves[run_curves["arm"] == reference]
    step0 = g[g["step"] == 0][metric].mean()
    final = g[g["step"] == g["step"].max()][metric].mean()
    return float(step0 - final)


def min_margin(lo, hi):
    """Smallest m with [lo, hi] inside [-m, +m]."""
    return max(abs(lo), abs(hi))


def sensitivity(comparisons, metric, drop, delta):
    """One row per comparison arm: D, interval, min_margin, and the verdict at each margin."""
    rows = []
    for name, _, reference, folder in comparisons:
        s = pd.read_csv(Path(folder) / "summary.csv")
        s = s[(s["axis"] == "kl") & (s["metric"] == metric)]
        for _, r in s.iterrows():
            m = min_margin(r["lo"], r["hi"])
            row = {"comparison": name, "arm": r["arm"], "reference": reference, "D": r["D"], "lo": r["lo"],
                   "hi": r["hi"], "min_margin": m, "min_margin_share": m / drop,
                   "verdict_delta": verdict(r["lo"], r["hi"], delta)}
            for share in SHARES:
                row[f"verdict_{round(100 * share)}pct"] = verdict(r["lo"], r["hi"], share * drop)
            rows.append(row)
    return pd.DataFrame(rows)


def short(v):
    return {"H0 supported (equivalent)": "equivalent", "H1 (meaningful difference)": "different"}.get(v, v)


def report(table, metric, drop, delta, label):
    pct = [f"{round(100 * s)}%" for s in SHARES]
    lines = [f"# Margin sensitivity of the matched-KL verdicts ({label})", "",
             f"Metric {metric}, KL axis, 90% intervals from the committed matched-KL analyses (no new bootstrap). "
             f"Full fine-tuning drop = {drop:.4f}; pre-registered delta = {delta} ({100 * delta / drop:.1f}% of the "
             "drop). min_margin is the smallest margin at which the interval lies inside [-m, +m]. Only the "
             "pre-registered delta gives the primary verdict; the other columns are a sensitivity analysis.", "",
             "| comparison | arm | reference | D [90% interval] | min margin | min margin, % of drop | "
             + " | ".join(f"{p} ({s * drop:.4f})" for p, s in zip(pct, SHARES)) + f" | delta {delta} |",
             "|" + "---|" * (7 + len(SHARES))]
    for _, r in table.iterrows():
        lines.append(f"| {r['comparison']} | {r['arm']} | {r['reference']} | {r['D']:+.4f} [{r['lo']:+.4f}, "
                     f"{r['hi']:+.4f}] | {r['min_margin']:.4f} | {100 * r['min_margin_share']:.1f}% | "
                     + " | ".join(short(r[f"verdict_{round(100 * s)}pct"]) for s in SHARES)
                     + f" | {short(r['verdict_delta'])} |")
    lines += ["", "Number of comparisons that stay equivalent at each margin:", ""]
    for p, s in zip(pct, SHARES):
        n = (table[f"verdict_{round(100 * s)}pct"] == "H0 supported (equivalent)").sum()
        lines.append(f"- {p} of the drop ({s * drop:.4f}): {n} of {len(table)}")
    return "\n".join(lines) + "\n"


# Validated pair from presentation_figures.py; marker shape repeats the identity.
BLUE, INK, MUTED, BAND = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df"


def figure(table, drop, delta, out_dir, label):
    """Smallest equivalence margin per comparison, as a share of the drop, with the tested margins marked."""
    import matplotlib.pyplot as plt

    t = table.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(t) + 1.4))
    for share in SHARES:
        ax.axvline(100 * share, color=MUTED, lw=0.8, ls=":" if abs(share - 0.20) > 1e-9 else "--")
    ax.axvline(100 * delta / drop, color=INK, lw=1.2)
    ax.plot(100 * t["min_margin_share"], -t.index, "o", color=BLUE, ms=6, mec="white", mew=1)
    ax.set_yticks(-t.index)
    ax.set_yticklabels([f"{c}: {a} vs {r}" for c, a, r in zip(t["comparison"], t["arm"], t["reference"])], fontsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.grid(axis="x", color=BAND, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(30, 100 * t["min_margin_share"].max() + 2))
    ax.set_xlabel("Smallest margin at which the comparison is equivalent (% of the full fine-tuning drop)", fontsize=9)
    ax.set_title(f"{label}: a comparison stays equivalent at every margin to the right of its dot\n"
                 f"(solid line: pre-registered delta {delta}; dashed: 20%; dotted: 5%, 10%, 15%, 25%)", fontsize=10, loc="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"min_margin.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analysis-config", default="configs/analysis.yaml")
    parser.add_argument("--comparisons", default=DEFAULT_COMPARISONS, help="comparisons file (default: semester)")
    parser.add_argument("--label", default="Qwen2.5-0.5B-Instruct", help="model name for titles")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; analysis outputs are write-once")
    settings = yaml.safe_load(Path(args.analysis_config).read_text())
    metric, delta = settings["primary_metric"], settings["delta"]
    comparisons = read_comparisons(args.comparisons)
    main_folder = next(folder for name, _, _, folder in comparisons if name == "main")
    drop = full_ft_drop(pd.read_csv(Path(main_folder) / "run_curves.csv"), metric, settings["reference_arm"])
    table = sensitivity(comparisons, metric, drop, delta)
    import matplotlib
    matplotlib.use("Agg")

    out.mkdir(parents=True)
    (out / "figures").mkdir()
    table.to_csv(out / "margin_sensitivity.csv", index=False)
    figure(table, drop, delta, out / "figures", args.label)
    (out / "inputs.txt").write_text(f"analysis_config: {args.analysis_config}\ncomparisons: {args.comparisons}\n"
                                    f"drop from: {main_folder}/run_curves.csv\n"
                                    + "".join(f"{n}: {folder}\n" for n, _, _, folder in comparisons))
    text = report(table, metric, drop, delta, args.label)
    atomic_write_text(out / "report.md", text)
    print(text)


if __name__ == "__main__":
    main()
