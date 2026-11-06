"""Presentation figures from the committed matched-KL analysis outputs (no run data needed).

Command line (needs pandas and matplotlib):
    python -m loradiv.analysis.presentation_figures --out analysis/<date>_presentation_figures

Figures, each saved as PDF and PNG:
  1. equivalence_summary: D and its 90% bootstrap interval for every primary comparison (cosine distance,
     KL axis), against the equivalence margin +/- delta. Main sweep, A2 and A1.
  2. diversity_vs_kl_by_rank: cosine distance against KL, one panel per LoRA rank against full fine-tuning
     (beta 0.1). Thin lines: seeds; thick line: seed mean at each checkpoint.
  3. diversity_vs_kl_by_beta: cosine distance against KL for full fine-tuning at beta 0.05, 0.1 and 0.5
     (seed means), on a symmetric-log KL axis so the short beta 0.5 curve is visible.
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

METRIC = "cosine_distance_v1"
MAIN = "analysis/2026-11-03_matched_kl"

# (group title, analysis folder, [(arm, row label)]), top to bottom.
ROWS = [
    ("Main sweep, beta 0.1 (reference: full fine-tuning)", MAIN,
     [("r1", "LoRA r=1"), ("r4", "LoRA r=4"), ("r16", "LoRA r=16"), ("r64", "LoRA r=64")]),
    ("A2 placement, r=16, beta 0.1 (reference: full fine-tuning)", "analysis/2026-11-05_a2",
     [("r16attn", "attention only"), ("r16mlp", "MLP only")]),
    ("A1, beta 0.05 (reference: full fine-tuning at beta 0.05)", "analysis/2026-11-05_a1_b0.05",
     [("r4_b0.05", "LoRA r=4"), ("r64_b0.05", "LoRA r=64")]),
    ("A1, beta 0.5 (reference: full fine-tuning at beta 0.5)", "analysis/2026-11-05_a1_b0.5",
     [("r4_b0.5", "LoRA r=4"), ("r64_b0.5", "LoRA r=64")]),
    ("A1, beta frontier (reference: full fine-tuning at beta 0.1)", "analysis/2026-11-05_a1_frontier",
     [("full_b0.05", "full, beta 0.05"), ("full_b0.5", "full, beta 0.5")]),
]

# Validated with the dataviz palette validator, light mode, all pairs: blue/orange/aqua all pass
# (worst CVD Delta E 9.2, normal vision 24.0). Aqua is below 3:1 contrast, so its lines carry direct labels.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, BAND = "#0b0b0b", "#52514e", "#e4e3df"


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.grid(color=BAND, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")


def equivalence_summary(out, delta):
    """Figure 1: one row per comparison, point = D, bar = 90% interval, gray band = +/- delta."""
    import matplotlib.pyplot as plt

    rows = []
    for title, folder, arms in ROWS:
        s = pd.read_csv(Path(folder) / "summary.csv")
        s = s[(s["axis"] == "kl") & (s["metric"] == METRIC)].set_index("arm")
        rows.append(("title", title, None))
        rows += [("row", label, s.loc[arm]) for arm, label in arms]

    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(rows) + 1.0))
    ax.axvspan(-delta, delta, color=BAND, lw=0, zorder=0)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    for sign in (-1, 1):
        ax.axvline(sign * delta, color=MUTED, lw=0.8, ls="--", zorder=1)
    labels = []
    for i, (kind, text, r) in enumerate(rows):
        y = -i
        if kind == "title":
            labels.append((y, text, True))
            continue
        labels.append((y, text, False))
        ax.plot([r["lo"], r["hi"]], [y, y], color=BLUE, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(r["D"], y, "o", color=BLUE, ms=6, mec="white", mew=1.2, zorder=3)
        ax.text(0.031, y, f"KL 0 to {r['grid_max']:.2g}", va="center", fontsize=8, color=MUTED)
    ax.set_yticks([y for y, _, _ in labels])
    ax.set_yticklabels([t for _, t, _ in labels])
    for tick, (_, _, is_title) in zip(ax.get_yticklabels(), labels):
        tick.set_fontweight("bold" if is_title else "normal")
        tick.set_fontsize(8.5 if is_title else 9)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.03, 0.03)
    ax.set_ylim(-len(rows) - 0.1, 0.6)
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("D: diversity difference at matched KL (cosine distance; arm minus reference)", fontsize=9)
    ax.text(0, -len(rows) + 0.3, f"margin ±{delta}", ha="center", va="center", fontsize=8, color=INK,
            bbox=dict(fc=BAND, ec="none", pad=1.5), zorder=4)
    ax.set_xticks([-0.03, -delta, 0, delta, 0.03])
    ax.set_title("Every interval lies inside the equivalence margin: H0 supported\n"
                 "(cosine distance; 90% hierarchical bootstrap intervals; 3 seeds per arm)", fontsize=10, loc="left")
    fig.tight_layout()
    save(fig, out, "equivalence_summary")
    plt.close(fig)


def seed_mean(curves):
    """Mean KL and metric over seeds at each checkpoint step."""
    return curves.groupby("step")[["kl", METRIC]].mean().reset_index()


def diversity_vs_kl_by_rank(out):
    """Figure 2: one panel per LoRA rank against full fine-tuning at beta 0.1."""
    import matplotlib.pyplot as plt

    c = pd.read_csv(Path(MAIN) / "run_curves.csv")
    ranks = ["r1", "r4", "r16", "r64"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharex=True, sharey=True)
    for ax, arm in zip(axes, ranks):
        for name, color, marker, label in (("full", ORANGE, "s", "full fine-tuning"),
                                           (arm, BLUE, "o", f"LoRA r={arm[1:]}")):
            g = c[c["arm"] == name]
            for _, run in g.groupby("run_id"):
                ax.plot(run["kl"], run[METRIC], color=color, lw=0.8, alpha=0.35)
            m = seed_mean(g)
            ax.plot(m["kl"], m[METRIC], color=color, lw=2, marker=marker, ms=4.5, mec="white", mew=0.8,
                    label=label)
        ax.set_title(f"LoRA r={arm[1:]} against full fine-tuning", fontsize=10)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        ax.set_xlabel("KL from the reference (nats)", fontsize=9)
        style_axes(ax)
    axes[0].set_ylabel("Diversity (mean pairwise cosine distance)", fontsize=9)
    fig.suptitle("Diversity against KL: each LoRA rank stays within 0.015 of full fine-tuning at matched KL "
                 "(beta 0.1; thin lines: seeds, thick: seed mean)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "diversity_vs_kl_by_rank")
    plt.close(fig)


def diversity_vs_kl_by_beta(out):
    """Figure 3: full fine-tuning at three betas, seed means, symmetric-log KL axis, direct labels."""
    import matplotlib.pyplot as plt

    c = pd.read_csv(Path("analysis/2026-11-05_a1_frontier") / "run_curves.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    for arm, color, marker, label in (("full_b0.5", AQUA, "^", "beta 0.5"), ("full_b0.1", ORANGE, "s", "beta 0.1"),
                                      ("full_b0.05", BLUE, "o", "beta 0.05")):
        m = seed_mean(c[c["arm"] == arm])
        ax.plot(m["kl"], m[METRIC], color=color, lw=2, marker=marker, ms=5, mec="white", mew=0.8, label=label)
        end = m.iloc[-1]
        ax.annotate(label, (end["kl"], end[METRIC]), xytext=(6, -2), textcoords="offset points", fontsize=9,
                    color=INK, va="center")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlim(0, 80)
    ax.set_xlabel("KL from the reference (nats; symmetric log scale, linear below 0.1)", fontsize=9)
    ax.set_ylabel("Diversity (mean pairwise cosine distance)", fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    style_axes(ax)
    ax.set_title("Full fine-tuning at three values of beta: nearly the same diversity-KL curve, traveled to "
                 "different KL\n(seed means over 3 seeds; step 0 at KL 0)", fontsize=10, loc="left")
    fig.tight_layout()
    save(fig, out, "diversity_vs_kl_by_beta")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--analysis-config", default="configs/analysis.yaml")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; analysis outputs are write-once")
    import matplotlib
    matplotlib.use("Agg")
    delta = yaml.safe_load(Path(args.analysis_config).read_text())["delta"]
    out.mkdir(parents=True)
    equivalence_summary(out, delta)
    diversity_vs_kl_by_rank(out)
    diversity_vs_kl_by_beta(out)
    print(f"wrote {sorted(p.name for p in out.iterdir())}")


if __name__ == "__main__":
    main()
