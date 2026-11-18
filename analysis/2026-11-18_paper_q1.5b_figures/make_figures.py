"""1.5B summary figures (paper scope; docs/decisions_paper.md P25). Same three figures as the semester
`loradiv.analysis.presentation_figures`, with the same styles and colorblind-checked palette, read from the
1.5B matched-KL folders. The semester script is unchanged; this script reuses its helpers.

Run from the repo root with the repo on PYTHONPATH:
    PYTHONPATH=. python analysis/2026-11-18_paper_q1.5b_figures/make_figures.py
Outputs next to this script (PDF and PNG): equivalence_summary, diversity_vs_kl_by_rank, diversity_vs_kl_by_beta.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

import loradiv.analysis.presentation_figures as pf

OUT = Path(__file__).resolve().parent
MAIN = "analysis/2026-11-11_paper_q1.5b_matched_kl"
FRONTIER = "analysis/2026-11-17_paper_q1.5b_a1_frontier"
ROWS = [
    ("Main sweep, beta 0.1 (reference: full fine-tuning)", MAIN,
     [("r1", "LoRA r=1"), ("r4", "LoRA r=4"), ("r16", "LoRA r=16"), ("r64", "LoRA r=64")]),
    ("A2 placement, r=16, beta 0.1 (reference: full fine-tuning)", "analysis/2026-11-14_paper_q1.5b_a2",
     [("r16attn", "attention only"), ("r16mlp", "MLP only")]),
    ("A1, beta 0.05 (reference: full fine-tuning at beta 0.05)", "analysis/2026-11-17_paper_q1.5b_a1_b0.05",
     [("r4_b0.05", "LoRA r=4"), ("r64_b0.05", "LoRA r=64")]),
    ("A1, beta 0.5 (reference: full fine-tuning at beta 0.5)", "analysis/2026-11-17_paper_q1.5b_a1_b0.5",
     [("r4_b0.5", "LoRA r=4"), ("r64_b0.5", "LoRA r=64")]),
    ("A1, beta frontier (reference: full fine-tuning at beta 0.1)", FRONTIER,
     [("full_b0.05", "full, beta 0.05"), ("full_b0.5", "full, beta 0.5")]),
]


def by_rank(delta):
    """Cosine distance against KL, one panel per LoRA rank against full fine-tuning at beta 0.1."""
    c = pd.read_csv(Path(MAIN) / "run_curves.csv")
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharex=True, sharey=True)
    for ax, arm in zip(axes, ["r1", "r4", "r16", "r64"]):
        for name, color, marker, label in (("full", pf.ORANGE, "s", "full fine-tuning"),
                                           (arm, pf.BLUE, "o", f"LoRA r={arm[1:]}")):
            g = c[c["arm"] == name]
            for _, run in g.groupby("run_id"):
                ax.plot(run["kl"], run[pf.METRIC], color=color, lw=0.8, alpha=0.35)
            m = pf.seed_mean(g)
            ax.plot(m["kl"], m[pf.METRIC], color=color, lw=2, marker=marker, ms=4.5, mec="white", mew=0.8,
                    label=label)
        ax.set_title(f"LoRA r={arm[1:]} against full fine-tuning", fontsize=10)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        ax.set_xlabel("KL from the reference (nats)", fontsize=9)
        pf.style_axes(ax)
    axes[0].set_ylabel("Diversity (mean pairwise cosine distance)", fontsize=9)
    fig.suptitle(f"Qwen2.5-1.5B: each LoRA rank stays within {delta} of full fine-tuning at matched KL "
                 "(beta 0.1; thin lines: seeds, thick: seed mean)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    pf.save(fig, OUT, "diversity_vs_kl_by_rank")
    plt.close(fig)


def by_beta():
    """Full fine-tuning at three betas, seed means, symmetric-log KL axis, direct labels."""
    c = pd.read_csv(Path(FRONTIER) / "run_curves.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    for arm, color, marker, label in (("full_b0.5", pf.AQUA, "^", "beta 0.5"), ("full_b0.1", pf.ORANGE, "s", "beta 0.1"),
                                      ("full_b0.05", pf.BLUE, "o", "beta 0.05")):
        m = pf.seed_mean(c[c["arm"] == arm])
        ax.plot(m["kl"], m[pf.METRIC], color=color, lw=2, marker=marker, ms=5, mec="white", mew=0.8, label=label)
        end = m.iloc[-1]
        ax.annotate(label, (end["kl"], end[pf.METRIC]), xytext=(6, -2), textcoords="offset points", fontsize=9,
                    color=pf.INK, va="center")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlim(0, 80)
    ax.set_xlabel("KL from the reference (nats; symmetric log scale, linear below 0.1)", fontsize=9)
    ax.set_ylabel("Diversity (mean pairwise cosine distance)", fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    pf.style_axes(ax)
    ax.set_title("Qwen2.5-1.5B, full fine-tuning at three values of beta (seed means over 3 seeds; step 0 at KL 0)",
                 fontsize=10, loc="left")
    fig.tight_layout()
    pf.save(fig, OUT, "diversity_vs_kl_by_beta")
    plt.close(fig)


def main():
    delta = yaml.safe_load(Path("configs/paper/q1.5b_analysis.yaml").read_text())["delta"]
    pf.ROWS = ROWS          # the equivalence-summary function reads the module's ROWS list
    pf.equivalence_summary(OUT, delta)
    by_rank(delta)
    by_beta()
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
