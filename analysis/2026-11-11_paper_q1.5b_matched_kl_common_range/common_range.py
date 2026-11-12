"""1.5B matched-KL D for every LoRA arm on one common KL range (exploratory; docs/decisions_paper.md P13).

The primary test (analysis/2026-11-11_paper_q1.5b_matched_kl/) averages each arm's gap over its own shared range with
full fine-tuning, from [0, 7.57] for r=64 to [0, 17.0] for r=1. A trend in D across ranks can then come from the range,
not the rank. Here every arm uses the same grid, [step 0, 7.5666] (the smallest reach, r=64), and also two sub-ranges.
Same compare() and settings as the primary test (configs/paper/q1.5b_analysis.yaml). Not a verdict: exploratory only.

Run from the repo root with the repo on PYTHONPATH:
    PYTHONPATH=. python analysis/2026-11-11_paper_q1.5b_matched_kl_common_range/common_range.py
Outputs next to this script: common_range.csv, report.md.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import loradiv.analysis.matched_kl as mk

OUT = Path(__file__).resolve().parent
RUNS = "backups/gaivi/runs"
ARMS = "configs/paper/q1.5b_main_arms.txt"
REF = "backups/gaivi/runs/q1.5b_ref_52b8a2/eval/step_0"
SETTINGS = yaml.safe_load(Path("configs/paper/q1.5b_analysis.yaml").read_text())
RANGES = [(0.0, 7.5666), (0.0, 3.0), (3.0, 7.5666)]   # KL in nats; 7.5666 = smallest arm reach (r=64)


def main():
    by_arm, _ = mk.load_all(RUNS, ARMS, REF, SETTINGS["delta"])
    original = mk.shared_grid
    rows = []
    for lo_kl, hi_kl in RANGES:
        mk.shared_grid = lambda runs, axis, n, a=lo_kl, b=hi_kl: np.linspace(max(a, runs[0][axis][0].mean()), b, n)
        for arm in ["r1", "r4", "r16", "r64"]:
            s, _ = mk.compare(by_arm[arm], by_arm["full"], "kl", "cosine_distance_v1", SETTINGS["grid_points"],
                              SETTINGS["bootstrap"]["n_resamples"], SETTINGS["bootstrap"]["seed"],
                              SETTINGS["interval_level"], SETTINGS["prompt_resampling"])
            rows.append({"kl_range": f"[{lo_kl:g}, {hi_kl:g}]", "arm": arm, **s})
    mk.shared_grid = original
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "common_range.csv", index=False)
    cols = ["kl_range", "arm", "D", "se", "lo", "hi", "dropped_grid_fraction"]
    text = ("# 1.5B matched-KL D on common KL ranges (exploratory)\n\n"
            "Cosine distance, LoRA arm minus full fine-tuning, 90% hierarchical bootstrap interval, shared prompt draws.\n\n"
            + df[cols].round(4).to_markdown(index=False) + "\n")
    (OUT / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
