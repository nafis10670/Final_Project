"""1.5B A/A noise check for the equivalence margin delta (paper scope; semester method of docs/delta_report.md, Section 6).

Uses only step 0 and the 3 full fine-tuning runs; it loads no LoRA run. Each A/A split compares one full fine-tuning
seed (as the "arm") with the other two (as the reference), so the true D is 0. Same compare() as the main test:
cosine distance on the KL axis, 50 grid points, 90% interval, 10,000 resamples, seed 0. Two grids: the full shared
reach of the three seeds, and [step 0, 7.616], the shared KL range of the pilot (set by r=64, pilot report 595468).
Then the power of the equivalence test, P(H0 supported | true D = 0) = 2 * Phi(delta / SE - 1.645) - 1, on a delta grid.

Run from the repo root (needs NumPy, pandas, PyYAML), after fetching the inputs into backups/gaivi/runs/:
    python analysis/2026-11-11_paper_q1.5b_delta/aa_check.py
Outputs next to this script: aa_check.csv, power.csv, report.md.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd

import loradiv.analysis.matched_kl as mk

OUT = Path(__file__).resolve().parent
RUNS = Path("backups/gaivi/runs")
REF = RUNS / "q1.5b_ref_52b8a2" / "eval" / "step_0"
FULL = ["q1.5b_full_b0.1_s0_d6d4fb", "q1.5b_full_b0.1_s1_1b9d7e", "q1.5b_full_b0.1_s2_61676e"]
PILOT_SHARED_REACH = 7.616
DELTAS = [0.0075, 0.010, 0.0125, 0.015, 0.0167, 0.020, 0.025]
SES = [0.002, 0.003, 0.004, 0.005, 0.006, 0.0074]


def power(delta, se):
    """P(the 90% interval lies inside [-delta, +delta] | true D = 0), normal approximation."""
    z = delta / se - 1.645
    return 0.0 if z <= 0 else math.erf(z / math.sqrt(2))   # 2 * Phi(z) - 1


def main():
    ref = pd.read_parquet(REF / "metrics_per_prompt.parquet").set_index("prompt_id").sort_index()
    runs = [mk.load_run(RUNS / r, ref) for r in FULL]
    full_grid = mk.shared_grid
    rows = []
    for grid_name, cap in [("full reach", None), ("[0, 7.616]", PILOT_SHARED_REACH)]:
        if cap is not None:   # same grid rule, with the top end capped at the pilot's shared reach
            mk.shared_grid = lambda rs, axis, n, cap=cap: np.linspace(rs[0][axis][0].mean(),
                                                                      min(cap, min(r[axis].mean(axis=1).max() for r in rs)), n)
        else:
            mk.shared_grid = full_grid
        for i in range(3):
            arm, rest = [runs[i]], [runs[j] for j in range(3) if j != i]
            for scheme in ("shared", "per_seed"):
                s, _ = mk.compare(arm, rest, "kl", "cosine_distance_v1", 50, 10000, 0, 0.90, scheme)
                rows.append({"grid": grid_name, "arm_seed": i, "prompt_resampling": scheme, **s})
    mk.shared_grid = full_grid
    aa = pd.DataFrame(rows)
    aa.to_csv(OUT / "aa_check.csv", index=False)

    pw = pd.DataFrame([{"delta": d, **{f"SE {se}": round(power(d, se), 2) for se in SES}} for d in DELTAS])
    pw.to_csv(OUT / "power.csv", index=False)

    cols = ["grid", "arm_seed", "prompt_resampling", "D", "se", "lo", "hi", "grid_max", "dropped_grid_fraction"]
    lines = ["# 1.5B A/A noise check for delta", "",
             "Full fine-tuning seed i (arm) against the other two seeds (reference); true D = 0. "
             "Cosine distance, KL axis, 90% interval, 10,000 resamples.", "",
             aa[cols].round(4).to_markdown(index=False), "",
             "## Power: P(H0 supported | true D = 0)", "", pw.to_markdown(index=False), ""]
    (OUT / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
