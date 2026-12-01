"""OLMo-2-1B-SFT A/A noise check for the equivalence margin delta (paper scope; same method as the 1.5B check,
analysis/2026-11-11_paper_q1.5b_delta/aa_check.py).

Uses only step 0 and the 3 full fine-tuning runs; it loads no LoRA run. Each A/A split compares one full fine-tuning
seed (as the "arm") with the other two (as the reference), so the true D is 0. Same compare() as the main test:
cosine distance on the KL axis, 50 grid points, 90% interval, 10,000 resamples, seed 0.
One grid only: the full shared reach of the three seeds. Full fine-tuning has the lowest final KL of the pilot arms
(about 4.05 to 4.37, against 8.2 for r=64 and 14.3 for r=4), so it also sets the pilot's shared KL range.
Then the power of the equivalence test, P(H0 supported | true D = 0) = 2 * Phi(delta / SE - 1.645) - 1, on a delta grid.

Run from the repo root (needs NumPy, pandas, PyYAML), after fetching the inputs into backups/gaivi/runs/:
    python analysis/2026-11-30_paper_o1bsft_delta/aa_check.py
Outputs next to this script: aa_check.csv, power.csv, report.md.
"""

import math
from pathlib import Path

import pandas as pd

import loradiv.analysis.matched_kl as mk

OUT = Path(__file__).resolve().parent
RUNS = Path("backups/gaivi/runs")
REF = RUNS / "o1bsft_ref_0f3782" / "eval" / "step_0"
FULL = ["o1bsft_full_b0.1_s0_9a60ea", "o1bsft_full_b0.1_s1_b5cc9c", "o1bsft_full_b0.1_s2_9ce8b6"]
DELTAS = [0.010, 0.0125, 0.0143, 0.015, 0.0175, 0.020, 0.025]   # 0.0143: D8 minimum (90%); 0.020: 20% of the drop
SES = [0.002, 0.003, 0.004, 0.005, 0.006, 0.0087]                # 0.0087: D8 arm-difference SE (per-seed prompts)


def power(delta, se):
    """P(the 90% interval lies inside [-delta, +delta] | true D = 0), normal approximation."""
    z = delta / se - 1.645
    return 0.0 if z <= 0 else math.erf(z / math.sqrt(2))   # 2 * Phi(z) - 1


def main():
    for f in ("aa_check.csv", "power.csv", "report.md"):
        if (OUT / f).exists():
            raise SystemExit(f"{OUT / f} exists; analysis outputs are write-once")
    ref = pd.read_parquet(REF / "metrics_per_prompt.parquet").set_index("prompt_id").sort_index()
    runs = [mk.load_run(RUNS / r, ref) for r in FULL]
    rows = []
    for i in range(3):
        arm, rest = [runs[i]], [runs[j] for j in range(3) if j != i]
        for scheme in ("shared", "per_seed"):
            s, _ = mk.compare(arm, rest, "kl", "cosine_distance_v1", 50, 10000, 0, 0.90, scheme)
            rows.append({"arm_seed": i, "prompt_resampling": scheme, **s})
    aa = pd.DataFrame(rows)
    aa.to_csv(OUT / "aa_check.csv", index=False)

    pw = pd.DataFrame([{"delta": d, **{f"SE {se}": round(power(d, se), 2) for se in SES}} for d in DELTAS])
    pw.to_csv(OUT / "power.csv", index=False)

    cols = ["arm_seed", "prompt_resampling", "D", "se", "lo", "hi", "grid_max", "dropped_grid_fraction"]
    lines = ["# OLMo-2-1B-SFT A/A noise check for delta", "",
             "Full fine-tuning seed i (arm) against the other two seeds (reference); true D = 0. "
             "Cosine distance, KL axis, full shared reach, 50 grid points, 90% interval, 10,000 resamples.", "",
             aa[cols].round(4).to_markdown(index=False), "",
             "## Power: P(H0 supported | true D = 0)", "", pw.to_markdown(index=False), ""]
    (OUT / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
