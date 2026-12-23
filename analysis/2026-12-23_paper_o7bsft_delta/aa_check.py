"""OLMo-2-7B-SFT A/A noise check for the equivalence margin delta (paper scope; same method as OLMo-2-1B-SFT,
analysis/2026-11-30_paper_o1bsft_delta/aa_check.py).

Uses only step 0 and the 3 full fine-tuning runs; it loads no LoRA run. Each A/A split compares one full fine-tuning
seed (as the "arm") with the other two (as the reference), so the true D is 0. Same compare() as the main test: the
primary metric chosen by D8 on the KL axis, the 9 standard checkpoints (P65, P74), 50 grid points, 90% interval,
10,000 resamples, seed 0, over the full shared reach of the three seeds.
Then the power of the equivalence test, P(H0 supported | true D = 0) = 2 * Phi(delta / SE - 1.645) - 1, at the D38
candidate delta (20% of the full fine-tuning drop) and around it.

Run from the repo root (needs NumPy, pandas, PyYAML), after select_metric has written its report:
    PYTHONPATH=. python analysis/2026-12-23_paper_o7bsft_delta/aa_check.py
Outputs next to this script: aa_check.csv, power.csv, report.md.
"""

import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

import loradiv.analysis.matched_kl as mk

OUT = Path(__file__).resolve().parent
RUNS = Path("backups/gaivi/runs")
REF = RUNS / "o7bsft_ref_9d815a" / "eval" / "step_0"
FULL = ["o7bsft_full_b0.1_s0_b85f26", "o7bsft_full_b0.1_s1_b5ae4c", "o7bsft_full_b0.1_s2_87c916"]
SELECT = Path("analysis/2026-12-23_paper_o7bsft_select_metric/report.json")   # D8 result
SES = [0.002, 0.003, 0.004, 0.005, 0.006]


def power(delta, se):
    """P(the 90% interval lies inside [-delta, +delta] | true D = 0), normal approximation."""
    z = delta / se - 1.645
    return 0.0 if z <= 0 else math.erf(z / math.sqrt(2))   # 2 * Phi(z) - 1


def split(args):
    """One A/A split: full fine-tuning seed i against the other two seeds."""
    i, runs, metric = args
    arm, rest = [runs[i]], [runs[j] for j in range(3) if j != i]
    s, _ = mk.compare(arm, rest, "kl", metric, 50, 10000, 0, 0.90, "shared")
    return {"arm_seed": i, **s}


def main():
    for f in ("aa_check.csv", "power.csv", "report.md"):
        if (OUT / f).exists():
            raise SystemExit(f"{OUT / f} exists; analysis outputs are write-once")
    chosen = json.loads(SELECT.read_text())
    metric = chosen["primary_metric"]
    drop = chosen["metrics"][metric]["mean_drop"]
    ref = pd.read_parquet(REF / "metrics_per_prompt.parquet").set_index("prompt_id").sort_index()
    runs = [mk.load_run(RUNS / r, ref) for r in FULL]
    with ProcessPoolExecutor(3) as pool:   # the 3 splits are independent; each keeps its own fixed seed
        rows = list(pool.map(split, [(i, runs, metric) for i in range(3)]))
    aa = pd.DataFrame(rows)
    aa.to_csv(OUT / "aa_check.csv", index=False)

    pw = pd.DataFrame([{"delta": round(share * drop, 4), "share of drop": share,
                        **{f"SE {se}": round(power(share * drop, se), 2) for se in SES}} for share in (0.15, 0.20, 0.25)])
    pw.to_csv(OUT / "power.csv", index=False)

    cols = ["arm_seed", "D", "se", "lo", "hi", "grid_max", "dropped_grid_fraction"]
    lines = ["# OLMo-2-7B-SFT A/A noise check for delta", "",
             f"Full fine-tuning seed i (arm) against the other two seeds (reference); true D = 0. {metric}, KL axis, "
             f"steps {runs[0]['steps']}, 50 grid points, 90% interval, 10,000 resamples, shared prompt draws.", "",
             aa[cols].round(4).to_markdown(index=False), "",
             f"D38 candidate: 20% of the full fine-tuning drop ({drop:.4f}) = {0.2 * drop:.4f}.", "",
             "## Power: P(H0 supported | true D = 0)", "", pw.to_markdown(index=False), ""]
    (OUT / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
