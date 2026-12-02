"""OLMo-SFT: noise numbers and the D38 margin for cosine_distance_v2 (P36, P45, P53). Step 0 and full fine-tuning only.

Loads no LoRA run. For step 0 and every checkpoint of the 3 full fine-tuning runs: degeneration flags (window 32,
threshold -6) and per-prompt cosine_distance_v2. Prompts kept: at least k = 4 clean samples at every one of these
checkpoints (shared_prompts). Then the D8 noise numbers (select_metric.metric_summary) on step 0 against the final
checkpoint, and delta_v2 = 20% of the mean drop (the D38 rule, as for v1 in P51).

Run from the repo root after fetching the inputs into backups/gaivi/runs/:
    python analysis/2026-12-01_paper_o1bsft_v2_margin/v2_margin.py
Outputs next to this script: per_prompt_v2.parquet, report.json, report.md.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from loradiv.analysis.select_metric import metric_summary
from loradiv.degeneration import MIN_CLEAN, flag_samples, load_eval_dir, per_prompt_v2, shared_prompts

OUT = Path(__file__).resolve().parent
RUNS = Path("backups/gaivi/runs")
REF = "o1bsft_ref_0f3782"
FULL = ["o1bsft_full_b0.1_s0_9a60ea", "o1bsft_full_b0.1_s1_b5cc9c", "o1bsft_full_b0.1_s2_9ce8b6"]


def checkpoint_table(eval_dir, run, step):
    gens, lps, emb = load_eval_dir(eval_dir)
    flags = flag_samples(lps)
    t = per_prompt_v2(flags, emb)
    t["n_empty"] = flags.groupby("prompt_id", sort=True)["n_tokens"].apply(lambda s: int((s <= 1).sum())).to_numpy()
    t["run"], t["step"] = run, step
    return t


def main():
    for f in ("per_prompt_v2.parquet", "report.json", "report.md"):
        if (OUT / f).exists():
            raise SystemExit(f"{OUT / f} exists; analysis outputs are write-once")
    tables = [checkpoint_table(RUNS / REF / "eval" / "step_0", REF, 0)]
    for r in FULL:
        steps = json.loads((RUNS / r / "planned_steps.json").read_text())["save_steps"]
        tables += [checkpoint_table(RUNS / r / "eval" / f"step_{s}", r, s) for s in steps]
    long = pd.concat(tables, ignore_index=True)
    long.to_parquet(OUT / "per_prompt_v2.parquet", index=False)

    keep = shared_prompts(tables, k=MIN_CLEAN)
    final = 626
    step0 = long[long.run == REF].set_index("prompt_id").loc[keep, "cosine_distance_v2"].to_numpy()
    finals = np.stack([long[(long.run == r) & (long.step == final)].set_index("prompt_id")
                       .loc[keep, "cosine_distance_v2"].to_numpy() for r in FULL])
    s = metric_summary(step0, finals, 10000, 0)
    rates = long.groupby(["run", "step"]).apply(
        lambda g: pd.Series({"degenerate_rate": 1 - g.n_clean.sum() / g.n_samples.sum(),
                             "empty_rate": g.n_empty.sum() / g.n_samples.sum()})).reset_index()
    report = {"k": MIN_CLEAN, "n_prompts_kept": len(keep), "n_prompts_total": int(long.prompt_id.nunique()),
              **s, "delta_v2_d38": round(0.2 * s["mean_drop"], 4),
              "rates": rates.round(4).to_dict(orient="records")}
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    lines = ["# cosine_distance_v2 margin (step 0 and full fine-tuning only)", "",
             f"Prompts kept (>= {MIN_CLEAN} clean samples at every checkpoint): {len(keep)} of {report['n_prompts_total']}", "",
             f"Step 0: {s['step0']:.4f}; final by seed: {', '.join(f'{v:.4f}' for v in s['final_by_seed'])}",
             f"Mean drop {s['mean_drop']:.4f} (SE {s['drop_se']:.4f}, score {s['score']:.2f}); seed SD {s['seed_sd']:.4f}; "
             f"arm-difference SE {s['arm_diff_se']:.4f}; min delta (90%) {s['min_delta_90']:.4f}",
             f"**D38 delta_v2 = 20% of the drop = {report['delta_v2_d38']}**", "",
             "## Degenerate and empty rates", "", rates.round(4).to_markdown(index=False), ""]
    (OUT / "report.md").write_text("\n".join(lines))
    print("\n".join(lines[:8]))


if __name__ == "__main__":
    main()
