"""OLMo-SFT matched-KL robustness test on cosine_distance_v2 (docs/decisions_paper.md P36, P45, P53, P55).

Same procedure as loradiv.analysis.matched_kl (compare(): KL axis, grid from step 0 to the shared reach, first
crossing, hierarchical bootstrap with shared prompt draws), with two changes:
  - metric: cosine_distance_v2, the v1 metric over non-degenerate samples (window 32, threshold -6, P53);
  - prompts: only those with >= 4 clean samples at step 0 and at every checkpoint of all 15 runs (P45).
KL stays the estimator over all samples (P36). For comparison, cosine_distance_v1 is rerun on the same prompt
subset, so a change from the primary test can be split into "fewer prompts" and "degenerate samples removed".
Also reports, per arm and step, the degenerate rate and the empty-response rate (n_tokens <= 1).

Run from the repo root after fetching the inputs into backups/gaivi/runs/:
    python analysis/2026-12-01_paper_o1bsft_v2_matched_kl/v2_matched_kl.py
Outputs next to this script: per_prompt_v2.parquet, summary.csv, diff_curves.csv, rates.csv, report.md.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import loradiv.analysis.matched_kl as mk
from loradiv.degeneration import MIN_CLEAN, flag_samples, load_eval_dir, per_prompt_v2, shared_prompts

OUT = Path(__file__).resolve().parent
RUNS = Path("backups/gaivi/runs")
REF = RUNS / "o1bsft_ref_0f3782" / "eval" / "step_0"
ARMS = Path("configs/paper/o1bsft_main_arms.txt")
SETTINGS = yaml.safe_load(Path("configs/paper/o1bsft_analysis.yaml").read_text())


def checkpoint_table(eval_dir):
    """Per prompt: n_samples, n_clean, n_empty, cosine_distance_v2, plus kl and cosine_distance_v1 from the run's metrics."""
    gens, lps, emb = load_eval_dir(eval_dir)
    flags = flag_samples(lps)
    t = per_prompt_v2(flags, emb).set_index("prompt_id")
    t["n_empty"] = flags.groupby("prompt_id")["n_tokens"].apply(lambda s: int((s <= 1).sum()))
    m = pd.read_parquet(eval_dir / "metrics_per_prompt.parquet").set_index("prompt_id")
    return t.join(m[["kl", "cosine_distance_v1"]])


def main():
    for f in ("per_prompt_v2.parquet", "summary.csv", "diff_curves.csv", "rates.csv", "report.md"):
        if (OUT / f).exists():
            raise SystemExit(f"{OUT / f} exists; analysis outputs are write-once")
    delta_v2 = SETTINGS["delta_v2"]
    pairs = mk.read_arms(ARMS)
    for arm, run_id in pairs:   # label check before any evaluation output is read
        mk.check_arm_label(arm, yaml.safe_load((RUNS / run_id / "config.yaml").read_text()), delta_v2)

    step0 = checkpoint_table(REF)
    tables, rows = {}, []
    for arm, run_id in pairs:
        steps = json.loads((RUNS / run_id / "planned_steps.json").read_text())["save_steps"]
        tables[run_id] = [step0] + [checkpoint_table(RUNS / run_id / "eval" / f"step_{s}") for s in steps]
        for s, t in zip([0] + steps, tables[run_id]):
            rows.append({"arm": arm, "run_id": run_id, "step": s,
                         "degenerate_rate": 1 - t.n_clean.sum() / t.n_samples.sum(),
                         "empty_rate": t.n_empty.sum() / t.n_samples.sum(), "n_tokens_note": ""})
    rates = pd.DataFrame(rows).drop(columns="n_tokens_note")
    rates.to_csv(OUT / "rates.csv", index=False)

    every = [t.reset_index() for ts in tables.values() for t in ts]
    keep = shared_prompts(every, k=MIN_CLEAN)
    long = pd.concat([t.reset_index().assign(run_id=r, k=i) for r, ts in tables.items() for i, t in enumerate(ts)])
    long.to_parquet(OUT / "per_prompt_v2.parquet", index=False)

    def run_arrays(run_id):
        ts = [t.loc[keep] for t in tables[run_id]]
        return {c: np.stack([t[c].to_numpy(dtype=float) for t in ts]) for c in ("kl", "cosine_distance_v1", "cosine_distance_v2")}

    by_arm = {}
    for arm, run_id in pairs:
        by_arm.setdefault(arm, []).append(run_arrays(run_id))
    ref_arm = SETTINGS["reference_arm"]
    out, curves = [], []
    for arm in [a for a in by_arm if a != ref_arm]:
        for metric in ("cosine_distance_v2", "cosine_distance_v1"):
            s, c = mk.compare(by_arm[arm], by_arm[ref_arm], "kl", metric, SETTINGS["grid_points"],
                              SETTINGS["bootstrap"]["n_resamples"], SETTINGS["bootstrap"]["seed"],
                              SETTINGS["interval_level"], SETTINGS["prompt_resampling"])
            v = mk.verdict(s["lo"], s["hi"], delta_v2) if metric == "cosine_distance_v2" else "same prompts, for comparison"
            out.append({"arm": arm, **s, "verdict": v})
            curves.append(c.assign(arm=arm, metric=metric))
    summary = pd.DataFrame(out)
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(OUT / "diff_curves.csv", index=False)

    mean_rates = rates.groupby(["arm", "step"])[["degenerate_rate", "empty_rate"]].mean().unstack("arm").round(4)
    cols = ["arm", "metric", "D", "se", "lo", "hi", "grid_max", "n_resamples_partial", "verdict"]
    lines = ["# OLMo-SFT matched-KL robustness test: cosine_distance_v2", "",
             f"delta_v2 = {delta_v2}; interval {SETTINGS['interval_level']}; {SETTINGS['bootstrap']['n_resamples']} resamples, "
             f"prompts drawn {SETTINGS['prompt_resampling']}; prompts kept (>= {MIN_CLEAN} clean everywhere): "
             f"{len(keep)} of {len(step0)}.", "",
             summary[cols].round(4).to_markdown(index=False), "",
             "## Degenerate rate and empty-response rate (mean over seeds)", "", mean_rates.to_markdown(), ""]
    (OUT / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
