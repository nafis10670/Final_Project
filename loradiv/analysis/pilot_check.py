"""Pilot go/no-go report (CLAUDE.md Section 5.6, step 3; D15). Reported to Nafis before the main sweep.

Command line (on a compute node, after the pilot runs are evaluated):
    python -m loradiv.analysis.pilot_check --runs-list configs/semester/pilot_runs.txt \
        --reference-eval-dir <runs_dir>/ref_a4f963/eval/step_0 --out <analysis dir>/<date>_pilot_check

Checks:
  (a) DPO learns. Every run: held-out preference accuracy at the last checkpoint exceeds 0.5 by more than
      2 binomial standard errors (n = the 500 validation pairs). Full fine-tuning runs: win rate against the
      reference at the last checkpoint exceeds 0.5 by more than 2 prompt-bootstrap standard errors.
  (b) Full fine-tuning lowers diversity. For each per-input metric: the mean drop from step 0 to the last
      checkpoint over the full fine-tuning seeds is larger than the seed spread (largest minus smallest
      last-checkpoint value). The mean prompt-bootstrap SE of the last-checkpoint values is reported alongside.
  (c) KL overlap. Each run covers KL from 0 to its largest checkpoint KL; an arm's reach is the smallest
      reach over its seeds; the shared range is [0, smallest arm reach]. Reported as the fraction of each
      arm's reach that is shared. No pass/fail: Nafis judges whether the overlap is enough.

Outputs in --out: curves.csv (one row per run and checkpoint, step 0 included), report.json, report.md.
"""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from loradiv.train import run_dir_for
from loradiv.utils import atomic_write_json, atomic_write_text, load_config, resolve_config

DIVERSITY = ["cosine_distance_v1", "vendi_v1", "ead_v1", "distinct1_v1", "distinct2_v1"]
CURVE_COLUMNS = ["kl", "kl_per_token", "win_rate", "mean_reward", "pass_rate", "mean_n_tokens",
                 "truncation_rate"] + DIVERSITY


# ---------------------------------------------------------------- the three checks

def accuracy_check(accuracy, n):
    """(a) for one run: is the held-out preference accuracy above 0.5 by more than 2 binomial SEs?"""
    se = math.sqrt(accuracy * (1 - accuracy) / n)
    # float() and bool(): values read with pandas are NumPy types, which json cannot write.
    return {"accuracy": float(accuracy), "se": float(se), "pass": bool(accuracy - 2 * se > 0.5)}


def win_rate_check(win_rate, se):
    """(a) for one full fine-tuning run: is the win rate above 0.5 by more than 2 bootstrap SEs?"""
    return {"win_rate": float(win_rate), "se": float(se), "pass": bool(win_rate - 2 * se > 0.5)}


def diversity_drop_check(step0_value, final_values, final_ses):
    """(b) for one metric: is the mean drop from step 0 larger than the spread of the final values over seeds?"""
    drops = [step0_value - v for v in final_values]
    mean_drop = sum(drops) / len(drops)
    spread = max(final_values) - min(final_values)
    return {"step0": float(step0_value), "final_by_seed": [float(v) for v in final_values],
            "mean_drop": float(mean_drop), "seed_spread": float(spread),
            "mean_prompt_bootstrap_se": float(sum(final_ses) / len(final_ses)), "pass": bool(mean_drop > spread)}


def kl_overlap(max_kl_by_run, arm_of_run):
    """(c): each arm's reach (smallest max-KL over its seeds), the shared range, and each arm's shared fraction."""
    reach = {}
    for run, kl in max_kl_by_run.items():
        arm = arm_of_run[run]
        reach[arm] = min(float(kl), reach.get(arm, math.inf))
    shared = min(reach.values())
    return {"arm_reach": reach, "shared_max_kl": shared,
            "shared_fraction": {arm: (shared / r if r > 0 else float("nan")) for arm, r in reach.items()}}


# ---------------------------------------------------------------- reading run outputs

def arm_name(cfg):
    t = cfg["treatment"]
    return "full" if t["type"] == "full" else f"r{t['lora']['r']}"


def checkpoint_row(eval_dir):
    """Means and bootstrap SEs of the curve columns for one evaluated checkpoint, plus the KL bias diagnostic."""
    m = json.loads((Path(eval_dir) / "metrics.json").read_text())
    row = {}
    for c in CURVE_COLUMNS:
        row[c] = m["per_prompt_means"][c]["mean"]
        row[f"{c}_se"] = m["per_prompt_means"][c]["se"]
    row["seq_gap"] = m.get("sampler_recompute_seq_gap")
    return row


def load_run(config_path, reference_eval_dir):
    """Curve rows (step 0 from the reference, then each planned checkpoint) and the last held-out accuracy."""
    cfg = resolve_config(load_config(config_path))
    run_dir = run_dir_for(cfg)
    plan = json.loads((run_dir / "planned_steps.json").read_text())
    info = {"run_id": run_dir.name, "arm": arm_name(cfg), "seed": cfg["training"]["seed"]}
    rows = [{**info, "step": 0, **checkpoint_row(reference_eval_dir)}]
    for step in plan["save_steps"]:
        rows.append({**info, "step": step, **checkpoint_row(run_dir / "eval" / f"step_{step}")})
    val = [json.loads(line) for line in (run_dir / "val_log.jsonl").read_text().splitlines() if line.strip()]
    last_val = [v for v in val if v["step"] == plan["stop_step"]][-1]
    return info, rows, last_val["eval_rewards/accuracies"], cfg["data"]["val_size"]


# ---------------------------------------------------------------- report

def build_report(runs_list, reference_eval_dir):
    configs = [line.strip() for line in Path(runs_list).read_text().splitlines() if line.strip()]
    all_rows, accuracy, arm_of_run = [], {}, {}
    for path in configs:
        info, rows, acc, n_val = load_run(path, reference_eval_dir)
        all_rows += rows
        accuracy[info["run_id"]] = accuracy_check(acc, n_val)
        arm_of_run[info["run_id"]] = info["arm"]
    curves = pd.DataFrame(all_rows)
    trained = curves[curves["step"] > 0]
    last = trained.loc[trained.groupby("run_id")["step"].idxmax()].set_index("run_id")
    full_last = last[last["arm"] == "full"]
    step0 = curves[curves["step"] == 0].iloc[0]

    win = {run: win_rate_check(r["win_rate"], r["win_rate_se"]) for run, r in full_last.iterrows()}
    drops = {m: diversity_drop_check(step0[m], list(full_last[m]), list(full_last[f"{m}_se"])) for m in DIVERSITY}
    overlap = kl_overlap(trained.groupby("run_id")["kl"].max().to_dict(), arm_of_run)
    report = {
        "runs": configs, "reference_eval_dir": str(reference_eval_dir),
        "a_dpo_learns": {"heldout_accuracy": accuracy, "full_ft_win_rate": win,
                         "pass": all(v["pass"] for v in accuracy.values()) and all(v["pass"] for v in win.values())},
        "b_diversity_drop": {"by_metric": drops, "n_metrics_passing": sum(d["pass"] for d in drops.values())},
        "c_kl_overlap": overlap,
    }
    return curves, report


def report_markdown(report, curves):
    a, b, c = report["a_dpo_learns"], report["b_diversity_drop"], report["c_kl_overlap"]
    lines = ["# Pilot go/no-go report", "", f"Runs: {', '.join(Path(r).stem for r in report['runs'])}", "",
             f"## (a) DPO learns: {'PASS' if a['pass'] else 'FAIL'}", "",
             "| Run | Held-out accuracy | SE | Pass |", "|---|---|---|---|"]
    lines += [f"| {run} | {v['accuracy']:.3f} | {v['se']:.3f} | {v['pass']} |" for run, v in a["heldout_accuracy"].items()]
    lines += ["", "| Full FT run | Win rate vs reference | SE | Pass |", "|---|---|---|---|"]
    lines += [f"| {run} | {v['win_rate']:.3f} | {v['se']:.3f} | {v['pass']} |" for run, v in a["full_ft_win_rate"].items()]
    lines += ["", f"## (b) Full fine-tuning lowers diversity: {b['n_metrics_passing']} of {len(DIVERSITY)} metrics pass",
              "", "| Metric | Step 0 | Final (by seed) | Mean drop | Seed spread | Mean bootstrap SE | Pass |",
              "|---|---|---|---|---|---|---|"]
    for m, d in b["by_metric"].items():
        finals = ", ".join(f"{v:.4f}" for v in d["final_by_seed"])
        lines.append(f"| {m} | {d['step0']:.4f} | {finals} | {d['mean_drop']:.4f} | {d['seed_spread']:.4f} | "
                     f"{d['mean_prompt_bootstrap_se']:.4f} | {d['pass']} |")
    lines += ["", f"## (c) KL overlap: shared range [0, {c['shared_max_kl']:.3f}] nats", "",
              "| Arm | Reach (max KL) | Shared fraction |", "|---|---|---|"]
    lines += [f"| {arm} | {c['arm_reach'][arm]:.3f} | {c['shared_fraction'][arm]:.2f} |" for arm in sorted(c["arm_reach"])]
    lines += ["", "## Curves (means; SEs in curves.csv)", "",
              "| Run | Step | KL | Win rate | Reward | Cosine | Vendi | EAD | Tokens | Truncated | KL bias (seq gap) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in curves.iterrows():
        gap = "" if r["seq_gap"] is None or pd.isna(r["seq_gap"]) else f"{r['seq_gap']:.3f}"
        lines.append(f"| {r['run_id']} | {r['step']} | {r['kl']:.3f} | {r['win_rate']:.3f} | {r['mean_reward']:.2f} | "
                     f"{r['cosine_distance_v1']:.4f} | {r['vendi_v1']:.3f} | {r['ead_v1']:.4f} | "
                     f"{r['mean_n_tokens']:.0f} | {r['truncation_rate']:.3f} | {gap} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-list", required=True)
    parser.add_argument("--reference-eval-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; analysis outputs are write-once")
    curves, report = build_report(args.runs_list, args.reference_eval_dir)
    out.mkdir(parents=True)
    curves.to_csv(out / "curves.csv", index=False)
    atomic_write_json(out / "report.json", report)
    atomic_write_text(out / "report.md", report_markdown(report, curves))
    print(report_markdown(report, curves))


if __name__ == "__main__":
    main()
