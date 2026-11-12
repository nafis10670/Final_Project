"""Failure-analysis tables and examples (D1 to D4 of write_up/semester/checklist.md).

Command line (needs NumPy, pandas and PyYAML; reads evaluated run directories):
    python -m loradiv.analysis.failure_analysis --runs-dir backups/gaivi/runs \
        --reference-eval-dir backups/gaivi/runs/ref_a4f963/eval/step_0 --out analysis/<date>_failure_analysis

  D1. How far each arm moves. Per arm (mean over seeds): learning rate, final mean KL, final win rate, the DPO
      reward margin beta * Delta at the end of training (mean of rewards/margins over the last 10% of logged steps)
      and on the 500 held-out pairs at the last checkpoint, and Delta = margin / beta, the log-ratio gap between
      chosen and rejected responses that the model actually learned (nats).
  D2. Non-monotone sequence KL. For every run and every pair of consecutive checkpoints, the change in mean KL and
      its prompt-level standard error (SD of the per-prompt change / sqrt(200)). A decrease counts when the change is
      below -2 SE. For each counted decrease: the change in per-token KL, mean length and truncation rate.
  D3. How much text the embedding model reads. all-mpnet-base-v2 truncates its input at 384 word pieces. Per arm,
      at step 0 and the last checkpoint: share of samples longer than 384 Qwen tokens (a proxy for word pieces)
      and the truncation rate at max_new_tokens = 1024.
  D4. Qualitative examples. LoRA r=64 seed 0 against full fine-tuning seed 0 at the checkpoints whose mean KL is
      closest to 6 nats: the prompt where full fine-tuning lost the most diversity, the one where it lost the
      least, and the one with the largest r=64 minus full difference. Three responses (first 45 words) from step 0
      and from each model.

Outputs in --out: d1_movement.csv, d2_kl_decreases.csv, d2_summary.csv, d3_embedding_coverage.csv, d4_examples.md,
report.md, inputs.txt.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from loradiv.analysis.matched_kl import read_arms
from loradiv.utils import atomic_write_text

ARMS_FILES = ["configs/semester/main_arms.txt", "configs/semester/a2_arms.txt",
              "configs/semester/a1_b0.05_arms.txt", "configs/semester/a1_b0.5_arms.txt"]
EMBED_LIMIT = 384
EXAMPLE_KL = 6.0


def all_runs(arms_files=ARMS_FILES):
    """{run_id: arm label}, one label per run (first arms file that lists it)."""
    runs = {}
    for f in arms_files:
        for arm, run_id in read_arms(f):
            runs.setdefault(run_id, arm if "_b" in arm else f"{arm}_b0.1")
    return runs


def step_dirs(run_dir, ref_eval_dir):
    plan = json.loads((run_dir / "planned_steps.json").read_text())
    return [(0, Path(ref_eval_dir))] + [(s, run_dir / "eval" / f"step_{s}") for s in plan["save_steps"]]


def per_prompt(eval_dir):
    return pd.read_parquet(eval_dir / "metrics_per_prompt.parquet").set_index("prompt_id").sort_index()


# ---------------------------------------------------------------- D1

def movement(runs, runs_dir):
    rows = []
    for run_id, arm in runs.items():
        run_dir = Path(runs_dir) / run_id
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        beta = cfg["training"]["beta"]
        log = [r for r in map(json.loads, (run_dir / "train_log.jsonl").read_text().splitlines()) if "rewards/margins" in r]
        tail = log[-max(1, len(log) // 10):]
        val = json.loads((run_dir / "val_log.jsonl").read_text().splitlines()[-1])
        last = json.loads((run_dir / "planned_steps.json").read_text())["save_steps"][-1]
        m = json.loads((run_dir / "eval" / f"step_{last}" / "metrics.json").read_text())["per_prompt_means"]
        train_margin = float(np.mean([r["rewards/margins"] for r in tail]))
        rows.append({"arm": arm, "run_id": run_id, "beta": beta, "learning_rate": cfg["training"]["learning_rate"],
                     "final_kl": m["kl"]["mean"], "final_win_rate": m["win_rate"]["mean"],
                     "train_margin": train_margin, "val_margin": val["eval_rewards/margins"],
                     "val_accuracy": val["eval_rewards/accuracies"],
                     "train_delta_nats": train_margin / beta, "val_delta_nats": val["eval_rewards/margins"] / beta})
    per_run = pd.DataFrame(rows)
    return per_run.groupby(["arm", "beta"], sort=False).mean(numeric_only=True).reset_index()


# ---------------------------------------------------------------- D2

def kl_decreases(runs, runs_dir, ref_eval_dir):
    events, summary = [], []
    for run_id, arm in runs.items():
        steps = step_dirs(Path(runs_dir) / run_id, ref_eval_dir)
        frames = [(s, per_prompt(d)) for s, d in steps]
        n = 0
        for (s0, a), (s1, b) in zip(frames[:-1], frames[1:]):
            change = b["kl"] - a["kl"]
            se = change.std(ddof=1) / np.sqrt(len(change))
            if change.mean() < -2 * se:
                n += 1
                events.append({"arm": arm, "run_id": run_id, "from_step": s0, "to_step": s1,
                               "kl_from": a["kl"].mean(), "kl_to": b["kl"].mean(), "kl_change": change.mean(),
                               "se": se, "kl_per_token_change": (b["kl_per_token"] - a["kl_per_token"]).mean(),
                               "length_change": (b["mean_n_tokens"] - a["mean_n_tokens"]).mean(),
                               "truncation_change": (b["truncation_rate"] - a["truncation_rate"]).mean()})
        summary.append({"arm": arm, "run_id": run_id, "n_intervals": len(frames) - 1, "n_decreases": n})
    events = pd.DataFrame(events)
    s = pd.DataFrame(summary).groupby("arm", sort=False).agg(runs=("run_id", "count"), intervals=("n_intervals", "sum"),
                                                              decreases=("n_decreases", "sum")).reset_index()
    if len(events):
        e = events.assign(length_down=events["length_change"] < 0,
                          per_token_down=events["kl_per_token_change"] < 0)
        g = e.groupby("arm").agg(with_length_drop=("length_down", "sum"), with_per_token_drop=("per_token_down", "sum"))
        s = s.merge(g, on="arm", how="left").fillna(0)
    return events, s


# ---------------------------------------------------------------- D3

def embedding_coverage(runs, runs_dir, ref_eval_dir):
    rows = []
    g = pd.read_parquet(Path(ref_eval_dir) / "generations.parquet")
    rows.append({"arm": "reference model", "step": 0, "share_over_384": float((g["n_tokens"] > EMBED_LIMIT).mean()),
                 "truncation_rate": float((g["finish_reason"] == "length").mean()), "mean_tokens": float(g["n_tokens"].mean())})
    by_arm = {}
    for run_id, arm in runs.items():
        run_dir = Path(runs_dir) / run_id
        last = json.loads((run_dir / "planned_steps.json").read_text())["save_steps"][-1]
        g = pd.read_parquet(run_dir / "eval" / f"step_{last}" / "generations.parquet", columns=["n_tokens", "finish_reason"])
        by_arm.setdefault(arm, []).append(((g["n_tokens"] > EMBED_LIMIT).mean(), (g["finish_reason"] == "length").mean(),
                                           g["n_tokens"].mean()))
    for arm, v in by_arm.items():
        v = np.array(v, dtype=float)
        rows.append({"arm": arm, "step": "final", "share_over_384": v[:, 0].mean(), "truncation_rate": v[:, 1].mean(),
                     "mean_tokens": v[:, 2].mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- D4

def closest_step(run_dir, ref_eval_dir, target):
    best = min(step_dirs(run_dir, ref_eval_dir)[1:], key=lambda sd: abs(per_prompt(sd[1])["kl"].mean() - target))
    return best[0], best[1]


def first_words(text, n=45):
    words = " ".join(text.split()).split(" ")
    return " ".join(words[:n]) + (" ..." if len(words) > n else "")


def examples(runs, runs_dir, ref_eval_dir):
    ids = {arm: rid for rid, arm in runs.items() if "_s0_" in rid}   # the seed-0 run of each arm
    full_dir, lora_dir = Path(runs_dir) / ids["full_b0.1"], Path(runs_dir) / ids["r64_b0.1"]
    (fs, fd), (ls, ld) = closest_step(full_dir, ref_eval_dir, EXAMPLE_KL), closest_step(lora_dir, ref_eval_dir, EXAMPLE_KL)
    ref, full, lora = per_prompt(Path(ref_eval_dir)), per_prompt(fd), per_prompt(ld)
    m = "cosine_distance_v1"
    drop = ref[m] - full[m]
    picks = [("largest diversity loss under full fine-tuning", drop.idxmax()),
             ("smallest diversity loss under full fine-tuning", drop.idxmin()),
             ("largest r=64 minus full difference", (lora[m] - full[m]).idxmax())]
    gens = {name: pd.read_parquet(d / "generations.parquet", columns=["prompt_id", "sample_idx", "response_text"])
            for name, d in (("step 0", Path(ref_eval_dir)), ("full", fd), ("r64", ld))}
    prompts = pd.read_parquet(Path(ref_eval_dir) / "prompts.parquet").set_index("prompt_id")["prompt"]
    lines = [f"# D4. Qualitative examples (full fine-tuning seed 0 at step {fs}, mean KL {full['kl'].mean():.2f}; "
             f"LoRA r=64 seed 0 at step {ls}, mean KL {lora['kl'].mean():.2f})", ""]
    for title, pid in picks:
        lines += [f"## {title}: `{pid}`", "", f"Prompt: {first_words(prompts[pid], 60)}", "",
                  f"Cosine distance over 16 samples: step 0 {ref.loc[pid, m]:.3f}, full {full.loc[pid, m]:.3f}, "
                  f"r=64 {lora.loc[pid, m]:.3f}. Per-prompt KL: full {full.loc[pid, 'kl']:.1f}, r=64 {lora.loc[pid, 'kl']:.1f}.", ""]
        for name, g in gens.items():
            lines.append(f"**{name}**")
            for _, r in g[g["prompt_id"] == pid].sort_values("sample_idx").head(3).iterrows():
                lines.append(f"- {first_words(r['response_text'])}")
            lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- report

def table(df, cols, fmt):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(r[c]) else fmt.get(c, "{}").format(r[c]) for c in cols) + " |")
    return lines


def report(d1, d2_events, d2_summary, d3):
    lines = ["# Failure-analysis tables (D1 to D3)", "", "## D1. How far each arm moves (means over seeds)", ""]
    lines += table(d1, ["arm", "beta", "learning_rate", "final_kl", "final_win_rate", "train_margin", "train_delta_nats",
                        "val_margin", "val_delta_nats", "val_accuracy"],
                   {"learning_rate": "{:.0e}", "final_kl": "{:.2f}", "final_win_rate": "{:.3f}", "train_margin": "{:.3f}",
                    "train_delta_nats": "{:.1f}", "val_margin": "{:.3f}", "val_delta_nats": "{:.1f}", "val_accuracy": "{:.3f}"})
    lines += ["", "## D2. Decreases in sequence KL between consecutive checkpoints (change below -2 SE)", ""]
    lines += table(d2_summary, list(d2_summary.columns), {c: "{:.0f}" for c in d2_summary.columns if c != "arm"})
    if len(d2_events):
        lines += ["", "Every counted decrease:", ""]
        lines += table(d2_events, ["arm", "run_id", "from_step", "to_step", "kl_from", "kl_to", "se", "kl_per_token_change",
                                   "length_change", "truncation_change"],
                       {"kl_from": "{:.2f}", "kl_to": "{:.2f}", "se": "{:.2f}", "kl_per_token_change": "{:+.4f}",
                        "length_change": "{:+.1f}", "truncation_change": "{:+.3f}"})
    lines += ["", f"## D3. Responses longer than the embedding model's {EMBED_LIMIT}-word-piece input", ""]
    lines += table(d3, ["arm", "step", "share_over_384", "truncation_rate", "mean_tokens"],
                   {"share_over_384": "{:.3f}", "truncation_rate": "{:.3f}", "mean_tokens": "{:.0f}"})
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--reference-eval-dir", required=True)
    parser.add_argument("--arms-files", nargs="+", default=ARMS_FILES, help="arms files (default: semester)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; analysis outputs are write-once")
    runs = all_runs(args.arms_files)
    d1 = movement(runs, args.runs_dir)
    d2_events, d2_summary = kl_decreases(runs, args.runs_dir, args.reference_eval_dir)
    d3 = embedding_coverage(runs, args.runs_dir, args.reference_eval_dir)
    d4 = examples(runs, args.runs_dir, args.reference_eval_dir)
    out.mkdir(parents=True)
    d1.to_csv(out / "d1_movement.csv", index=False)
    d2_events.to_csv(out / "d2_kl_decreases.csv", index=False)
    d2_summary.to_csv(out / "d2_summary.csv", index=False)
    d3.to_csv(out / "d3_embedding_coverage.csv", index=False)
    atomic_write_text(out / "d4_examples.md", d4)
    (out / "inputs.txt").write_text(f"runs_dir: {args.runs_dir}\nreference_eval_dir: {args.reference_eval_dir}\n"
                                    + "".join(f"arms file: {f}\n" for f in args.arms_files))
    text = report(d1, d2_events, d2_summary, d3)
    atomic_write_text(out / "report.md", text)
    print(text)


if __name__ == "__main__":
    main()
