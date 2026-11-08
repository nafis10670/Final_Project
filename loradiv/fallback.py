"""Reduced-scale fallback (CLAUDE.md Section 5.6, step 6; proposal promise): the whole study, end to end, on one
GPU in under 2 hours.

Command line (run from the repo root on a GPU node, clean git tree; downloads the models on first use):
    python -m loradiv.fallback                     # generation backend from configs/base.yaml (vLLM)
    python -m loradiv.fallback --backend hf        # Hugging Face generate, for machines without vLLM

What it runs, with the same functions as the real study (train.train, evaluate.evaluate, evaluate.evaluate_run,
matched_kl.run_analysis):
  1. Eval prompts: data/fallback_eval_prompts.jsonl, 50 of the 200 frozen prompts (every 4th line of
     data/eval_prompts.jsonl: 25 NoveltyBench, 25 UltraFeedback). A fixed committed file, so every rerun has the
     same config hash, run IDs and sampling seeds. Written once with `python -m loradiv.fallback --write-prompts`.
  2. Step 0 of the untuned model: 50 prompts x 8 samples, rewards from the small reward model (D22).
  3. DPO training, two arms, seed 0, beta 0.1: LoRA r=4 and full fine-tuning, each on the first 1,000 pairs of
     the frozen 10k subset, 1 epoch (about 32 optimizer steps), 4 checkpoints, with the main-sweep learning rates (D30).
  4. Evaluation of every checkpoint against step 0 (same protocol as the study, at 50 x 8).
  5. Matched-KL analysis: r=4 against full fine-tuning (configs/analysis.yaml settings, 1,000 resamples).
  6. Checks: step-0 KL is about 0, step-0 win rate is 0.5, every checkpoint is evaluated, total time under 2 hours.
     Writes fallback_report.json with the checks, stage timings and the primary-metric result.

Fallback-only settings (its numbers never enter a comparison): 1,000 training pairs, 100 validation pairs,
1 epoch, 4 checkpoints, 50 prompts x 8 samples, the small reward model, one seed per arm.
Every output goes to <runs_dir>/fallback/<timestamp>/, so a re-run never overwrites an earlier one.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

from loradiv import evaluate, train
from loradiv.data import read_jsonl, write_jsonl
from loradiv.utils import atomic_write_json, atomic_write_text, deep_merge, load_config, resolve_config

REPO_ROOT = Path(__file__).resolve().parents[1]
N_TRAIN, N_VAL, PROMPT_STRIDE, N_SAMPLES = 1000, 100, 4, 8
ARMS = {  # arm label: (treatment, learning rate from the main sweep, D30)
    "r4": ({"type": "lora", "lora": {"r": 4, "alpha": None}}, 1.0e-4),
    "full": ({"type": "full"}, 1.0e-6),
}
FALLBACK_PROMPTS = "data/fallback_eval_prompts.jsonl"
TIME_LIMIT_S = 2 * 3600
ANALYSIS_RESAMPLES = 1000


def fallback_overrides(fallback_dir, backend):
    """Config values that differ from configs/base.yaml in the fallback (shared by both arms and step 0)."""
    generation = {"n_samples": N_SAMPLES}
    if backend:
        generation["backend"] = backend
    return {
        "data": {"eval_prompts": FALLBACK_PROMPTS,
                 "max_train_pairs": N_TRAIN, "max_val_pairs": N_VAL},
        "training": {"epochs": 1, "n_checkpoints": 4, "n_early_checkpoints": 0, "seed": 0},
        "generation": generation,
        "reward": {"model": "Skywork/Skywork-Reward-V2-Qwen3-0.6B", "revision": None},
        "paths": {"runs_dir": str(fallback_dir)},
    }


def write_eval_prompts(src, dst):
    """Every PROMPT_STRIDE-th prompt of the frozen eval file (the file is 100 NoveltyBench, then 100 UltraFeedback)."""
    rows = read_jsonl(src)[::PROMPT_STRIDE]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    if Path(dst).exists():
        raise SystemExit(f"{dst} exists; the fallback prompt file is frozen")
    write_jsonl(dst, rows)
    return len(rows)


def run_checks(ref_eval_dir, run_dirs):
    """Pass/fail checks on the outputs."""
    step0 = json.loads((ref_eval_dir / "metrics.json").read_text())["per_prompt_means"]
    checks = {"step0_kl_about_0": abs(step0["kl"]["mean"]) < 1e-3,
              "step0_win_rate_is_0.5": abs(step0["win_rate"]["mean"] - 0.5) < 1e-9}
    for arm, run_dir in run_dirs.items():
        steps = [s for s, _ in evaluate.planned_checkpoints(run_dir)]
        checks[f"{arm}_all_checkpoints_evaluated"] = all(
            (run_dir / "eval" / f"step_{s}" / "metrics.json").exists() for s in steps)
    return checks


def analyse(fallback_dir, run_dirs, ref_eval_dir):
    """Matched-KL comparison of r4 against full with the study's analysis code; writes analysis/ in fallback_dir."""
    from loradiv.analysis.matched_kl import AXES, METRICS, plot_axis, report_markdown, run_analysis

    settings = yaml.safe_load((REPO_ROOT / "configs" / "analysis.yaml").read_text())
    settings["bootstrap"]["n_resamples"] = ANALYSIS_RESAMPLES
    out = Path(fallback_dir) / "analysis"
    out.mkdir()
    arms_file = out / "arms.txt"
    arms_file.write_text("".join(f"{arm} {run_dir.name}\n" for arm, run_dir in run_dirs.items()))
    summary, diff_curves, run_curves = run_analysis(fallback_dir, arms_file, ref_eval_dir, settings)
    summary.to_csv(out / "summary.csv", index=False)
    diff_curves.to_csv(out / "diff_curves.csv", index=False)
    run_curves.to_csv(out / "run_curves.csv", index=False)
    atomic_write_text(out / "report.md", report_markdown(summary, settings))   # numbers first, figures last
    for axis in AXES:
        for metric in METRICS:
            plot_axis(run_curves, diff_curves, settings["reference_arm"], axis, metric, settings["delta"],
                      out / "figures")
    primary = summary[(summary["axis"] == "kl") & (summary["metric"] == settings["primary_metric"])].iloc[0]
    return {k: (float(primary[k]) if isinstance(primary[k], float) else primary[k])
            for k in ("arm", "metric", "D", "lo", "hi", "grid_max", "verdict")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["hf", "vllm"], default=None, help="default: configs/base.yaml")
    parser.add_argument("--runs-dir", default=os.environ.get("LORADIV_RUNS_DIR", "runs"))
    parser.add_argument("--write-prompts", action="store_true", help=f"write {FALLBACK_PROMPTS} once and exit")
    args = parser.parse_args()
    if args.write_prompts:
        os.chdir(REPO_ROOT)
        print(f"wrote {write_eval_prompts('data/eval_prompts.jsonl', FALLBACK_PROMPTS)} prompts to {FALLBACK_PROMPTS}")
        return

    os.chdir(REPO_ROOT)  # train.py checks git here, and evaluate.py starts `python -m loradiv.generate` here
    start = time.time()
    fallback_dir = Path(args.runs_dir).resolve() / "fallback" / datetime.now().strftime("%Y%m%d_%H%M%S")
    fallback_dir.mkdir(parents=True)
    timing = {}

    def log(msg):
        print(f"[fallback {time.time() - start:7.1f}s] {msg}", flush=True)

    base = deep_merge(load_config("configs/base.yaml"), fallback_overrides(fallback_dir, args.backend))
    n_prompts = len(read_jsonl(FALLBACK_PROMPTS))
    log(f"writing to {fallback_dir}; {n_prompts} eval prompts from {FALLBACK_PROMPTS}")

    t0 = time.time()
    ref_cfg = resolve_config(base)
    ref_dir = fallback_dir / "ref_fallback"
    ref_dir.mkdir()
    atomic_write_text(ref_dir / "config.yaml", yaml.safe_dump(ref_cfg, sort_keys=True))
    ref_eval_dir = evaluate.evaluate(ref_cfg, str(ref_dir / "config.yaml"), ref_dir, 0, None, None, None)
    timing["step0_eval_s"] = time.time() - t0
    log("step 0 evaluated")

    run_dirs = {}
    for arm, (treatment, lr) in ARMS.items():
        cfg = resolve_config(deep_merge(base, {"treatment": treatment, "training": {"learning_rate": lr}}))
        config_path = fallback_dir / f"{arm}_config.yaml"
        atomic_write_text(config_path, yaml.safe_dump(cfg, sort_keys=True))
        t0 = time.time()
        # Train in a child process, as the study does (slurm/train_eval.sbatch): its GPU memory is released when
        # it exits. In this process, full fine-tuning left about 20 GB allocated and vLLM refused to start (job 576262).
        subprocess.run([sys.executable, "-m", "loradiv.train", "--config", str(config_path)], check=True)
        run_dir = train.run_dir_for(cfg)
        timing[f"{arm}_train_s"] = time.time() - t0
        log(f"{arm}: training done: {run_dir.name}")
        t0 = time.time()
        evaluate.evaluate_run(cfg, str(run_dir / "config.yaml"), run_dir, ref_eval_dir)
        timing[f"{arm}_eval_s"] = time.time() - t0
        log(f"{arm}: checkpoints evaluated")
        run_dirs[arm] = run_dir

    t0 = time.time()
    result = analyse(fallback_dir, run_dirs, ref_eval_dir)
    timing["analysis_s"] = time.time() - t0
    log("analysis done")

    checks = run_checks(ref_eval_dir, run_dirs)
    timing["total_s"] = time.time() - start
    checks["under_2_hours"] = timing["total_s"] < TIME_LIMIT_S
    report = {"passed": all(checks.values()), "checks": checks, "backend": ref_cfg["generation"]["backend"],
              "timing": {k: round(v, 1) for k, v in timing.items()}, "primary_result": result,
              "run_dirs": {a: str(d) for a, d in run_dirs.items()}, "reference_eval_dir": str(ref_eval_dir)}
    atomic_write_json(fallback_dir / "fallback_report.json", report)
    print(json.dumps(report, indent=2, default=str))
    log("PASSED" if report["passed"] else f"FAILED: {[k for k, ok in checks.items() if not ok]}")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
