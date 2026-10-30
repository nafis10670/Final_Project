"""End-to-end smoke test (CLAUDE.md Section 5.6, step 1): the real pipeline at tiny scale, in under 10 minutes.

Command line (run from the repo root on a GPU node; downloads the datasets and models on first use):
    python -m loradiv.smoke                    # HF generate backend
    python -m loradiv.smoke --backend vllm     # also tests vLLM and the vLLM-vs-HF log-prob check
    python -m loradiv.smoke --backend vllm --vllm-python <path/to/vllm-env/bin/python>   # vLLM in its own env

What it runs, using the same functions as the real runs (train.train, evaluate.evaluate, evaluate.evaluate_run):
  1. Small data files: 64 training pairs and 16 validation pairs (D16 filter on the first rows of train_prefs),
     and 5 eval prompts (D20 keyword filter on test_prefs). They are written inside the smoke directory,
     never to data/, because data/ holds the frozen study files.
  2. Step 0 of a reference run: 5 prompts x 4 samples, rewards from the small reward model (D22).
  3. DPO training: LoRA r=4, 64 pairs, 2 epochs, effective batch 16 (8 optimizer steps), 2 checkpoints.
  4. Evaluation of both checkpoints against the step-0 reference.
  5. Checks: step-0 KL is about 0, step-0 win rate against itself is 0.5, every planned checkpoint has
     metrics.json, and the logs exist. Writes smoke_report.json with the checks and the stage timings.

Smoke-only settings (never used in a comparison): learning rate 5e-5, max_new_tokens 256, 4 samples per
prompt, the small reward model, and a dirty git tree allowed (recorded in provenance.json).
Every output goes to <runs_dir>/smoke/<timestamp>/, so a re-run never overwrites an earlier one.
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from loradiv import data, evaluate, train
from loradiv.utils import atomic_write_json, atomic_write_text, deep_merge, load_config, resolve_config

REPO_ROOT = Path(__file__).resolve().parents[1]
N_TRAIN, N_VAL, N_PROMPTS = 64, 16, 5
N_ROWS_TO_FILTER = 400  # enough train_prefs rows for 64 + 16 pairs to pass the D16 filter
TIME_LIMIT_S = 600


def smoke_overrides(smoke_dir, backend, vllm_python=None):
    """Config values that differ from configs/base.yaml in the smoke test."""
    d = Path(smoke_dir) / "data"
    generation = {"backend": backend, "n_samples": 4, "max_new_tokens": 256}
    if vllm_python:
        generation["python"] = vllm_python  # interpreter of a separate vLLM environment
    return {
        "data": {"train_subset_ids": str(d / "train_subset_ids.json"), "val_ids": str(d / "val_ids.json"),
                 "eval_prompts": str(d / "eval_prompts.jsonl")},
        "treatment": {"type": "lora", "lora": {"r": 4, "alpha": None}},
        "training": {"epochs": 2, "effective_batch_size": 16, "per_device_batch_size": 4,
                     "learning_rate": 5e-5, "n_checkpoints": 2,
                     "n_early_checkpoints": 0},   # keeps the smoke test under 10 minutes
        "generation": generation,
        "reward": {"model": "Skywork/Skywork-Reward-V2-Qwen3-0.6B", "revision": None},
        "paths": {"runs_dir": str(smoke_dir)},
    }


# ---------------------------------------------------------------- data

def make_smoke_data(cfg):
    """Write the small training, validation, and eval-prompt files named in cfg["data"]."""
    d, t = cfg["data"], cfg["training"]
    tok = data._tokenizer(cfg)

    rows = data._load_split(d["dataset"], d["train_split"], d["dataset_revision"])[:N_ROWS_TO_FILTER]
    kept, counts = data.filter_pairs(rows, tok, t["max_length"], t["max_prompt_length"])
    train_ids, val_ids = data.draw_subsets(kept, N_TRAIN, N_VAL, d["data_seed"])
    atomic_write_json(d["train_subset_ids"], {"smoke": True, "filter_counts": counts, "ids": train_ids})
    atomic_write_json(d["val_ids"], {"smoke": True, "filter_counts": counts, "ids": val_ids})

    test_rows = data._load_split(d["dataset"], d["eval_split"], d["dataset_revision"])
    prompts = data.keyword_candidates(test_rows, d["uf_eval"]["keywords"], N_PROMPTS, d["data_seed"],
                                      tokenizer=tok, max_prompt_length=t["max_prompt_length"])
    data.write_jsonl(d["eval_prompts"], [{k: p[k] for k in ("prompt_id", "source", "prompt")} for p in prompts])


# ---------------------------------------------------------------- checks

def read_jsonl_if_exists(path):
    path = Path(path)
    return data.read_jsonl(path) if path.exists() else []


def run_checks(ref_eval_dir, run_dir):
    """Pass/fail checks on the smoke outputs, plus the numbers worth looking at by eye."""
    checks = {}
    step0 = json.loads((ref_eval_dir / "metrics.json").read_text())["per_prompt_means"]
    checks["step0_kl_about_0"] = abs(step0["kl"]["mean"]) < 1e-3
    checks["step0_win_rate_is_0.5"] = abs(step0["win_rate"]["mean"] - 0.5) < 1e-9

    steps = [s for s, _ in evaluate.planned_checkpoints(run_dir)]
    checks["all_checkpoints_evaluated"] = all((run_dir / "eval" / f"step_{s}" / "metrics.json").exists()
                                              for s in steps)
    # Every evaluation must compare the sampler's own log-probs with the recompute (both backends record them).
    eval_dirs = [ref_eval_dir] + [run_dir / "eval" / f"step_{s}" for s in steps]
    checks["sampler_vs_recompute_compared"] = all(
        json.loads((d / "logprobs_sanity.json").read_text()).get("n_compared", 0) > 0 for d in eval_dirs)
    train_log = read_jsonl_if_exists(run_dir / "train_log.jsonl")
    val_log = read_jsonl_if_exists(run_dir / "val_log.jsonl")
    checks["train_log_written"] = len(train_log) > 0
    checks["val_log_has_one_row_per_checkpoint"] = len(val_log) == len(steps)

    summary = {}
    for name, eval_dir in [("step_0", ref_eval_dir)] + [(f"step_{s}", run_dir / "eval" / f"step_{s}") for s in steps]:
        m = json.loads((eval_dir / "metrics.json").read_text())
        means = m["per_prompt_means"]
        summary[name] = {
            "kl": means["kl"]["mean"], "win_rate": means["win_rate"]["mean"],
            "mean_reward": means["mean_reward"]["mean"], "mean_n_tokens": means["mean_n_tokens"]["mean"],
            "truncation_rate": m["truncation_rate"],
            "kl_sample_sd": m.get("kl_sample_sd"), "sampler_recompute_seq_gap": m.get("sampler_recompute_seq_gap"),
            **{k: means[k]["mean"] for k in ("cosine_distance_v1", "vendi_v1", "ead_v1")},
            "stage_seconds": {k: v["seconds"] for k, v in json.loads((eval_dir / "timing.json").read_text()).items()},
        }
        sanity = eval_dir / "logprobs_sanity.json"
        if sanity.exists():
            summary[name]["sampler_vs_recompute"] = json.loads(sanity.read_text())

    runtime = [r for r in train_log if "train_runtime" in r]
    plan = json.loads((run_dir / "planned_steps.json").read_text())
    train_timing = {"max_steps": plan["max_steps"]}
    if runtime:
        train_timing["train_runtime_s"] = runtime[-1]["train_runtime"]
        train_timing["sec_per_step"] = runtime[-1]["train_runtime"] / plan["max_steps"]
    train_timing["gpu_max_mem_gb"] = max((r.get("gpu_max_mem_gb", 0) for r in train_log), default=None)
    return checks, summary, train_timing


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    parser.add_argument("--runs-dir", default=os.environ.get("LORADIV_RUNS_DIR", "runs"))
    parser.add_argument("--vllm-python", default=None,
                        help="Python of a separate vLLM environment (sets generation.python)")
    args = parser.parse_args()

    os.chdir(REPO_ROOT)  # train.py checks git here, and evaluate.py starts `python -m loradiv.generate` here
    start = time.time()
    smoke_dir = Path(args.runs_dir).resolve() / "smoke" / datetime.now().strftime("%Y%m%d_%H%M%S")
    smoke_dir.mkdir(parents=True)

    cfg = resolve_config(deep_merge(load_config("configs/base.yaml"), smoke_overrides(smoke_dir, args.backend, args.vllm_python)))
    config_path = smoke_dir / "smoke_config.yaml"
    atomic_write_text(config_path, yaml.safe_dump(cfg, sort_keys=True))
    timing = {}

    def log(msg):
        print(f"[smoke {time.time() - start:6.1f}s] {msg}", flush=True)

    log(f"writing to {smoke_dir}")
    t0 = time.time()
    make_smoke_data(cfg)
    timing["data_s"] = time.time() - t0
    log("data files written")

    t0 = time.time()
    ref_dir = smoke_dir / "ref_smoke"
    ref_eval_dir = evaluate.evaluate(cfg, str(config_path), ref_dir, 0, None, None, None)
    timing["step0_eval_s"] = time.time() - t0
    log("step 0 evaluated")

    t0 = time.time()
    run_dir = train.train(cfg, allow_dirty=True)
    timing["train_s"] = time.time() - t0
    log(f"training done: {run_dir}")

    t0 = time.time()
    evaluate.evaluate_run(cfg, str(config_path), run_dir, ref_eval_dir)
    timing["checkpoint_eval_s"] = time.time() - t0
    log("checkpoints evaluated")

    checks, summary, train_timing = run_checks(ref_eval_dir, run_dir)
    timing["total_s"] = time.time() - start
    checks["under_10_minutes"] = timing["total_s"] < TIME_LIMIT_S
    report = {"passed": all(checks.values()), "checks": checks, "backend": args.backend,
              "timing": {k: round(v, 1) for k, v in timing.items()}, "training": train_timing,
              "per_step": summary, "run_dir": str(run_dir), "reference_eval_dir": str(ref_eval_dir)}
    atomic_write_json(smoke_dir / "smoke_report.json", report)

    print(json.dumps(report, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else str(x)))
    log("PASSED" if report["passed"] else f"FAILED: {[k for k, ok in checks.items() if not ok]}")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
