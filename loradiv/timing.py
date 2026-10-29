"""Training timing and memory measurement (CLAUDE.md Section 5.6, step 1): sets per_device_batch_size.

Command line (repo root, on a GPU node):
    python -m loradiv.timing --config configs/base.yaml

What it measures, with train.build_trainer (the same trainer the real runs use), for two arms:
LoRA r=64 (the largest LoRA rank) and full fine-tuning.
  1. Memory probe: 2 optimizer steps at effective batch 32 on the 32 longest training pairs (the D16
     filter caps prompt plus response at max_length, so these are the worst case). It tries per-device
     batch 1, 2, 4, 8, 16 and stops at the first out-of-memory error. Records peak GPU memory.
  2. Throughput, at each arm's largest per-device batch whose peak reserved memory is under 90% of the
     GPU: 20 optimizer steps on the 10k training subset (mean seconds per step over steps 3 to 20),
     and one held-out evaluation on the 500 validation pairs.

The learning rate is a placeholder (1e-6): it does not change step time or memory. No checkpoints are
saved. Outputs go to <runs_dir>/timing/<timestamp>/, so a re-run never overwrites an earlier one.
"""

import argparse
import gc
import json
import time
from datetime import datetime
from pathlib import Path

import yaml

from loradiv import data, train
from loradiv.utils import (atomic_write_json, atomic_write_text, collect_provenance, deep_merge, git_is_dirty,
                           load_config, resolve_config)

ARMS = {"lora_r64": {"type": "lora", "lora": {"r": 64, "alpha": None}}, "full": {"type": "full"}}
PROBE_BATCH_SIZES = [1, 2, 4, 8, 16]
N_PROBE_PAIRS = 32
N_THROUGHPUT_STEPS = 20
N_WARMUP_STEPS = 2          # excluded from the mean step time
MAX_MEMORY_FRACTION = 0.9
PLACEHOLDER_LR = 1e-6


def arm_config(cfg, treatment, per_device_batch_size):
    """cfg with one arm's treatment, a per-device batch size, and the placeholder learning rate."""
    return resolve_config(deep_merge(cfg, {"treatment": treatment,
                                           "training": {"per_device_batch_size": per_device_batch_size,
                                                        "learning_rate": PLACEHOLDER_LR}}))


def longest_pairs(cfg, n):
    """The n training pairs with the longest prompt + response (chosen or rejected), in TRL format."""
    from datasets import Dataset, load_dataset
    d = cfg["data"]
    rows = load_dataset(d["dataset"], split=d["train_split"], revision=d["dataset_revision"])
    rows_by_id = {r["prompt_id"]: r for r in rows}
    with open(d["train_subset_ids"]) as f:
        ids = json.load(f)["ids"]
    tok = data._tokenizer(cfg)
    length = {pid: max(data.conversation_length(tok, rows_by_id[pid]["chosen"]),
                       data.conversation_length(tok, rows_by_id[pid]["rejected"])) for pid in ids}
    top = sorted(ids, key=lambda pid: -length[pid])[:n]
    return Dataset.from_list(train.build_pairs(rows_by_id, top)), [length[pid] for pid in top]


def step_timer():
    """A TrainerCallback that records the wall-clock time at the end of every optimizer step."""
    from transformers import TrainerCallback

    class StepTimer(TrainerCallback):
        def __init__(self):
            self.times = []

        def on_step_end(self, args, state, control, **kwargs):
            self.times.append(time.perf_counter())

    return StepTimer()


def free_gpu():
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def memory_probe(cfg, treatment, batch_size, probe_ds, out_dir):
    """2 optimizer steps on the longest pairs. Returns peak memory in GB, or {"oom": True}."""
    import torch
    free_gpu()
    trainer = None
    try:
        trainer = train.build_trainer(arm_config(cfg, treatment, batch_size), out_dir, probe_ds, probe_ds,
                                      max_steps=2, disable_tqdm=True)
        timer = step_timer()
        trainer.add_callback(timer)
        trainer.train()
        result = {"oom": False,
                  "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                  "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                  "second_step_s": round(timer.times[1] - timer.times[0], 2)}
    except torch.cuda.OutOfMemoryError:
        result = {"oom": True}
    del trainer
    free_gpu()
    return result


def throughput(cfg, treatment, batch_size, out_dir):
    """N_THROUGHPUT_STEPS optimizer steps on the training subset, then one held-out evaluation."""
    import torch
    free_gpu()
    arm_cfg = arm_config(cfg, treatment, batch_size)
    train_ds, val_ds = train.load_pairs(arm_cfg)
    t0 = time.perf_counter()
    trainer = train.build_trainer(arm_cfg, out_dir, train_ds, val_ds, max_steps=N_THROUGHPUT_STEPS,
                                  disable_tqdm=True)
    setup_s = time.perf_counter() - t0  # model loading and dataset tokenization
    timer = step_timer()
    trainer.add_callback(timer)
    trainer.train()
    gaps = [b - a for a, b in zip(timer.times, timer.times[1:])][N_WARMUP_STEPS - 1:]
    t0 = time.perf_counter()
    val_metrics = trainer.evaluate()
    eval_s = time.perf_counter() - t0
    result = {"per_device_batch_size": batch_size,
              "gradient_accumulation_steps": cfg["training"]["effective_batch_size"] // batch_size,
              "setup_s": round(setup_s, 1), "sec_per_step": round(sum(gaps) / len(gaps), 3),
              "sec_per_step_min_max": [round(min(gaps), 3), round(max(gaps), 3)],
              "n_steps_timed": len(gaps), "val_eval_s": round(eval_s, 1),
              "val_eval_loss_placeholder_lr": val_metrics.get("eval_loss"),
              "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    del trainer
    free_gpu()
    return result


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    if git_is_dirty("."):
        raise SystemExit("git working tree is dirty; commit first (CLAUDE.md rule 3.4)")
    cfg = resolve_config(load_config(args.config))
    out_dir = Path(cfg["paths"]["runs_dir"]).resolve() / "timing" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True)
    atomic_write_text(out_dir / "config.yaml", yaml.safe_dump(cfg, sort_keys=True))
    atomic_write_json(out_dir / "provenance.json",
                      collect_provenance(".", [cfg["data"]["train_subset_ids"], cfg["data"]["val_ids"]]))

    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    probe_ds, probe_lengths = longest_pairs(cfg, N_PROBE_PAIRS)
    report = {"gpu": torch.cuda.get_device_name(0), "gpu_total_gb": round(gpu_gb, 2),
              "effective_batch_size": cfg["training"]["effective_batch_size"],
              "probe_pair_token_lengths": probe_lengths, "arms": {}}
    print(f"probe pairs: {N_PROBE_PAIRS} longest, {min(probe_lengths)} to {max(probe_lengths)} tokens", flush=True)

    for name, treatment in ARMS.items():
        probes = {}
        for b in PROBE_BATCH_SIZES:
            probes[b] = memory_probe(cfg, treatment, b, probe_ds, out_dir / "trainer_tmp")
            print(f"[{name}] probe batch {b}: {probes[b]}", flush=True)
            if probes[b]["oom"]:
                break
        fits = [b for b, p in probes.items() if not p["oom"] and p["peak_reserved_gb"] < MAX_MEMORY_FRACTION * gpu_gb]
        arm = {"memory_probe": probes, "largest_fitting_batch": max(fits) if fits else None}
        if fits:
            arm["throughput"] = throughput(cfg, treatment, max(fits), out_dir / "trainer_tmp")
            print(f"[{name}] throughput: {arm['throughput']}", flush=True)
        report["arms"][name] = arm
        atomic_write_json(out_dir / "timing.json", report)  # partial results survive a later failure

    print(json.dumps(report, indent=2))
    print(out_dir)


if __name__ == "__main__":
    main()
