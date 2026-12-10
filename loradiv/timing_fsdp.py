"""Full fine-tuning timing with FSDP over several GPUs (docs/decisions_paper.md P59, P60): the 4-GPU version of
loradiv.timing, for models whose full fine-tuning does not fit on one A6000 (OLMo-2-7B-SFT, P58).

Command line (repo root, on GPU52, one call per step; slurm/paper_timing_fsdp.sbatch runs them in order):
    torchrun --standalone --nproc_per_node=4 -m loradiv.timing_fsdp --config <base.yaml> --out-dir <dir> --probe <b>
    torchrun --standalone --nproc_per_node=4 -m loradiv.timing_fsdp --config <base.yaml> --out-dir <dir> --throughput

The trainer is train.build_trainer with training.fsdp_gpus = number of processes and save_resume_state false, so
the timing runs the same code as a real P59 run (fp32 shard policy, bf16 autocast, effective batch 32).
  --probe b:     2 optimizer steps on the 32 longest training pairs at per-device batch b (the worst case, as in
                 loradiv.timing). Writes probe_b<b>.json with the peak memory of the fullest GPU. Each batch size
                 runs in its own torchrun call, because an out-of-memory error on one GPU stops the whole call.
  --throughput:  at the largest probed batch whose peak reserved memory is under 90% of the GPU (D28):
                 the reference log-prob precompute over the 10k training and 500 validation pairs (P62,
                 inside setup_s), 20 optimizer steps on the training subset (mean seconds per step over steps 3 to 20), one
                 held-out evaluation on the 500 validation pairs, and one checkpoint save in the P59 format
                 (full state dict gathered on rank 0, then converted to bf16), timed. The saved test checkpoint
                 is deleted afterwards; it is a timing artifact, not a result.
The learning rate is the placeholder of loradiv.timing (1e-6): it does not change step time or memory.
Memory (P68) is in GiB (2**30 bytes) although the keys say "gb", as in loradiv.timing. The peak counters are reset
after the reference log-prob precompute, so peak_* is the training peak (the one D28 judges) and precompute_peak_*
is the peak before training (loading and sharding the reference, then its precompute), both on the fullest GPU.
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import yaml

from loradiv import timing, train
from loradiv.utils import (atomic_write_json, atomic_write_text, collect_provenance, deep_merge, git_is_dirty,
                           load_config, resolve_config)


def fsdp_config(cfg, batch_size, n_gpus):
    """cfg as a P59 full fine-tuning run on n_gpus GPUs at a per-device batch size, with the placeholder LR."""
    return resolve_config(deep_merge(cfg, {"treatment": {"type": "full"},
                                           "training": {"per_device_batch_size": batch_size, "fsdp_gpus": n_gpus,
                                                        "save_resume_state": False,
                                                        "learning_rate": timing.PLACEHOLDER_LR}}))


def largest_fitting_batch(out_dir, gpu_gb):
    """Largest probed per-device batch whose peak reserved memory is under MAX_MEMORY_FRACTION of the GPU, or None.
    A batch size with no probe file (its call failed, for example out of memory) does not fit."""
    fits = []
    for f in Path(out_dir).glob("probe_b*.json"):
        p = json.loads(f.read_text())
        if p["peak_reserved_gb"] < timing.MAX_MEMORY_FRACTION * gpu_gb:
            fits.append(p["per_device_batch_size"])
    return max(fits) if fits else None


def max_over_ranks(value):
    """The largest value of a float over all processes (the fullest GPU)."""
    import torch
    import torch.distributed as dist
    t = torch.tensor([float(value)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def precompute_peak(trainer):
    """Peak allocated and reserved GiB of the reference log-prob precompute on the fullest GPU (P68)."""
    return {f"precompute_{k}": round(max_over_ranks(v), 2) for k, v in trainer.precompute_peak_gib.items()}


def peak_memory():
    """Peak allocated and reserved GiB on the fullest GPU."""
    import torch
    return {"peak_allocated_gb": round(max_over_ranks(torch.cuda.max_memory_allocated() / 2**30), 2),
            "peak_reserved_gb": round(max_over_ranks(torch.cuda.max_memory_reserved() / 2**30), 2)}


def probe(cfg, batch_size, n_gpus, out_dir):
    """2 optimizer steps on the longest pairs at one per-device batch size."""
    probe_ds, lengths = timing.longest_pairs(cfg, timing.N_PROBE_PAIRS)
    trainer = train.build_trainer(fsdp_config(cfg, batch_size, n_gpus), out_dir / "trainer_tmp", probe_ds, probe_ds,
                                  max_steps=2, disable_tqdm=True)
    timer = timing.step_timer()
    trainer.add_callback(timer)
    trainer.train()
    result = {"per_device_batch_size": batch_size, "n_gpus": n_gpus,
              "gradient_accumulation_steps": cfg["training"]["effective_batch_size"] // (batch_size * n_gpus),
              "probe_pair_token_lengths": lengths, "second_step_s": round(timer.times[1] - timer.times[0], 2),
              **peak_memory(), **precompute_peak(trainer)}
    if train.is_main_process():
        atomic_write_json(out_dir / f"probe_b{batch_size}.json", result)
    return result


def throughput(cfg, n_gpus, out_dir, gpu_gb):
    """Step time, held-out evaluation time and one P59 checkpoint save, at the largest fitting batch."""
    import torch.distributed as dist
    batch_size = largest_fitting_batch(out_dir, gpu_gb)
    if batch_size is None:
        raise SystemExit("no probed batch size fits; nothing to time")
    run_cfg = fsdp_config(cfg, batch_size, n_gpus)
    train_ds, val_ds = train.load_pairs(run_cfg)
    t0 = time.perf_counter()
    trainer = train.build_trainer(run_cfg, out_dir / "trainer_tmp", train_ds, val_ds,
                                  max_steps=timing.N_THROUGHPUT_STEPS, disable_tqdm=True)
    setup_s = time.perf_counter() - t0
    timer = timing.step_timer()
    trainer.add_callback(timer)
    trainer.train()
    gaps = [b - a for a, b in zip(timer.times, timer.times[1:])][timing.N_WARMUP_STEPS - 1:]
    t0 = time.perf_counter()
    val_metrics = trainer.evaluate()
    eval_s = time.perf_counter() - t0

    save_dir = out_dir / "save_test" / "checkpoint-0"
    t0 = time.perf_counter()
    trainer.save_model(str(save_dir))          # every rank takes part in gathering the full state dict
    dist.barrier()
    gather_save_s = time.perf_counter() - t0
    result = {"per_device_batch_size": batch_size, "n_gpus": n_gpus,
              "gradient_accumulation_steps": cfg["training"]["effective_batch_size"] // (batch_size * n_gpus),
              "setup_s": round(setup_s, 1), "sec_per_step": round(sum(gaps) / len(gaps), 3),
              "sec_per_step_min_max": [round(min(gaps), 3), round(max(gaps), 3)], "n_steps_timed": len(gaps),
              "val_eval_s": round(eval_s, 1), "val_eval_loss_placeholder_lr": val_metrics.get("eval_loss"),
              "checkpoint_gather_and_save_s": round(gather_save_s, 1), **peak_memory(), **precompute_peak(trainer)}
    if train.is_main_process():
        result["checkpoint_fp32_gb"] = round(train.dir_size_gb(save_dir), 2)
        t0 = time.perf_counter()
        train.slim_checkpoint(save_dir, full_finetune=True)
        result["checkpoint_to_bf16_s"] = round(time.perf_counter() - t0, 1)
        result["checkpoint_bf16_gb"] = round(train.dir_size_gb(save_dir), 2)
        shutil.rmtree(out_dir / "save_test")   # timing artifact only
        atomic_write_json(out_dir / "throughput.json", result)
    dist.barrier()
    return result


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True, help="one folder for all calls of one timing job")
    parser.add_argument("--probe", type=int, help="per-device batch size to probe")
    parser.add_argument("--throughput", action="store_true")
    args = parser.parse_args()
    if (args.probe is None) == (not args.throughput):
        raise SystemExit("pass exactly one of --probe <b> or --throughput")

    if git_is_dirty("."):
        raise SystemExit("git working tree is dirty; commit first (CLAUDE.md rule 3.4)")
    n_gpus = int(os.environ.get("WORLD_SIZE", "1"))
    if n_gpus < 2:
        raise SystemExit("launch with torchrun --nproc_per_node=<GPUs>")
    cfg = resolve_config(load_config(args.config))
    out_dir = Path(args.out_dir).resolve()
    if train.is_main_process():
        out_dir.mkdir(parents=True, exist_ok=True)
        if not (out_dir / "config.yaml").exists():
            atomic_write_text(out_dir / "config.yaml", yaml.safe_dump(cfg, sort_keys=True))
            atomic_write_json(out_dir / "provenance.json",
                              collect_provenance(".", [cfg["data"]["train_subset_ids"], cfg["data"]["val_ids"]]))
    else:
        train.wait_for_file(out_dir / "config.yaml")

    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    result = probe(cfg, args.probe, n_gpus, out_dir) if args.probe else throughput(cfg, n_gpus, out_dir, gpu_gb)
    if train.is_main_process():
        print(json.dumps({"gpu": torch.cuda.get_device_name(0), "gpu_total_gb": round(gpu_gb, 2), **result}, indent=2))


if __name__ == "__main__":
    main()
