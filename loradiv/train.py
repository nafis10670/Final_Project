"""DPO training with TRL: LoRA or full fine-tuning, SIGTERM-safe, resumable (CLAUDE.md Sections 5.3, 6.1).

Command line:
    python -m loradiv.train --config configs/semester/<experiment>.yaml [--allow-dirty]
    python -m loradiv.train --config <config> --print-run-dir     # print the run directory and exit

What it does:
  1. Resolves the config and its run ID; refuses a dirty git tree (rule 3.4) unless --allow-dirty
     (smoke test only; recorded in provenance.json).
  2. Creates the run directory (or resumes it if it exists and is unfinished) and writes config.yaml,
     provenance.json, scope.txt, and a row in runs/index.csv.
  3. Builds the training and validation pairs from the saved ID files, as one-user-turn conversations
     (TRL applies the Qwen chat template, which adds the default system message; D24).
  4. Trains with TRL's DPOTrainer. Checkpoints are saved at n_checkpoints evenly spaced planned steps, plus
     n_early_checkpoints early ones (D31),
     each followed by a held-out DPO evaluation. If stop_fraction < 1 (LR tuning, D18), training stops
     at that fraction of the full-length schedule, with one evaluation there.
  5. On SIGTERM, saves a resumable checkpoint and exits. Re-running the same command resumes.

Precision (D25): weights and optimizer state are fp32; forward and backward run under bf16 autocast.
Pure bf16 weights would round away the very small updates of full fine-tuning (LR around 1e-7).
Saved full fine-tuning checkpoints are converted to bf16 once a newer checkpoint exists (only the
latest keeps fp32 weights and optimizer state, for resuming), following CLAUDE.md Section 4.4.

Two opt-in settings for 7B full fine-tuning (docs/decisions_paper.md P59). Both are read with a default of off, so
no existing config, run ID or run changes:
  - training.fsdp_gpus (default 1): if above 1, the run is sharded with FSDP over that many GPUs, launched with
    torchrun --nproc_per_node=<fsdp_gpus>. Weights and optimizer state stay fp32 and the forward and backward run
    under bf16 autocast, as on one GPU (D25); see FSDPDPOTrainer. Gradient accumulation is divided by the number
    of GPUs, so the effective batch stays effective_batch_size. The reference log-probs are computed once before
    training (TRL precompute_ref_log_probs, P62) instead of alongside each batch; the reference model and the
    autocast are the same, only the timing of that forward pass changes.
  - training.save_resume_state (default true): if false, checkpoints hold only the model weights (converted to
    bf16 at once), never the optimizer state, so the run cannot resume. A stopped run must start over in a new
    run directory; train() refuses to reuse a directory that already has checkpoints.
Optional spill (only with save_resume_state false): the environment variable LORADIV_SPILL sets a byte budget per
folder, for example "checkpoints=60,/general/nafisazad/lora-div/spill=45". Each new bf16 checkpoint stays in the
run's checkpoints/ folder while that budget allows, otherwise it is moved to the first listed folder with room and
replaced by a symlink, so evaluation finds every checkpoint at the usual path.
"""

import argparse
import gc
import json
import math
import os
import shutil
import signal
from datetime import datetime, timezone
from pathlib import Path

import yaml

from loradiv.utils import (atomic_write_json, atomic_write_text, collect_provenance, git_is_dirty, load_config,
                           load_tokenizer, make_run_id, resolve_config, update_index)


# ---------------------------------------------------------------- plan

# Run-name suffix for LoRA placements other than all linear layers (ablation A2). "all-linear" adds nothing,
# so every main-sweep run ID is unchanged.
PLACEMENT_NAMES = {"all-linear": "",
                   ("k_proj", "o_proj", "q_proj", "v_proj"): "attn",
                   ("down_proj", "gate_proj", "up_proj"): "mlp"}


def run_prefix(cfg):
    """Readable run-name prefix, for example r16_b0.1_s0, r16attn_b0.1_s0 or full_b0.1_s0 (lrtune_ for LR tuning).

    A config with a top-level `run_tag` gets it in front, for example q1.5b_r16_b0.1_s0 (paper scope, P5).
    Semester configs have no `run_tag`, so their run names do not change.
    """
    t = cfg["treatment"]
    if t["type"] == "full":
        kind = "full"
    else:
        modules = t["lora"].get("target_modules", "all-linear")
        kind = f"r{t['lora']['r']}" + PLACEMENT_NAMES[modules if isinstance(modules, str) else tuple(sorted(modules))]
    prefix = f"{kind}_b{cfg['training']['beta']}_s{cfg['training']['seed']}"
    if cfg["training"]["stop_fraction"] < 1.0:
        prefix = "lrtune_" + prefix
    return f"{cfg['run_tag']}_{prefix}" if cfg.get("run_tag") else prefix


def planned_steps(max_steps, n_checkpoints, stop_fraction, n_early=0, extra=()):
    """Steps at which to save and evaluate.

    Full runs: n_checkpoints evenly spaced steps ending at max_steps, e.g. 626 steps and 6 checkpoints
    give [104, 209, 313, 417, 522, 626]. n_early adds checkpoints inside the first interval by halving it
    again and again (D31): with n_early=3 the first interval 626/6 gives 52, 26, 13, so the plan becomes
    [13, 26, 52, 104, 209, 313, 417, 522, 626]. LR-tuning runs: only the stop step, ceil(stop_fraction * max_steps).
    `extra` adds listed steps to that plan (training.extra_checkpoints, P65; empty by default, so every earlier
    run's plan is unchanged). The standard steps always stay in the plan, so an analysis can use them alone.
    Returns (save_steps, eval_steps, stop_step).
    """
    stop_step = max_steps if stop_fraction >= 1.0 else math.ceil(stop_fraction * max_steps)
    save_steps = [round(k * max_steps / n_checkpoints) for k in range(1, n_checkpoints + 1)]
    if n_checkpoints > 0:
        save_steps += [round(max_steps / n_checkpoints / 2 ** k) for k in range(1, n_early + 1)]
        save_steps += list(extra)
    save_steps = sorted({s for s in save_steps if 1 <= s <= stop_step})
    eval_steps = sorted(set(save_steps) | {stop_step})
    return save_steps, eval_steps, stop_step


def run_dir_for(cfg):
    """The directory a resolved config trains into: <runs_dir>/<prefix>_<config hash>."""
    return Path(cfg["paths"]["runs_dir"]) / make_run_id(run_prefix(cfg), cfg)


# ---------------------------------------------------------------- data

def build_pairs(rows_by_id, ids):
    """TRL conversational preference format: prompt as one user turn, chosen/rejected as one assistant turn."""
    out = []
    for pid in ids:
        row = rows_by_id[pid]
        if len(row["chosen"]) != 2 or row["chosen"][1]["role"] != "assistant":
            raise ValueError(f"{pid}: expected exactly one user and one assistant turn")
        out.append({"prompt": [{"role": "user", "content": row["prompt"]}],
                    "chosen": [row["chosen"][1]], "rejected": [row["rejected"][1]]})
    return out


def load_pairs(cfg):
    """Training and validation pairs from the saved ID files (data/train_subset_ids.json, data/val_ids.json)."""
    from datasets import Dataset, load_dataset
    d = cfg["data"]
    rows = load_dataset(d["dataset"], split=d["train_split"], revision=d["dataset_revision"])
    rows_by_id = {r["prompt_id"]: r for r in rows}
    ids = {}
    for name, path in (("train", d["train_subset_ids"]), ("val", d["val_ids"])):
        with open(path) as f:
            ids[name] = json.load(f)["ids"]
    if "max_train_pairs" in d:  # smoke test and 2-hour fallback use a prefix of the subset
        ids["train"] = ids["train"][:d["max_train_pairs"]]
        ids["val"] = ids["val"][:d.get("max_val_pairs", len(ids["val"]))]
    return (Dataset.from_list(build_pairs(rows_by_id, ids["train"])),
            Dataset.from_list(build_pairs(rows_by_id, ids["val"])))


# ---------------------------------------------------------------- checkpoint housekeeping

def checkpoint_dirs(output_dir):
    """Existing checkpoint-<step> directories, sorted by step."""
    dirs = [p for p in Path(output_dir).glob("checkpoint-*") if p.name.split("-")[-1].isdigit()]
    return sorted(dirs, key=lambda p: int(p.name.split("-")[-1]))


def slim_checkpoint(ckpt_dir, full_finetune):
    """Drop resume-only state from a checkpoint that is no longer the latest (CLAUDE.md Section 4.4):
    delete optimizer.pt, and for full fine-tuning rewrite the weights in bf16. Model weights are kept."""
    import torch
    from safetensors.torch import load_file, save_file
    opt = Path(ckpt_dir) / "optimizer.pt"
    if opt.exists():
        opt.unlink()
    if full_finetune:
        for f in Path(ckpt_dir).glob("model*.safetensors"):
            tensors = load_file(str(f))
            if any(t.dtype == torch.float32 for t in tensors.values()):
                save_file({k: v.to(torch.bfloat16) if v.dtype == torch.float32 else v for k, v in tensors.items()},
                          str(f) + ".tmp", metadata={"format": "pt"})
                os.replace(str(f) + ".tmp", f)


def is_main_process():
    """True for the process that writes files: always on one GPU; rank 0 under torchrun (FSDP)."""
    return int(os.environ.get("RANK", "0")) == 0


def wait_for_file(path, timeout_s=600, poll_s=5):
    """Wait until path exists (another process writes it); raise after timeout_s seconds."""
    import time
    for _ in range(int(timeout_s / poll_s)):
        if Path(path).exists():
            return
        time.sleep(poll_s)
    raise SystemExit(f"{path} did not appear within {timeout_s} s")


def file_sizes(path):
    """Sorted (relative file path, size in bytes) for every file under path; compares a copy with its original."""
    return sorted((f.relative_to(path).as_posix(), f.stat().st_size) for f in Path(path).rglob("*") if f.is_file())


def dir_size_gb(path):
    """Total size of the files under path, in GB (10^9 bytes)."""
    return sum(size for _, size in file_sizes(path)) / 1e9


def parse_spill(text):
    """LORADIV_SPILL text "checkpoints=60,/some/folder=45" -> [("checkpoints", 60.0), ("/some/folder", 45.0)].
    "checkpoints" means the run's own checkpoints/ folder. Empty text gives []."""
    out = []
    for item in filter(None, (s.strip() for s in (text or "").split(","))):
        folder, budget = item.rsplit("=", 1)
        out.append((folder.strip(), float(budget)))
    return out


def choose_folder(size_gb, budgets, used_gb):
    """Index of the first folder whose used size plus size_gb fits its budget, or None if none fits."""
    for i, (_, budget) in enumerate(budgets):
        if used_gb[i] + size_gb <= budget:
            return i
    return None


def spill_checkpoint(ckpt_dir, budgets):
    """Keep ckpt_dir in the run's checkpoints/ folder if its budget allows, else move it to the first spill folder
    with room and leave a symlink in its place. Used sizes count the run's earlier checkpoints only.
    Returns the folder used, or None if nothing fits (the checkpoint then stays where it is)."""
    ckpt_dir = Path(ckpt_dir)
    run_id = ckpt_dir.parent.parent.name
    roots = [ckpt_dir.parent if f == "checkpoints" else Path(f) / run_id for f, _ in budgets]
    used = [0.0] * len(budgets)
    for other in checkpoint_dirs(ckpt_dir.parent):
        if other.name != ckpt_dir.name:
            parent = other.resolve().parent
            for i, root in enumerate(roots):
                if parent == root.resolve():
                    used[i] += dir_size_gb(other)
    i = choose_folder(dir_size_gb(ckpt_dir), budgets, used)
    if i is None:
        print(f"no spill folder has room for {ckpt_dir.name}; it stays in place", flush=True)
        return None
    if roots[i] == ckpt_dir.parent:
        return roots[i]
    dest = roots[i] / ckpt_dir.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ckpt_dir, dest)
    if file_sizes(ckpt_dir) != file_sizes(dest):
        raise RuntimeError(f"copy of {ckpt_dir} to {dest} does not match; the original is kept")
    shutil.rmtree(ckpt_dir)
    os.symlink(dest, ckpt_dir)
    print(f"moved {ckpt_dir.name} to {dest}", flush=True)
    return roots[i]


# ---------------------------------------------------------------- callbacks

def make_callback(run_dir, n_checkpoints, n_early, stop_fraction, full_finetune, save_resume_state=True, spill=(),
                  extra=()):
    """A TrainerCallback that controls saving, evaluation, stopping, SIGTERM, and the JSONL logs.

    The plan of save and eval steps is computed in on_train_begin from the trainer's own full-length
    step count (state.max_steps), and written to planned_steps.json.
    Under FSDP every process runs the callback, so only the main process (state.is_world_process_zero)
    writes files; on one GPU that is the only process, so nothing changes there.
    With save_resume_state false (P59), every new checkpoint is converted to bf16 at once and, if spill
    budgets are given, moved by spill_checkpoint; SIGTERM stops training without saving, since a
    weights-only checkpoint could not be resumed.
    """
    import torch
    from transformers import TrainerCallback

    class RunCallback(TrainerCallback):
        def __init__(self):
            self.sigterm = False
            self.save_steps, self.eval_steps, self.stop_step = [], [], None
            signal.signal(signal.SIGTERM, self._on_sigterm)

        def _on_sigterm(self, signum, frame):
            print("SIGTERM received: saving a checkpoint and stopping", flush=True)
            self.sigterm = True

        def on_train_begin(self, args, state, control, **kwargs):
            self.save_steps, self.eval_steps, self.stop_step = planned_steps(state.max_steps, n_checkpoints,
                                                                             stop_fraction, n_early, extra)
            if state.is_world_process_zero:
                atomic_write_json(Path(run_dir) / "planned_steps.json",
                                  {"max_steps": state.max_steps, "save_steps": self.save_steps,
                                   "eval_steps": self.eval_steps, "stop_step": self.stop_step})

        def on_step_end(self, args, state, control, **kwargs):
            step = state.global_step
            if step in self.save_steps:
                control.should_save = True
            if step in self.eval_steps:
                control.should_evaluate = True
            if step >= self.stop_step:
                control.should_training_stop = True
            if self.sigterm:
                control.should_save = save_resume_state   # P59: a weights-only checkpoint cannot be resumed
                control.should_training_stop = True
            return control

        def on_save(self, args, state, control, **kwargs):
            if not state.is_world_process_zero:
                return
            ckpts = checkpoint_dirs(args.output_dir)
            if save_resume_state:
                for old in ckpts[:-1]:
                    slim_checkpoint(old, full_finetune)
            else:   # P59: no checkpoint keeps resume state, so the newest one is slimmed too, then maybe moved
                slim_checkpoint(ckpts[-1], full_finetune)
                if spill:
                    spill_checkpoint(ckpts[-1], spill)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or not logs or any(k.startswith("eval_") for k in logs):
                return
            record = {"step": state.global_step, "epoch": state.epoch, **logs}
            if torch.cuda.is_available():
                record["gpu_max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            with open(Path(run_dir) / "train_log.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if not state.is_world_process_zero:
                return
            with open(Path(run_dir) / "val_log.jsonl", "a") as f:
                f.write(json.dumps({"step": state.global_step, **(metrics or {})}) + "\n")

    return RunCallback()


# ---------------------------------------------------------------- trainer

def fsdp_fields(cfg):
    """The DPOConfig fields that turn on FSDP2 full fine-tuning over several GPUs (P59 to P62, P68)."""
    return dict(
        # FSDP2; each decoder layer is one shard unit (found from the model's _no_split_modules). A full state
        # dict is gathered on rank 0 for every save, so checkpoints look the same as on one GPU.
        fsdp="full_shard auto_wrap",
        fsdp_config={"version": 2, "state_dict_type": "FULL_STATE_DICT", "reshard_after_forward": True},
        ddp_timeout=3600,   # rank 0 converts (and maybe moves) each checkpoint while the others wait
        # P68: reduce-scatter the gradients after every micro-batch. Without this, the Trainer runs all but the
        # last micro-batch of an optimizer step under accelerator.no_sync; FSDP2 then skips the reduce-scatter and
        # keeps each parameter's full-size (unsharded) fp32 gradient, so every GPU holds the gradients of the whole
        # model: 27.2 GiB at 7B (job 660164 ran out of memory there). The summed gradient is the same; only the
        # number of gradient exchanges per optimizer step changes.
        accelerator_config={"gradient_accumulation_kwargs": {"sync_each_batch": True}},
        # P62: the frozen reference scores every training and validation pair once, before training, under the
        # same bf16 autocast; then it is freed (P68), so training holds only the policy.
        precompute_ref_log_probs=True,
        # P61: TRL loads the reference itself; under FSDP it would use device_map="auto" and put a copy on every
        # GPU in every process. The revision pins it like the policy.
        model_init_kwargs={"device_map": None, "revision": cfg["model"]["revision"]},
    )


def build_trainer(cfg, output_dir, train_ds, val_ds, **overrides):
    """TRL DPOTrainer for one config: the fp32 model (D25), LoRA or full fine-tuning, and the DPOConfig.

    `overrides` replace DPOConfig fields; only loradiv.timing uses them (max_steps, disable_tqdm).
    The reference model is ref_model=None: TRL uses the adapter-disabled base model for LoRA, and a
    frozen copy of the starting model for full fine-tuning.
    With training.fsdp_gpus above 1 (P59), the policy and the reference model are sharded with FSDP2 over
    that many GPUs (see FSDPDPOTrainer for precision), and checkpoints are saved as one full state dict.
    """
    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM
    from trl import DPOConfig, DPOTrainer

    t = cfg["training"]
    n_gpus = t.get("fsdp_gpus", 1)
    tokenizer = load_tokenizer(cfg["model"])   # P28, P29: no change for Qwen
    model = AutoModelForCausalLM.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"],
                                                 torch_dtype=torch.float32)
    peft_config = None
    if cfg["treatment"]["type"] != "full":
        lora = cfg["treatment"]["lora"]
        peft_config = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                 target_modules=lora["target_modules"], task_type="CAUSAL_LM")

    use_bf16 = t["precision"] == "bf16" and torch.cuda.is_available()
    # max_prompt_length is not passed: recent TRL removed it from DPOConfig. The D16 filter (data.py)
    # already drops every pair whose prompt exceeds it, so it would never truncate anything here.
    # warmup_ratio is passed as warmup_steps: transformers v5 removed warmup_ratio and reads a float
    # in [0, 1) as a ratio, giving the same ceil(total_steps * ratio) warmup steps.
    assert 0 <= t["warmup_ratio"] < 1, "warmup_ratio must be in [0, 1)"
    fields = dict(
        output_dir=str(output_dir), beta=t["beta"], max_length=t["max_length"],
        learning_rate=t["learning_rate"],
        num_train_epochs=t["epochs"], per_device_train_batch_size=t["per_device_batch_size"],
        per_device_eval_batch_size=t["per_device_batch_size"],
        gradient_accumulation_steps=t["effective_batch_size"] // (t["per_device_batch_size"] * n_gpus),
        optim=t["optimizer"], lr_scheduler_type=t["lr_scheduler"], warmup_steps=t["warmup_ratio"],
        weight_decay=t["weight_decay"], max_grad_norm=t["max_grad_norm"], bf16=use_bf16,
        gradient_checkpointing=t["gradient_checkpointing"],
        seed=t["seed"], logging_steps=1, save_strategy="no", eval_strategy="no", report_to=[],
    )
    if not t.get("save_resume_state", True):
        fields["save_only_model"] = True   # P59: weights only, no optimizer, scheduler or RNG state
    trainer_class = DPOTrainer
    if n_gpus > 1:
        if peft_config is not None:
            raise SystemExit("fsdp_gpus > 1 is only for full fine-tuning (P59)")
        fields.update(fsdp_fields(cfg))
        trainer_class = fsdp_dpo_trainer_class(DPOTrainer)
        import trl.trainer.dpo_trainer as trl_dpo   # P63: TRL calls prepare_fsdp by this module-level name
        trl_dpo.prepare_fsdp = shard_reference_per_layer
    args = DPOConfig(**{**fields, **overrides})
    return trainer_class(model=model, ref_model=None, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                         processing_class=tokenizer, peft_config=peft_config)


def fsdp_dpo_trainer_class(dpo_trainer):
    """DPOTrainer for FSDP full fine-tuning over several GPUs (P59 to P68). Four changes to TRL's DPOTrainer:

    1. Precision (D25). By default Accelerate gives FSDP a bf16 policy with bf16=True: each layer's weights are
       rounded to bf16 when gathered and gradients are summed across GPUs in bf16. This sets param, reduce and
       output dtype to fp32 instead, so the bf16 compute comes only from autocast, exactly as in the single-GPU
       runs. It is set right after the Accelerator is created, before TRL shards the reference model and before
       the policy is sharded at the start of training, so both models use it.
    2. The reference log-prob precompute reads each dataset from a file all processes share (P66).
    3. After TRL's setup, the reference model is freed explicitly (P68), and the peak memory of the precompute
       is stored in self.precompute_peak_gib before the peak counters are reset, so later peaks are training only.
    4. GPU memory is printed at each stage, and a training step that runs out of memory prints PyTorch's memory
       summary first (P68).
    """
    import torch
    from torch.distributed.fsdp import MixedPrecisionPolicy

    class FSDPDPOTrainer(dpo_trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # P68: TRL drops the reference after the precompute (self.ref_model = None), but an FSDP2 module and
            # TRL's fused LM head forward refer to themselves, so Python frees the model only at its next cycle
            # collection. Free it now. The policy is still on the CPU here (FSDP moves it in train()).
            gc.collect()
            torch.cuda.empty_cache()
            print_gpu_memory("after the reference was freed")
            self.precompute_peak_gib = {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                                        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
            torch.cuda.reset_peak_memory_stats()   # from here on, peaks are training only (D28 judges those)
            self.add_callback(memory_report_callback(self))

        def create_accelerator_and_postprocess(self):
            super().create_accelerator_and_postprocess()
            self.accelerator.state.fsdp_plugin.mixed_precision_policy = MixedPrecisionPolicy(
                param_dtype=torch.float32, reduce_dtype=torch.float32, output_dtype=torch.float32)

        def _precompute_ref_logps(self, dataset, name, batch_size):
            """TRL's precompute (P62), with the GPU memory of every process printed before and after (P63)."""
            print_gpu_memory(f"before {name} precompute")
            dataset = shared_file_dataset(dataset, Path(self.args.output_dir).parent / "ref_logps_cache", name,
                                          self.accelerator)
            out = super()._precompute_ref_logps(dataset, name, batch_size)
            print_gpu_memory(f"after {name} precompute")
            return out

        def training_step(self, *args, **kwargs):
            """TRL's training step; on out of memory, prints PyTorch's memory summary first (P68)."""
            try:
                return super().training_step(*args, **kwargs)
            except torch.cuda.OutOfMemoryError:
                # every process that fails prints its own summary (job 660164 ran out on all 4 GPUs)
                rank = os.environ.get("RANK", "0")
                print_gpu_memory(f"out of memory in step {self.state.global_step + 1}")
                print(f"[rank {rank}] memory summary:\n{torch.cuda.memory_summary(abbreviated=True)}", flush=True)
                raise

    return FSDPDPOTrainer


def print_gpu_memory(when):
    """Print this process's allocated, reserved, peak allocated and peak reserved GPU memory, in GiB (2**30 bytes,
    the unit of the D28 limit and of torch's own messages) (P63, P68)."""
    import torch
    g = 2**30
    print(f"[rank {os.environ.get('RANK', '0')}] {when}: "
          f"allocated {torch.cuda.memory_allocated() / g:.2f} GiB, "
          f"reserved {torch.cuda.memory_reserved() / g:.2f} GiB, "
          f"peak allocated {torch.cuda.max_memory_allocated() / g:.2f} GiB, "
          f"peak reserved {torch.cuda.max_memory_reserved() / g:.2f} GiB", flush=True)


def memory_report_callback(trainer):
    """A TrainerCallback that prints GPU memory once the policy is sharded and after each of the first 3 steps (P68).
    The line after step 1 includes the peak of the first optimizer step, where AdamW creates its state (13.6 GiB
    per GPU at 7B) and, in its foreach update, a temporary as large as one more shard (about 6.8 GiB)."""
    from transformers import TrainerCallback

    class MemoryReport(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            on = getattr(trainer.accelerator.unwrap_model(trainer.model), "is_gradient_checkpointing", None)
            print_gpu_memory(f"policy sharded, training starts (gradient checkpointing: {on})")

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step <= 3:
                print_gpu_memory(f"after step {state.global_step}")

    return MemoryReport()


def shared_file_dataset(dataset, folder, name, accelerator):
    """The same rows as dataset, read from one Arrow file in folder that every process can open (P66).

    TRL's reference log-prob precompute writes its cache file (on rank 0 only) next to the dataset's own file.
    A dataset built in memory (Dataset.from_list) has no file, so each process put the cache path in its own
    temporary folder and ranks 1 to 3 could not find rank 0's file (job 658107). Rank 0 writes the copy once;
    every rank then reads that copy, so the cache file lands in the shared folder.
    """
    import torch.distributed as dist
    from datasets import Dataset
    if dataset.cache_files:
        return dataset
    paths = [str(Path(folder).resolve() / f"{name}_{dataset._fingerprint}.arrow")]
    if dist.is_initialized():
        dist.broadcast_object_list(paths, src=0)   # one path for all ranks, chosen by rank 0
    path = Path(paths[0])
    if accelerator.is_main_process and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        dataset.map(None, batched=True, cache_file_name=str(path), desc=f"Writing shared copy of {name} dataset")
    accelerator.wait_for_everyone()
    return Dataset.from_file(str(path))


def shard_reference_per_layer(model, accelerator):
    """Shard TRL's frozen reference model with FSDP2 one decoder layer at a time, then the rest as the root (P63).

    Replaces trl's prepare_fsdp, which shards the whole reference as one unit, so every forward pass gathered all
    29 GB of the 7B fp32 reference on every GPU (jobs 656935 and 657479 ran out of memory there). Per layer, a
    forward pass gathers one layer (about 0.9 GB) at a time, like the policy. Same fp32 policy as the trainer
    (FSDPDPOTrainer). The decoder-layer class comes from the model's _no_split_modules, as for the policy.
    """
    from torch.distributed.fsdp import fully_shard
    policy = accelerator.state.fsdp_plugin.mixed_precision_policy
    layer_classes = set(model._no_split_modules or [])
    layers = [m for m in model.modules() if type(m).__name__ in layer_classes]
    if not layers:
        raise RuntimeError(f"no decoder layers of {sorted(layer_classes)} found to shard")
    for layer in layers:
        fully_shard(layer, mp_policy=policy, reshard_after_forward=True)
    fully_shard(model, mp_policy=policy, reshard_after_forward=True)
    model.eval()
    return model


# ---------------------------------------------------------------- main

def train(cfg, allow_dirty=False):
    """Train one run, or resume it. Returns the run directory."""
    dirty = git_is_dirty(".")
    if dirty and not allow_dirty:
        raise SystemExit("git working tree is dirty; commit first (CLAUDE.md rule 3.4)")

    t = cfg["training"]
    if t["learning_rate"] is None or t["per_device_batch_size"] is None:
        raise SystemExit("learning_rate and per_device_batch_size must be set in the experiment config")
    n_gpus = t.get("fsdp_gpus", 1)
    if t["effective_batch_size"] % (t["per_device_batch_size"] * n_gpus) != 0:
        raise SystemExit("effective_batch_size must be a multiple of per_device_batch_size * fsdp_gpus")
    if int(os.environ.get("WORLD_SIZE", "1")) != n_gpus:
        raise SystemExit(f"fsdp_gpus is {n_gpus} but {os.environ.get('WORLD_SIZE', '1')} processes run; "
                         f"launch with torchrun --nproc_per_node={n_gpus} (P59)")
    full_finetune = cfg["treatment"]["type"] == "full"
    save_resume_state = t.get("save_resume_state", True)
    spill = parse_spill(os.environ.get("LORADIV_SPILL"))
    if spill and save_resume_state:
        raise SystemExit("LORADIV_SPILL is only for runs with save_resume_state: false (P59)")

    run_dir = run_dir_for(cfg)
    run_id = run_dir.name
    runs_dir = run_dir.parent
    output_dir = run_dir / "checkpoints"
    status_path = run_dir / "status.json"

    if not save_resume_state and checkpoint_dirs(output_dir):
        raise SystemExit(f"{run_id} has checkpoints from a stopped run and saves no resume state (P59), so it "
                         f"cannot resume; ask Nafis before moving or deleting that run directory")
    if not is_main_process():   # FSDP: rank 0 alone checks, creates and records the run directory (next branches)
        wait_for_file(run_dir / "config.yaml")
    elif run_dir.exists():
        saved = yaml.safe_load((run_dir / "config.yaml").read_text())
        if saved != cfg:
            raise SystemExit(f"{run_dir} exists with a different config; refusing to reuse it")
        if status_path.exists() and json.loads(status_path.read_text()).get("status") == "finished":
            raise SystemExit(f"{run_id} already finished; run directories are write-once (rule 3.5)")
        print(f"resuming {run_id}", flush=True)
    else:
        run_dir.mkdir(parents=True)
        atomic_write_text(run_dir / "config.yaml", yaml.safe_dump(cfg, sort_keys=True))
        atomic_write_text(run_dir / "scope.txt", cfg["scope"] + "\n")
        prov = collect_provenance(".", [cfg["data"]["train_subset_ids"], cfg["data"]["val_ids"],
                                        cfg["data"]["eval_prompts"]])
        prov["allow_dirty"] = allow_dirty
        atomic_write_json(run_dir / "provenance.json", prov)
    if is_main_process():
        update_index(runs_dir, run_id, {"status": "running", "prefix": run_prefix(cfg), "path": str(run_dir)})

    train_ds, val_ds = load_pairs(cfg)
    trainer = build_trainer(cfg, output_dir, train_ds, val_ds)

    callback = make_callback(run_dir, t["n_checkpoints"], t["n_early_checkpoints"], t["stop_fraction"], full_finetune,
                             save_resume_state, spill, t.get("extra_checkpoints", []))
    trainer.add_callback(callback)

    existing = checkpoint_dirs(output_dir)   # always empty without resume state (checked above)
    trainer.train(resume_from_checkpoint=str(existing[-1]) if existing else None)

    if not is_main_process():
        return run_dir
    if callback.sigterm:
        update_index(runs_dir, run_id, {"status": "preempted"})
        return run_dir
    if save_resume_state:   # without resume state every checkpoint was slimmed when it was saved
        for ckpt in checkpoint_dirs(output_dir):  # run finished: no checkpoint needs resume state any more
            slim_checkpoint(ckpt, full_finetune)
    atomic_write_json(status_path, {"status": "finished", "end_time": datetime.now(timezone.utc).isoformat()})
    update_index(runs_dir, run_id, {"status": "finished"})
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--allow-dirty", action="store_true", help="smoke test only")
    parser.add_argument("--print-run-dir", action="store_true", help="print the run directory and exit")
    args = parser.parse_args()
    cfg = resolve_config(load_config(args.config))
    if args.print_run_dir:
        print(run_dir_for(cfg))
        return
    run_dir = train(cfg, allow_dirty=args.allow_dirty)
    print(run_dir)


if __name__ == "__main__":
    main()
