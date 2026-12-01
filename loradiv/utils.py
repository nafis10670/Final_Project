"""Shared helpers: config loading, run IDs, atomic writes, seeds, and provenance."""

import copy
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import yaml

# Config sections that describe where files live, not what the experiment is.
# They are left out of the config hash, so the same experiment gets the same run ID on GAIVI and Colab.
NON_EXPERIMENT_KEYS = ("paths",)

# Hugging Face commits used when a config says `revision: null` (docs/decisions_paper.md P49).
# They live here, not in the configs, so pinning them does not change the config hash or any run ID.
# all-mpnet-base-v2: the only snapshot in the GAIVI cache (downloaded 2026-10-26) and Hugging Face main
# since 2025-08-19, so every run so far loaded it.
PINNED_REVISIONS = {
    "sentence-transformers/all-mpnet-base-v2": "e8c3b32edf5434bc2275fc9bab85f82640a19130",
}


def pinned_revision(name, revision):
    """The revision to load: the config value if set, else the pinned commit for `name`, else None (hub main)."""
    return revision if revision is not None else PINNED_REVISIONS.get(name)


# ---------------------------------------------------------------- config

def deep_merge(base, override):
    """Return a copy of `base` with values from `override` replacing it, recursively for dicts."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path):
    """Load a YAML config. If it has a `base` key, load that file first and merge this one on top."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base_path = cfg.pop("base", None)
    if base_path is not None:
        base_cfg = load_config(path.parent / base_path)
        cfg = deep_merge(base_cfg, cfg)
    return cfg


def resolve_config(cfg):
    """Fill in derived values so the saved config has every default written out."""
    cfg = copy.deepcopy(cfg)
    lora = cfg["treatment"]["lora"]
    if cfg["treatment"]["type"] == "lora" and lora["alpha"] is None:
        lora["alpha"] = lora["alpha_over_r"] * lora["r"]
    if cfg["paths"]["runs_dir"] is None:
        cfg["paths"]["runs_dir"] = os.environ.get("LORADIV_RUNS_DIR", "runs")
    return cfg


def config_hash(cfg, length=6):
    """Short SHA-256 hash of the experiment part of a config (independent of key order)."""
    experiment = {k: v for k, v in cfg.items() if k not in NON_EXPERIMENT_KEYS}
    text = json.dumps(experiment, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:length]


def make_run_id(prefix, cfg):
    """Readable prefix plus config hash, for example `r16_b0.1_s0_ab12cd`."""
    return f"{prefix}_{config_hash(cfg)}"


# ---------------------------------------------------------------- files

@contextmanager
def atomic_path(final_path):
    """Yield a temporary path in the same directory; rename it to `final_path` only if the block succeeds.

    Usage:
        with atomic_path(out / "metrics.json") as tmp:
            write_something(tmp)
    """
    final_path = Path(final_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=final_path.parent, prefix=f".{final_path.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        yield tmp_path
        os.replace(tmp_path, final_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def atomic_write_text(final_path, text):
    """Write a string to `final_path` atomically."""
    with atomic_path(final_path) as tmp:
        tmp.write_text(text)


def atomic_write_json(final_path, obj):
    """Write an object as indented JSON to `final_path` atomically."""
    atomic_write_text(final_path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


def file_sha256(path):
    """SHA-256 hex digest of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def update_index(runs_dir, run_id, fields):
    """Insert or update one row of runs/index.csv (one row per run), rewriting the file atomically."""
    import pandas as pd
    path = Path(runs_dir) / "index.csv"
    df = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=["run_id"])
    row = {"run_id": run_id, **{k: str(v) for k, v in fields.items()}}
    if (df["run_id"] == run_id).any():
        for k, v in row.items():
            df.loc[df["run_id"] == run_id, k] = v
    else:
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    with atomic_path(path) as tmp:
        df.to_csv(tmp, index=False)


# ---------------------------------------------------------------- tokenizer (P28, P29)

def apply_tokenizer_fixes(tokenizer, model_cfg):
    """Apply the per-family tokenizer settings in cfg["model"]; Qwen configs set neither key, so nothing changes.

    model.chat_template_date (P28): the Llama 3.2 template writes today's date into its system message unless
      `date_string` is defined. A `set` in front of the template defines it, so every prompt gets the same date.
    model.pad_token (P29): the pad token, for a tokenizer that has none. It must be a token of the vocabulary.
    """
    date = model_cfg.get("chat_template_date")
    if date is not None:
        template = tokenizer.chat_template
        if not isinstance(template, str) or "date_string" not in template:
            raise ValueError("model.chat_template_date is set, but the chat template has no date_string")
        prefix = '{%- set date_string = "' + date + '" %}'
        if not template.startswith(prefix):   # a tokenizer saved with a checkpoint already has it
            tokenizer.chat_template = prefix + template
    pad = model_cfg.get("pad_token")
    if pad is not None:
        if pad not in tokenizer.get_vocab():
            raise ValueError(f"model.pad_token {pad!r} is not in the vocabulary")
        tokenizer.pad_token = pad
    if tokenizer.pad_token is None:
        raise ValueError("the tokenizer has no pad token; set model.pad_token in the config")
    return tokenizer


def load_tokenizer(model_cfg, name_or_dir=None):
    """The policy tokenizer from the hub (cfg["model"] name and revision) or a local directory, with the fixes."""
    from transformers import AutoTokenizer
    if name_or_dir is None:
        tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"], revision=model_cfg["revision"])
    else:
        tokenizer = AutoTokenizer.from_pretrained(name_or_dir)
    return apply_tokenizer_fixes(tokenizer, model_cfg)


# ---------------------------------------------------------------- seeds

def sampling_seed(run_id, step, prompt_id):
    """Deterministic sampling seed from (run_id, checkpoint step, prompt_id), in [0, 2**31)."""
    text = f"{run_id}|{step}|{prompt_id}"
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % (2**31)


# ---------------------------------------------------------------- provenance

def _run(cmd, cwd=None):
    """Run a command and return its stdout, or None if it fails or is not installed."""
    try:
        result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True)
        return result.stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def git_is_dirty(repo_dir="."):
    """True if the git working tree has uncommitted changes (tracked or untracked, not ignored)."""
    status = _run(["git", "status", "--porcelain"], cwd=repo_dir)
    if status is None:
        raise RuntimeError(f"`git status` failed in {repo_dir}")
    return status.strip() != ""


def collect_provenance(repo_dir=".", data_files=()):
    """Collect what is needed to trace a run back to its code, data, software, and hardware."""
    try:
        import torch
        torch_info = {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
        }
    except ImportError:
        torch_info = {"torch": None}
    return {
        "git_commit": (_run(["git", "rev-parse", "HEAD"], cwd=repo_dir) or "").strip() or None,
        "git_diff": _run(["git", "diff", "HEAD"], cwd=repo_dir),
        "pip_freeze": _run([sys.executable, "-m", "pip", "freeze"]),
        "python": sys.version,
        "platform": platform.platform(),
        **torch_info,
        "nvidia_smi": _run(["nvidia-smi"]),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "start_time": datetime.now(timezone.utc).isoformat(),
        "data_hashes": {str(p): file_sha256(p) for p in data_files if Path(p).exists()},
    }
