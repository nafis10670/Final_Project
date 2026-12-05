"""Tests for the CPU-side logic of loradiv.timing_fsdp (P60): which probed batch size the throughput step uses,
and the config a timing call trains with."""

import json

from loradiv.timing_fsdp import fsdp_config, largest_fitting_batch
from loradiv.utils import load_config, resolve_config


def write_probe(out, b, reserved):
    (out / f"probe_b{b}.json").write_text(json.dumps({"per_device_batch_size": b, "peak_reserved_gb": reserved}))


def test_largest_fitting_batch(tmp_path):
    gpu_gb = 47.43                                  # A6000; 90% is 42.69 GB (D28)
    assert largest_fitting_batch(tmp_path, gpu_gb) is None
    write_probe(tmp_path, 1, 30.0)
    write_probe(tmp_path, 2, 41.0)
    write_probe(tmp_path, 4, 44.0)                  # ran, but over the D28 limit
    assert largest_fitting_batch(tmp_path, gpu_gb) == 2


def test_fsdp_config_is_a_p59_full_run():
    cfg = resolve_config(load_config("configs/paper/o7bsft_base.yaml"))
    t = fsdp_config(cfg, 2, 4)
    assert t["treatment"]["type"] == "full"
    assert t["training"]["per_device_batch_size"] == 2 and t["training"]["fsdp_gpus"] == 4
    assert t["training"]["save_resume_state"] is False
    assert t["model"] == cfg["model"] and t["training"]["effective_batch_size"] == 32
