"""Tests for the LR-tuning configs (D29 grid and its extension): every file loads, and the files cover exactly the grid."""

from pathlib import Path

from loradiv.train import run_prefix
from loradiv.utils import load_config, make_run_id, resolve_config

SEMESTER = Path(__file__).resolve().parents[1] / "configs" / "semester"
LR_DIRS = [SEMESTER / "lr_tuning", SEMESTER / "lr_tuning_ext"]

GRID = {  # D29, approved by Nafis 2026-10-29; the 4th values are the extension for top-edge winners (lr_tuning_ext/)
    "full": [3e-7, 1e-6, 3e-6],
    64: [3e-6, 1e-5, 3e-5], 16: [3e-6, 1e-5, 3e-5, 1e-4],
    4: [1e-5, 3e-5, 1e-4, 3e-4], 1: [1e-5, 3e-5, 1e-4, 3e-4],
}


def test_lr_tuning_configs_match_the_grid():
    found = {}
    run_ids = set()
    for path in sorted(p for d in LR_DIRS for p in d.glob("*.yaml")):
        cfg = resolve_config(load_config(path))
        t, tr = cfg["training"], cfg["treatment"]
        assert isinstance(t["learning_rate"], float), f"{path.name}: learning_rate parsed as {type(t['learning_rate'])}"
        assert t["stop_fraction"] == 0.25 and t["seed"] == 0 and t["beta"] == 0.1
        assert t["per_device_batch_size"] == 16 and t["gradient_checkpointing"] is True
        key = "full" if tr["type"] == "full" else tr["lora"]["r"]
        if key != "full":
            assert tr["lora"]["alpha"] == 2 * key
        found.setdefault(key, []).append(t["learning_rate"])
        assert run_prefix(cfg).startswith("lrtune_")
        run_ids.add(make_run_id(run_prefix(cfg), cfg))
    assert {k: sorted(v) for k, v in found.items()} == GRID
    assert len(run_ids) == 18   # every run gets its own directory
