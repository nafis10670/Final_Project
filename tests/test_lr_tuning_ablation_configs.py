"""Tests for the ablation LR-tuning configs (D39): every file loads and the files cover exactly the grid."""

from pathlib import Path

from loradiv.train import run_dir_for, run_prefix
from loradiv.utils import load_config, resolve_config

REPO = Path(__file__).resolve().parents[1]
SEMESTER = REPO / "configs" / "semester"
ATTN, MLP = ("k_proj", "o_proj", "q_proj", "v_proj"), ("down_proj", "gate_proj", "up_proj")

GRID = {  # D39: centered on each arm's D30 learning rate, factor of about 3 apart
    ("full", 0.05): [3e-7, 1e-6, 3e-6], ("full", 0.5): [3e-7, 1e-6, 3e-6],
    (64, 0.05): [3e-6, 1e-5, 3e-5], (64, 0.5): [3e-6, 1e-5, 3e-5],
    (4, 0.05): [3e-5, 1e-4, 3e-4], (4, 0.5): [3e-5, 1e-4, 3e-4],
    ("r16", ATTN): [1e-5, 3e-5, 1e-4], ("r16", MLP): [1e-5, 3e-5, 1e-4],
}


def key(cfg):
    t, tr = cfg["training"], cfg["treatment"]
    if tr["type"] == "full":
        return ("full", t["beta"])
    modules = tr["lora"]["target_modules"]
    if modules == "all-linear":
        return (tr["lora"]["r"], t["beta"])
    assert tr["lora"]["r"] == 16 and t["beta"] == 0.1
    return ("r16", tuple(sorted(modules)))


def test_ablation_lr_tuning_configs_match_the_grid():
    paths = [REPO / line.strip() for line in (SEMESTER / "lr_tuning_ablation_runs.txt").read_text().splitlines()
             if line.strip()]
    assert set(paths) == set((SEMESTER / "lr_tuning_ablation").glob("*.yaml"))
    found, run_ids = {}, set()
    for path in paths:
        cfg = resolve_config(load_config(path))
        t = cfg["training"]
        assert isinstance(t["learning_rate"], float), path.name
        assert t["stop_fraction"] == 0.25 and t["seed"] == 0 and t["per_device_batch_size"] == 16
        assert run_prefix(cfg).startswith("lrtune_")
        found.setdefault(key(cfg), []).append(t["learning_rate"])
        run_ids.add(run_dir_for(cfg).name)
    assert {k: sorted(v) for k, v in found.items()} == GRID
    assert len(run_ids) == 24


EXTENSION = {  # D29 edge rule after job 571342: one grid step beyond each edge winner
    ("full", 0.05): [1e-5], ("full", 0.5): [1e-7], (64, 0.5): [1e-6], (4, 0.5): [1e-5], ("r16", ATTN): [3e-4],
}


def test_ablation_lr_tuning_extension_configs():
    paths = [REPO / line.strip() for line in (SEMESTER / "lr_tuning_ablation_ext_runs.txt").read_text().splitlines()
             if line.strip()]
    assert set(paths) == set((SEMESTER / "lr_tuning_ablation_ext").glob("*.yaml"))
    found, run_ids = {}, set()
    for path in paths:
        cfg = resolve_config(load_config(path))
        t = cfg["training"]
        assert t["stop_fraction"] == 0.25 and t["seed"] == 0 and t["per_device_batch_size"] == 16
        assert run_prefix(cfg).startswith("lrtune_")
        found.setdefault(key(cfg), []).append(t["learning_rate"])
        run_ids.add(run_dir_for(cfg).name)
    assert found == EXTENSION
    assert len(run_ids) == 5
