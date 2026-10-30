"""Tests for the main-sweep configs (D30 learning rates) and the run lists that the job array reads."""

from pathlib import Path

from loradiv.train import run_dir_for, run_prefix
from loradiv.utils import load_config, resolve_config

REPO = Path(__file__).resolve().parents[1]
MAIN_DIR = REPO / "configs" / "semester" / "main"

SELECTED_LR = {"full": 1e-6, 64: 1e-5, 16: 3e-5, 4: 1e-4, 1: 1e-4}   # D30


def read_list(name):
    return [line.strip() for line in (REPO / "configs" / "semester" / name).read_text().splitlines() if line.strip()]


def test_main_configs_cover_every_arm_and_seed_with_the_selected_lr():
    seen = set()
    run_dirs = set()
    for path in sorted(MAIN_DIR.glob("*.yaml")):
        cfg = resolve_config(load_config(path))
        t, tr = cfg["training"], cfg["treatment"]
        arm = "full" if tr["type"] == "full" else tr["lora"]["r"]
        assert isinstance(t["learning_rate"], float) and t["learning_rate"] == SELECTED_LR[arm], path.name
        assert t["stop_fraction"] == 1.0 and t["epochs"] == 2 and t["n_checkpoints"] == 6 and t["beta"] == 0.1
        assert t["n_early_checkpoints"] == 3   # D31
        assert t["per_device_batch_size"] == 16 and t["gradient_checkpointing"] is True
        assert path.stem == f"{run_prefix(cfg).split('_')[0]}_s{t['seed']}"   # file name matches the config
        seen.add((arm, t["seed"]))
        run_dirs.add(run_dir_for(cfg).name)
    assert seen == {(arm, s) for arm in SELECTED_LR for s in (0, 1, 2)}
    assert len(run_dirs) == 15


def test_pilot_and_rest_lists_split_the_main_sweep():
    pilot, rest = read_list("pilot_runs.txt"), read_list("main_rest_runs.txt")
    assert sorted(Path(p).stem for p in pilot) == ["full_s0", "full_s1", "full_s2", "r4_s0", "r64_s0"]   # D15
    assert len(rest) == 10 and not set(pilot) & set(rest)
    assert {REPO / p for p in pilot + rest} == set(MAIN_DIR.glob("*.yaml"))
