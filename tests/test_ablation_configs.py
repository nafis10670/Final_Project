"""Tests for the ablation configs (A1: beta; A2: LoRA placement) and their run lists."""

from pathlib import Path

from loradiv.train import run_dir_for, run_prefix
from loradiv.utils import load_config, resolve_config

REPO = Path(__file__).resolve().parents[1]
SEMESTER = REPO / "configs" / "semester"
# Ablation learning rates from the ablation LR tuning (D39), selected by the D29 rule in D41
# (jobs 571342 and 571593). Keys: (arm, beta) for A1, the sorted placement for A2.
ABLATION_LR = {
    ("full", 0.05): 3e-6, ("full", 0.5): 3e-7,
    (64, 0.05): 1e-5, (64, 0.5): 3e-6,
    (4, 0.05): 1e-4, (4, 0.5): 3e-5,
    ("k_proj", "o_proj", "q_proj", "v_proj"): 1e-4,
    ("down_proj", "gate_proj", "up_proj"): 3e-5,
}


def load(path):
    return resolve_config(load_config(path))


def read_list(name):
    return [REPO / line.strip() for line in (SEMESTER / name).read_text().splitlines() if line.strip()]


def test_a1_covers_beta_by_arm_by_seed():
    seen = set()
    for path in read_list("a1_runs.txt"):
        cfg = load(path)
        t, tr = cfg["training"], cfg["treatment"]
        arm = "full" if tr["type"] == "full" else tr["lora"]["r"]
        assert t["learning_rate"] == ABLATION_LR.get((arm, t["beta"]))
        assert t["stop_fraction"] == 1.0 and t["n_early_checkpoints"] == 3
        if arm != "full":
            assert tr["lora"]["target_modules"] == "all-linear"
        seen.add((arm, t["beta"], t["seed"]))
    assert seen == {(a, b, s) for a in ("full", 64, 4) for b in (0.05, 0.5) for s in (0, 1, 2)}
    assert set(read_list("a1_runs.txt")) == set((SEMESTER / "a1_beta").glob("*.yaml"))


def test_a2_covers_placement_by_seed():
    seen = set()
    for path in read_list("a2_runs.txt"):
        cfg = load(path)
        t, lora = cfg["training"], cfg["treatment"]["lora"]
        assert lora["r"] == 16 and lora["alpha"] == 32 and t["beta"] == 0.1
        placement = tuple(sorted(lora["target_modules"]))
        assert t["learning_rate"] == ABLATION_LR.get(placement)
        seen.add((placement, t["seed"]))
    attn, mlp = ("k_proj", "o_proj", "q_proj", "v_proj"), ("down_proj", "gate_proj", "up_proj")
    assert seen == {(m, s) for m in (attn, mlp) for s in (0, 1, 2)}
    assert set(read_list("a2_runs.txt")) == set((SEMESTER / "a2_placement").glob("*.yaml"))


def test_ablation_runs_get_new_readable_ids_and_main_ids_do_not_change():
    a1 = [load(p) for p in read_list("a1_runs.txt")]
    a2 = [load(p) for p in read_list("a2_runs.txt")]
    main = [load(p) for p in (SEMESTER / "main").glob("*.yaml")]
    assert {run_prefix(c).split("_")[0] for c in a2} == {"r16attn", "r16mlp"}
    assert all("_b0.05_" in run_prefix(c) or "_b0.5_" in run_prefix(c) for c in a1)
    assert run_prefix(load(SEMESTER / "main" / "r16_s0.yaml")) == "r16_b0.1_s0"
    names = [run_dir_for(c).name for c in a1 + a2 + main]
    assert len(names) == len(set(names)) == 18 + 6 + 15


def test_ablation_run_list_is_a1_then_a2():
    assert read_list("ablation_runs.txt") == read_list("a1_runs.txt") + read_list("a2_runs.txt")
