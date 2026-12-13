"""Paper-scope 1.5B configs keep the frozen semester protocol (CLAUDE.md Section 8; docs/decisions_paper.md P2).

The 1.5B base config may differ from configs/base.yaml only in the scope, the run tag, the model, and the per-device batch (P4).
Any other difference (data files, sampling, KL, reward model, metrics, training settings) is a protocol
change and must be a logged P decision, with this list updated.
"""

import re
from pathlib import Path

from loradiv.analysis.matched_kl import check_arm_label
from loradiv.train import planned_steps, run_dir_for, run_prefix
from loradiv.utils import load_config, resolve_config

REPO = Path(__file__).resolve().parents[1]
SEMESTER_BASE = REPO / "configs" / "base.yaml"
PAPER_BASE = REPO / "configs" / "paper" / "q1.5b_base.yaml"

ALLOWED_CHANGES = {("scope",), ("run_tag",), ("model", "name"), ("model", "revision"),
                   ("training", "per_device_batch_size")}  # P4: the batch does not change the update (D28)
MISSING = object()


def flatten(d, prefix=()):
    """Nested dict -> {key path tuple: leaf value}."""
    out = {}
    for key, value in d.items():
        if isinstance(value, dict):
            out.update(flatten(value, prefix + (key,)))
        else:
            out[prefix + (key,)] = value
    return out


def test_paper_base_changes_only_scope_tag_and_model():
    semester = flatten(load_config(SEMESTER_BASE))
    paper = flatten(load_config(PAPER_BASE))
    changed = {k for k in semester.keys() | paper.keys() if semester.get(k, MISSING) != paper.get(k, MISSING)}
    assert changed <= ALLOWED_CHANGES, f"protocol keys changed: {sorted(changed - ALLOWED_CHANGES)}"


def test_paper_base_values():
    cfg = load_config(PAPER_BASE)
    assert cfg["scope"] == "paper"
    assert cfg["run_tag"] == "q1.5b"
    assert cfg["training"]["per_device_batch_size"] == 8  # P4
    assert cfg["model"]["name"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert re.fullmatch(r"[0-9a-f]{40}", cfg["model"]["revision"]), "the 1.5B model revision must be pinned"


def test_semester_base_has_no_run_tag():
    # Semester run IDs must not change: configs/base.yaml never gets a run tag.
    assert "run_tag" not in load_config(SEMESTER_BASE)


# ---------------------------------------------------------------- run names and LR tuning (P5)

LR_GRID = {"full": [3e-7, 1e-6, 3e-6], 64: [3e-6, 1e-5, 3e-5], 16: [1e-5, 3e-5, 1e-4],
           4: [3e-5, 1e-4, 3e-4], 1: [3e-5, 1e-4, 3e-4]}  # P5: centered on each arm's D30 winner


def run_list(name):
    return [REPO / line.strip() for line in (REPO / "configs" / name).read_text().splitlines() if line.strip()]


def test_semester_run_ids_are_unchanged_by_run_tag():
    arms = (REPO / "configs" / "semester" / "main_arms.txt").read_text().splitlines()
    recorded = {line.split()[1] for line in arms if line.strip() and not line.startswith("#")}
    current = {run_dir_for(resolve_config(load_config(p))).name
               for p in (REPO / "configs" / "semester" / "main").glob("*.yaml")}
    assert current == recorded and len(recorded) == 15


def test_run_tag_goes_in_front_of_the_prefix():
    cfg = resolve_config(load_config(PAPER_BASE))
    assert run_prefix(cfg) == "q1.5b_r16_b0.1_s0"
    cfg["training"]["stop_fraction"] = 0.25
    assert run_prefix(cfg) == "q1.5b_lrtune_r16_b0.1_s0"


def test_paper_lr_tuning_configs_match_the_grid_and_save_no_checkpoints():
    full, lora = run_list("paper/q1.5b_lr_tuning_full_runs.txt"), run_list("paper/q1.5b_lr_tuning_lora_runs.txt")
    assert set(full + lora) == set((REPO / "configs" / "paper" / "q1.5b_lr_tuning").glob("*.yaml"))
    found, run_ids = {}, set()
    for path in full + lora:
        cfg = resolve_config(load_config(path))
        t, is_full = cfg["training"], cfg["treatment"]["type"] == "full"
        assert is_full == (path in full), path.name
        assert isinstance(t["learning_rate"], float), path.name
        assert t["stop_fraction"] == 0.25 and t["seed"] == 0 and t["per_device_batch_size"] == 8
        assert cfg["scope"] == "paper" and run_prefix(cfg).startswith("q1.5b_lrtune_")
        save, evals, stop = planned_steps(626, t["n_checkpoints"], t["stop_fraction"], t["n_early_checkpoints"])
        assert save == [] and evals == [stop] and stop == 157
        found.setdefault("full" if is_full else cfg["treatment"]["lora"]["r"], []).append(t["learning_rate"])
        run_ids.add(run_dir_for(cfg).name)
    assert {k: sorted(v) for k, v in found.items()} == LR_GRID
    assert len(run_ids) == 15


def test_paper_lr_tuning_extension_configs():
    # P6: D29 rule, one grid step beyond each top-edge winner (full 3e-6, r=1 3e-4)
    paths = run_list("paper/q1.5b_lr_tuning_ext_runs.txt")
    assert set(paths) == set((REPO / "configs" / "paper" / "q1.5b_lr_tuning_ext").glob("*.yaml"))
    found = {}
    for path in paths:
        cfg = resolve_config(load_config(path))
        t = cfg["training"]
        assert isinstance(t["learning_rate"], float), path.name
        assert t["stop_fraction"] == 0.25 and t["n_checkpoints"] == 0 and t["n_early_checkpoints"] == 0
        assert t["per_device_batch_size"] == 8 and cfg["scope"] == "paper"
        assert run_prefix(cfg).startswith("q1.5b_lrtune_")
        found["full" if cfg["treatment"]["type"] == "full" else cfg["treatment"]["lora"]["r"]] = t["learning_rate"]
    assert found == {"full": 1e-5, 1: 1e-3}


FINAL_LR = {"full": 3e-6, "r1": 3e-4, "r4": 1e-4, "r16": 3e-5, "r64": 1e-5}  # P7: D29 rule at 1.5B


def test_paper_main_configs_and_run_lists():
    main_dir = REPO / "configs" / "paper" / "q1.5b_main"
    paths = sorted(main_dir.glob("*.yaml"))
    assert len(paths) == 15
    run_ids = set()
    for path in paths:
        cfg = resolve_config(load_config(path))
        t = cfg["training"]
        arm = run_prefix(cfg).split("_")[1]
        assert run_prefix(cfg).startswith("q1.5b_") and cfg["scope"] == "paper"
        assert path.stem == f"{arm}_s{t['seed']}" and t["learning_rate"] == FINAL_LR[arm]
        assert t["stop_fraction"] == 1.0 and t["n_checkpoints"] == 6 and t["n_early_checkpoints"] == 3
        assert t["beta"] == 0.1 and t["per_device_batch_size"] == 8
        assert planned_steps(626, t["n_checkpoints"], 1.0, t["n_early_checkpoints"])[0] == [13, 26, 52, 104, 209, 313,
                                                                                         417, 522, 626]
        run_ids.add(run_dir_for(cfg).name)
    assert len(run_ids) == 15
    full, lora = run_list("paper/q1.5b_pilot_full_runs.txt"), run_list("paper/q1.5b_pilot_lora_runs.txt")
    pilot, rest = run_list("paper/q1.5b_pilot_runs.txt"), run_list("paper/q1.5b_main_rest_runs.txt")
    assert {p.stem for p in full} == {"full_s0", "full_s1", "full_s2"} and {p.stem for p in lora} == {"r4_s0", "r64_s0"}
    assert set(pilot) == set(full + lora)                # D15
    assert set(pilot + rest) == set(paths) and not set(pilot) & set(rest)
    assert not any(p.stem.startswith("full") for p in rest)   # every full fine-tuning seed is in the pilot


# ---------------------------------------------------------------- ablation LR tuning at 1.5B (P14)

ATTN, MLP = ("k_proj", "o_proj", "q_proj", "v_proj"), ("down_proj", "gate_proj", "up_proj")
ABLATION_LR_GRID = {  # P14: D39 rule, centered on each arm's 1.5B beta-0.1 learning rate (P7)
    ("full", 0.05): [1e-6, 3e-6, 1e-5], ("full", 0.5): [1e-6, 3e-6, 1e-5],
    (64, 0.05): [3e-6, 1e-5, 3e-5], (64, 0.5): [3e-6, 1e-5, 3e-5],
    (4, 0.05): [3e-5, 1e-4, 3e-4], (4, 0.5): [3e-5, 1e-4, 3e-4],
    ("r16", ATTN): [1e-5, 3e-5, 1e-4], ("r16", MLP): [1e-5, 3e-5, 1e-4],
}


def ablation_key(cfg):
    t, tr = cfg["training"], cfg["treatment"]
    if tr["type"] == "full":
        return ("full", t["beta"])
    modules = tr["lora"]["target_modules"]
    if modules == "all-linear":
        return (tr["lora"]["r"], t["beta"])
    assert tr["lora"]["r"] == 16 and t["beta"] == 0.1
    return ("r16", tuple(sorted(modules)))


def test_paper_ablation_lr_tuning_configs_match_the_grid_and_save_no_checkpoints():
    full = run_list("paper/q1.5b_lr_tuning_ablation_full_runs.txt")
    lora = run_list("paper/q1.5b_lr_tuning_ablation_lora_runs.txt")
    assert set(full + lora) == set((REPO / "configs" / "paper" / "q1.5b_lr_tuning_ablation").glob("*.yaml"))
    found, run_ids = {}, set()
    for path in full + lora:
        cfg = resolve_config(load_config(path))
        t = cfg["training"]
        assert (cfg["treatment"]["type"] == "full") == (path in full), path.name
        assert isinstance(t["learning_rate"], float), path.name
        assert t["stop_fraction"] == 0.25 and t["seed"] == 0 and t["per_device_batch_size"] == 8
        assert cfg["scope"] == "paper" and run_prefix(cfg).startswith("q1.5b_lrtune_")
        save, evals, stop = planned_steps(626, t["n_checkpoints"], t["stop_fraction"], t["n_early_checkpoints"])
        assert save == [] and evals == [stop] and stop == 157
        found.setdefault(ablation_key(cfg), []).append(t["learning_rate"])
        run_ids.add(run_dir_for(cfg).name)
    assert {k: sorted(v) for k, v in found.items()} == ABLATION_LR_GRID
    assert len(run_ids) == 24


ABLATION_EXTENSION = {  # P15: D29 edge rule after job K, one grid step beyond each edge winner
    ("full", 0.5): 3e-7, (64, 0.05): 1e-4, (64, 0.5): 1e-6, (4, 0.05): 1e-3, (4, 0.5): 1e-5, ("r16", ATTN): 3e-4,
}


def test_paper_ablation_lr_tuning_extension_configs():
    paths = run_list("paper/q1.5b_lr_tuning_ablation_ext_runs.txt")
    assert set(paths) == set((REPO / "configs" / "paper" / "q1.5b_lr_tuning_ablation_ext").glob("*.yaml"))
    found = {}
    for path in paths:
        cfg = resolve_config(load_config(path))
        t = cfg["training"]
        assert isinstance(t["learning_rate"], float), path.name
        assert t["stop_fraction"] == 0.25 and t["n_checkpoints"] == 0 and t["n_early_checkpoints"] == 0
        assert t["per_device_batch_size"] == 8 and cfg["scope"] == "paper"
        assert run_prefix(cfg).startswith("q1.5b_lrtune_")
        found[ablation_key(cfg)] = t["learning_rate"]
    assert found == ABLATION_EXTENSION


# ---------------------------------------------------------------- A1 and A2 runs at 1.5B (P16)

ABLATION_LR_1P5B = {  # P15 and P16: D29 rule; every edge winner held after the extension (job L, 597198)
    ("full", 0.05): 3e-6, ("full", 0.5): 1e-6, (64, 0.05): 3e-5, (64, 0.5): 3e-6,
    (4, 0.05): 3e-4, (4, 0.5): 3e-5, ("r16", ATTN): 1e-4, ("r16", MLP): 3e-5,
}


def test_paper_ablation_configs_and_run_lists():
    a1, a2 = run_list("paper/q1.5b_a1_runs.txt"), run_list("paper/q1.5b_a2_runs.txt")
    full, lora = run_list("paper/q1.5b_ablation_full_runs.txt"), run_list("paper/q1.5b_ablation_lora_runs.txt")
    assert set(a1) == set((REPO / "configs" / "paper" / "q1.5b_a1_beta").glob("*.yaml"))
    assert set(a2) == set((REPO / "configs" / "paper" / "q1.5b_a2_placement").glob("*.yaml"))
    assert set(full + lora) == set(a1 + a2) and not set(full) & set(lora)
    seen, run_ids = set(), set()
    for path in a1 + a2:
        cfg = resolve_config(load_config(path))
        t, tr = cfg["training"], cfg["treatment"]
        assert (tr["type"] == "full") == (path in full), path.name
        assert t["learning_rate"] == ABLATION_LR_1P5B[ablation_key(cfg)], path.name
        assert t["stop_fraction"] == 1.0 and t["n_checkpoints"] == 6 and t["n_early_checkpoints"] == 3
        assert t["per_device_batch_size"] == 8 and cfg["scope"] == "paper" and run_prefix(cfg).startswith("q1.5b_")
        seen.add(ablation_key(cfg) + (t["seed"],))
        run_ids.add(run_dir_for(cfg).name)
    a1_keys = {(a, b, s) for a in ("full", 64, 4) for b in (0.05, 0.5) for s in (0, 1, 2)}
    a2_keys = {("r16", m, s) for m in (ATTN, MLP) for s in (0, 1, 2)}
    assert seen == a1_keys | a2_keys and len(run_ids) == 24


def test_paper_ablation_arms_files_match_the_configs():
    ids = {}
    for path in run_list("paper/q1.5b_a1_runs.txt") + run_list("paper/q1.5b_a2_runs.txt") + \
            sorted((REPO / "configs" / "paper" / "q1.5b_main").glob("*.yaml")):
        cfg = resolve_config(load_config(path))
        ids[run_dir_for(cfg).name] = cfg
    for name in ("a1_b0.05", "a1_b0.5", "a1_frontier", "a2", "a2_vs_r16"):
        pairs = [line.split() for line in (REPO / "configs" / "paper" / f"q1.5b_{name}_arms.txt").read_text().splitlines()
                 if line.strip() and not line.startswith("#")]
        assert len(pairs) == 9 and len({a for a, _ in pairs}) == 3, name
        for arm, run_id in pairs:
            assert run_id in ids, (name, run_id)
            check_arm_label(arm, ids[run_id], delta=0.0167)


# ---------------------------------------------------------------- Llama-3.2-1B, second family (P28 to P31)

LLAMA_BASE = REPO / "configs" / "paper" / "l1b_base.yaml"
LLAMA_ALLOWED_CHANGES = ALLOWED_CHANGES | {("model", "chat_template_date"), ("model", "pad_token")}  # P28, P29


def test_llama_base_changes_only_scope_tag_model_and_tokenizer_fixes():
    semester = flatten(load_config(SEMESTER_BASE))
    llama = flatten(load_config(LLAMA_BASE))
    changed = {k for k in semester.keys() | llama.keys() if semester.get(k, MISSING) != llama.get(k, MISSING)}
    assert changed <= LLAMA_ALLOWED_CHANGES, f"protocol keys changed: {sorted(changed - LLAMA_ALLOWED_CHANGES)}"


def test_llama_base_values():
    cfg = load_config(LLAMA_BASE)
    assert cfg["scope"] == "paper" and cfg["run_tag"] == "l1b"
    assert cfg["model"]["name"] == "meta-llama/Llama-3.2-1B-Instruct"
    assert cfg["model"]["revision"] == "9213176726f574b556790deb65791e0c5aa438b6"   # P31
    assert cfg["model"]["chat_template_date"] == "26 Jul 2024"   # P28
    assert cfg["model"]["pad_token"] == "<|finetune_right_pad_id|>"   # P29
    assert run_prefix(resolve_config(cfg)) == "l1b_r16_b0.1_s0"


def test_tokenizer_fix_keys_only_in_the_llama_config():
    # Semester and 1.5B run IDs hash the resolved config, so these keys must never enter their configs.
    for path in (SEMESTER_BASE, PAPER_BASE):
        model = load_config(path)["model"]
        assert "chat_template_date" not in model and "pad_token" not in model


# ---------------------------------------------------------------- OLMo-2-1B, candidate second family (P37)

OLMO_BASE = REPO / "configs" / "paper" / "o1b_base.yaml"


def test_olmo_base_changes_only_scope_tag_and_model():
    semester = flatten(load_config(SEMESTER_BASE))
    olmo = flatten(load_config(OLMO_BASE))
    changed = {k for k in semester.keys() | olmo.keys() if semester.get(k, MISSING) != olmo.get(k, MISSING)}
    assert changed <= ALLOWED_CHANGES, f"protocol keys changed: {sorted(changed - ALLOWED_CHANGES)}"


def test_olmo_base_values():
    cfg = load_config(OLMO_BASE)
    assert cfg["scope"] == "paper" and cfg["run_tag"] == "o1b"
    assert cfg["model"]["name"] == "allenai/OLMo-2-0425-1B-Instruct"
    assert cfg["model"]["revision"] == "48d788eca847d4d7548f375ad03d3c9312f6139e"
    assert run_prefix(resolve_config(cfg)) == "o1b_r16_b0.1_s0"


OLMO_SFT_BASE = REPO / "configs" / "paper" / "o1bsft_base.yaml"


def test_olmo_sft_base_changes_only_scope_tag_and_model():
    semester = flatten(load_config(SEMESTER_BASE))
    olmo = flatten(load_config(OLMO_SFT_BASE))
    changed = {k for k in semester.keys() | olmo.keys() if semester.get(k, MISSING) != olmo.get(k, MISSING)}
    assert changed <= ALLOWED_CHANGES, f"protocol keys changed: {sorted(changed - ALLOWED_CHANGES)}"


def test_olmo_sft_base_values():
    cfg = load_config(OLMO_SFT_BASE)
    assert cfg["scope"] == "paper" and cfg["run_tag"] == "o1bsft"
    assert cfg["model"]["name"] == "allenai/OLMo-2-0425-1B-SFT"
    assert cfg["model"]["revision"] == "0d85a3d037876ce6ac7d4311d994400fc66ac27f"
    assert run_prefix(resolve_config(cfg)) == "o1bsft_r16_b0.1_s0"


O1BSFT_LR_GRID = {"full": [1e-6, 3e-6, 1e-5], 64: [3e-6, 1e-5, 3e-5], 16: [1e-5, 3e-5, 1e-4],
                  4: [3e-5, 1e-4, 3e-4], 1: [1e-4, 3e-4, 1e-3]}  # P44: centered on each arm's 1.5B winner (P7)


def test_olmo_sft_lr_tuning_configs_match_the_grid_and_save_no_checkpoints():
    full = run_list("paper/o1bsft_lr_tuning_full_runs.txt")
    lora = run_list("paper/o1bsft_lr_tuning_lora_runs.txt")
    assert set(full + lora) == set((REPO / "configs" / "paper" / "o1bsft_lr_tuning").glob("*.yaml"))
    found, run_ids = {}, set()
    for path in full + lora:
        cfg = resolve_config(load_config(path))
        t, is_full = cfg["training"], cfg["treatment"]["type"] == "full"
        assert is_full == (path in full), path.name
        assert isinstance(t["learning_rate"], float), path.name
        assert t["stop_fraction"] == 0.25 and t["seed"] == 0 and t["per_device_batch_size"] == 8   # P43
        assert cfg["model"]["name"] == "allenai/OLMo-2-0425-1B-SFT" and run_prefix(cfg).startswith("o1bsft_lrtune_")
        save, evals, stop = planned_steps(626, t["n_checkpoints"], t["stop_fraction"], t["n_early_checkpoints"])
        assert save == [] and evals == [stop] and stop == 157
        found.setdefault("full" if is_full else cfg["treatment"]["lora"]["r"], []).append(t["learning_rate"])
        run_ids.add(run_dir_for(cfg).name)
    assert {k: sorted(v) for k, v in found.items()} == O1BSFT_LR_GRID
    assert len(run_ids) == 15


def test_olmo_sft_lr_tuning_extension_configs():
    # P46: D29 rule, one grid step below each low-edge winner (full 1e-6, r=1 1e-4)
    paths = run_list("paper/o1bsft_lr_tuning_ext_runs.txt")
    assert set(paths) == set((REPO / "configs" / "paper" / "o1bsft_lr_tuning_ext").glob("*.yaml"))
    found = {}
    for path in paths:
        cfg = resolve_config(load_config(path))
        t = cfg["training"]
        assert isinstance(t["learning_rate"], float), path.name
        assert t["stop_fraction"] == 0.25 and t["n_checkpoints"] == 0 and t["n_early_checkpoints"] == 0
        assert t["per_device_batch_size"] == 8 and cfg["scope"] == "paper"
        assert cfg["model"]["name"] == "allenai/OLMo-2-0425-1B-SFT" and run_prefix(cfg).startswith("o1bsft_lrtune_")
        found["full" if cfg["treatment"]["type"] == "full" else cfg["treatment"]["lora"]["r"]] = t["learning_rate"]
    assert found == {"full": 3e-7, 1: 3e-5}


O1BSFT_FINAL_LR = {"full": 1e-6, "r1": 1e-4, "r4": 1e-4, "r16": 3e-5, "r64": 1e-5}  # P47: D29 rule at OLMo-2-1B-SFT


def test_olmo_sft_main_configs_and_run_lists():
    main_dir = REPO / "configs" / "paper" / "o1bsft_main"
    paths = sorted(main_dir.glob("*.yaml"))
    assert len(paths) == 15
    run_ids = set()
    for path in paths:
        cfg = resolve_config(load_config(path))
        t = cfg["training"]
        arm = run_prefix(cfg).split("_")[1]
        assert run_prefix(cfg).startswith("o1bsft_") and cfg["scope"] == "paper"
        assert cfg["model"]["name"] == "allenai/OLMo-2-0425-1B-SFT"
        assert path.stem == f"{arm}_s{t['seed']}" and t["learning_rate"] == O1BSFT_FINAL_LR[arm]
        assert t["stop_fraction"] == 1.0 and t["n_checkpoints"] == 6 and t["n_early_checkpoints"] == 3
        assert t["beta"] == 0.1 and t["per_device_batch_size"] == 8   # P43
        assert planned_steps(626, t["n_checkpoints"], 1.0, t["n_early_checkpoints"])[0] == [13, 26, 52, 104, 209, 313,
                                                                                         417, 522, 626]
        run_ids.add(run_dir_for(cfg).name)
    assert len(run_ids) == 15
    full, lora = run_list("paper/o1bsft_pilot_full_runs.txt"), run_list("paper/o1bsft_pilot_lora_runs.txt")
    pilot, rest = run_list("paper/o1bsft_pilot_runs.txt"), run_list("paper/o1bsft_main_rest_runs.txt")
    assert {p.stem for p in full} == {"full_s0", "full_s1", "full_s2"} and {p.stem for p in lora} == {"r4_s0", "r64_s0"}
    assert set(pilot) == set(full + lora)                # D15
    assert set(pilot + rest) == set(paths) and not set(pilot) & set(rest)
    assert not any(p.stem.startswith("full") for p in rest)   # every full fine-tuning seed is in the pilot
    arms = [line.split() for line in (REPO / "configs" / "paper" / "o1bsft_main_arms.txt").read_text().splitlines()
            if line and not line.startswith("#")]
    assert {run_id for _, run_id in arms} == run_ids


def test_train_eval_sbatch_picks_the_reference_by_run_tag():
    # P48: the step-0 reference is chosen by run_tag, never hard-coded to one model
    text = (REPO / "slurm" / "paper_train_eval.sbatch").read_text()
    assert "q1.5b)  REF_RUN=/data/nafisazad/lora-div/runs/q1.5b_ref_52b8a2" in text
    assert "o1bsft) REF_RUN=/data/nafisazad/lora-div/runs/o1bsft_ref_0f3782" in text
    assert text.count("REF_EVAL_DIR=") == 1


O7BSFT_BASE = REPO / "configs" / "paper" / "o7bsft_base.yaml"


def test_o7bsft_base_changes_only_scope_tag_and_model():
    semester = flatten(load_config(SEMESTER_BASE))
    olmo7 = flatten(load_config(O7BSFT_BASE))
    changed = {k for k in semester.keys() | olmo7.keys() if semester.get(k, MISSING) != olmo7.get(k, MISSING)}
    assert changed <= ALLOWED_CHANGES, f"protocol keys changed: {sorted(changed - ALLOWED_CHANGES)}"


def test_o7bsft_base_values():
    cfg = load_config(O7BSFT_BASE)
    assert cfg["scope"] == "paper" and cfg["run_tag"] == "o7bsft"
    assert cfg["model"]["name"] == "allenai/OLMo-2-1124-7B-SFT"
    assert cfg["model"]["revision"] == "1de02c0175118a9de5854aec80a1f970e701e928"   # P57
    assert run_prefix(resolve_config(cfg)) == "o7bsft_r16_b0.1_s0"
    assert cfg["training"]["per_device_batch_size"] == 4   # P58


O7BSFT_LORA_LR_GRID = {64: [3e-6, 1e-5, 3e-5], 16: [1e-5, 3e-5, 1e-4], 4: [3e-5, 1e-4, 3e-4],
                       1: [3e-5, 1e-4, 3e-4]}  # P60: centered on each arm's OLMo-2-1B-SFT winner (P47)


def test_o7bsft_lora_lr_tuning_configs_match_the_grid_and_save_no_checkpoints():
    lora = run_list("paper/o7bsft_lr_tuning_lora_runs.txt")
    assert set(lora) == set((REPO / "configs" / "paper" / "o7bsft_lr_tuning").glob("*.yaml"))
    found, run_ids = {}, set()
    for path in lora:
        cfg = resolve_config(load_config(path))
        t = cfg["training"]
        assert cfg["treatment"]["type"] == "lora", path.name
        assert isinstance(t["learning_rate"], float), path.name
        assert t["stop_fraction"] == 0.25 and t["seed"] == 0 and t["per_device_batch_size"] == 4   # P58
        assert "fsdp_gpus" not in t and "save_resume_state" not in t   # one GPU, resumable, as before
        assert cfg["model"]["name"] == "allenai/OLMo-2-1124-7B-SFT" and run_prefix(cfg).startswith("o7bsft_lrtune_")
        save, evals, stop = planned_steps(626, t["n_checkpoints"], t["stop_fraction"], t["n_early_checkpoints"])
        assert save == [] and evals == [stop] and stop == 157
        found.setdefault(cfg["treatment"]["lora"]["r"], []).append(t["learning_rate"])
        run_ids.add(run_dir_for(cfg).name)
    assert {k: sorted(v) for k, v in found.items()} == O7BSFT_LORA_LR_GRID
    assert len(run_ids) == 12


def test_o7bsft_lora_lr_tuning_extension_configs():
    # P61: D29 rule, one factor of about 3 above each top-edge winner (r=16 1e-4, r=1 3e-4)
    paths = run_list("paper/o7bsft_lr_tuning_ext_runs.txt")
    assert set(paths) == set((REPO / "configs" / "paper" / "o7bsft_lr_tuning_ext").glob("*.yaml"))
    found, run_ids = {}, set()
    for path in paths:
        cfg = resolve_config(load_config(path))
        t = cfg["training"]
        assert cfg["treatment"]["type"] == "lora" and isinstance(t["learning_rate"], float), path.name
        assert t["stop_fraction"] == 0.25 and t["n_checkpoints"] == 0 and t["n_early_checkpoints"] == 0
        assert t["per_device_batch_size"] == 4 and t["seed"] == 0 and cfg["scope"] == "paper"
        assert cfg["model"]["name"] == "allenai/OLMo-2-1124-7B-SFT" and run_prefix(cfg).startswith("o7bsft_lrtune_")
        found[cfg["treatment"]["lora"]["r"]] = t["learning_rate"]
        run_ids.add(run_dir_for(cfg).name)
    assert found == {16: 3e-4, 1: 1e-3}
    grid_ids = {run_dir_for(resolve_config(load_config(p))).name for p in run_list("paper/o7bsft_lr_tuning_lora_runs.txt")}
    assert len(run_ids) == 2 and not run_ids & grid_ids   # new run directories, never a P60 one


O7BSFT_FINAL_LR = {"r1": 3e-4, "r4": 1e-4, "r16": 1e-4, "r64": 1e-5}  # P63: D29 rule at OLMo-2-7B-SFT


def test_o7bsft_main_lora_configs_and_run_list():
    main_dir = REPO / "configs" / "paper" / "o7bsft_main"
    paths = sorted(main_dir.glob("r*.yaml"))
    assert len(paths) == 12
    assert set(run_list("paper/o7bsft_main_lora_runs.txt")) == set(paths)
    run_ids = set()
    for path in paths:
        cfg = resolve_config(load_config(path))
        t = cfg["training"]
        arm = run_prefix(cfg).split("_")[1]
        assert run_prefix(cfg).startswith("o7bsft_") and cfg["scope"] == "paper"
        assert cfg["model"]["name"] == "allenai/OLMo-2-1124-7B-SFT" and cfg["treatment"]["type"] == "lora"
        assert path.stem == f"{arm}_s{t['seed']}" and t["learning_rate"] == O7BSFT_FINAL_LR[arm]
        assert t["stop_fraction"] == 1.0 and t["n_checkpoints"] == 6 and t["n_early_checkpoints"] == 3
        assert t["beta"] == 0.1 and t["per_device_batch_size"] == 4   # P58
        assert "fsdp_gpus" not in t and "save_resume_state" not in t   # one GPU, resumable
        standard = planned_steps(626, t["n_checkpoints"], 1.0, t["n_early_checkpoints"])[0]
        assert standard == [13, 26, 52, 104, 209, 313, 417, 522, 626]   # D31: the primary test uses these (P65)
        assert t["extra_checkpoints"] == [39, 65, 78, 91]               # P65: dense early band, robustness only
        assert planned_steps(626, t["n_checkpoints"], 1.0, t["n_early_checkpoints"], t["extra_checkpoints"])[0] == [
            13, 26, 39, 52, 65, 78, 91, 104, 209, 313, 417, 522, 626]
        run_ids.add(run_dir_for(cfg).name)
    assert len(run_ids) == 12 and {s for p in paths for s in [p.stem[-2:]]} == {"s0", "s1", "s2"}


O7BSFT_FULL_LR_GRID = [3e-7, 1e-6, 3e-6]  # P70: centered on the OLMo-2-1B-SFT full winner 1e-6 (P47)


def test_o7bsft_full_lr_tuning_configs_use_fsdp_and_save_no_checkpoints():
    paths = run_list("paper/o7bsft_lr_tuning_full_runs.txt")
    assert set(paths) == set((REPO / "configs" / "paper" / "o7bsft_lr_tuning_full").glob("*.yaml"))
    found, run_ids = [], set()
    for path in paths:
        cfg = resolve_config(load_config(path))
        t = cfg["training"]
        assert cfg["treatment"]["type"] == "full" and isinstance(t["learning_rate"], float), path.name
        assert t["stop_fraction"] == 0.25 and t["seed"] == 0 and t["beta"] == 0.1
        assert t["fsdp_gpus"] == 4 and t["save_resume_state"] is False   # P59
        assert t["per_device_batch_size"] == 2                             # P69
        assert t["effective_batch_size"] // (t["per_device_batch_size"] * t["fsdp_gpus"]) == 4
        assert cfg["model"]["name"] == "allenai/OLMo-2-1124-7B-SFT" and run_prefix(cfg).startswith("o7bsft_lrtune_full")
        save, evals, stop = planned_steps(626, t["n_checkpoints"], t["stop_fraction"], t["n_early_checkpoints"])
        assert save == [] and evals == [stop] and stop == 157
        found.append(t["learning_rate"])
        run_ids.add(run_dir_for(cfg).name)
    assert sorted(found) == O7BSFT_FULL_LR_GRID and len(run_ids) == 3


def test_o7bsft_main_full_configs_and_run_list():
    main_dir = REPO / "configs" / "paper" / "o7bsft_main"
    paths = sorted(main_dir.glob("full_*.yaml"))
    assert len(paths) == 3
    assert run_list("paper/o7bsft_main_full_runs.txt") == paths   # seed order: one seed at a time (P70)
    run_ids = set()
    lora_ids = {run_dir_for(resolve_config(load_config(p))).name for p in main_dir.glob("r*.yaml")}
    for seed, path in enumerate(paths):
        cfg = resolve_config(load_config(path))
        t = cfg["training"]
        assert run_prefix(cfg).startswith("o7bsft_full_") and cfg["scope"] == "paper"
        assert cfg["model"]["name"] == "allenai/OLMo-2-1124-7B-SFT" and cfg["treatment"]["type"] == "full"
        assert path.stem == f"full_s{seed}" and t["seed"] == seed
        assert t["learning_rate"] == 1e-6                                  # P71
        assert t["stop_fraction"] == 1.0 and t["n_checkpoints"] == 6 and t["n_early_checkpoints"] == 3
        assert t["beta"] == 0.1
        assert t["fsdp_gpus"] == 4 and t["save_resume_state"] is False     # P59
        assert t["per_device_batch_size"] == 2                             # P69
        assert t["effective_batch_size"] // (t["per_device_batch_size"] * t["fsdp_gpus"]) == 4
        assert planned_steps(626, t["n_checkpoints"], 1.0, t["n_early_checkpoints"])[0] == [
            13, 26, 52, 104, 209, 313, 417, 522, 626]                      # D31: the primary test uses these (P65)
        assert t["extra_checkpoints"] == [39, 65, 78, 91]                  # P65: same schedule as the 7B LoRA runs
        assert planned_steps(626, t["n_checkpoints"], 1.0, t["n_early_checkpoints"], t["extra_checkpoints"])[0] == [
            13, 26, 39, 52, 65, 78, 91, 104, 209, 313, 417, 522, 626]
        run_ids.add(run_dir_for(cfg).name)
    assert len(run_ids) == 3 and not run_ids & lora_ids
