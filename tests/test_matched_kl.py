"""Tests for matched-KL interpolation, the bootstrap comparison, the verdict, and the delta guard (synthetic data)."""

import json
import math

import numpy as np
import pandas as pd
import pytest
import yaml

from loradiv.analysis.matched_kl import (METRICS, arm_curve, check_arm_label, checkpoint_steps, compare,
                                         interpolate_first_crossing, load_run, report_markdown, run_analysis,
                                         shared_grid, verdict)


def test_interpolation_on_a_monotone_curve():
    out = interpolate_first_crossing([0, 2, 4], [1.0, 0.8, 0.4], [0, 1, 3, 4])
    assert np.allclose(out, [1.0, 0.9, 0.6, 0.4])


def test_no_extrapolation_beyond_reach():
    out = interpolate_first_crossing([0, 2], [1.0, 0.8], [1, 2, 2.5])
    assert np.allclose(out[:2], [0.9, 0.8]) and math.isnan(out[2])


def test_first_crossing_wins_when_kl_goes_back_down():
    # KL path 0 -> 4 -> 2 -> 6: the value 3 is crossed on segments 1, 2 and 3; segment 1 is used.
    # The value 5 is crossed only on segment 3 (2 -> 6): t = 0.75, so 0.5 + 0.75 * (0.2 - 0.5) = 0.275.
    out = interpolate_first_crossing([0, 4, 2, 6], [1.0, 0.6, 0.5, 0.2], [3, 5])
    assert np.allclose(out, [0.7, 0.275])


def test_an_early_dip_below_zero_keeps_step_zero_at_grid_zero():
    out = interpolate_first_crossing([0, -0.02, 1], [0.4, 0.39, 0.3], [0.0])
    assert np.allclose(out, [0.4])


def make_run(kl_means, metric_means, n_prompts=30, noise=0.0, seed=0):
    """Synthetic run: per-prompt values around the given step means (step 0 first)."""
    rng = np.random.default_rng(seed)
    shape = (len(kl_means), n_prompts)
    kl = np.asarray(kl_means, float)[:, None] + noise * rng.normal(size=shape)
    kl[0] = 0.0
    y = np.asarray(metric_means, float)[:, None] + noise * rng.normal(size=shape)
    return {"kl": kl, "cosine_distance_v1": y}


def test_shared_grid_stops_at_the_smallest_reach():
    runs = [make_run([0, 3, 6], [0.4, 0.35, 0.3]), make_run([0, 2, 4], [0.4, 0.35, 0.3])]
    grid = shared_grid(runs, "kl", 5)
    assert np.isclose(grid[0], 0.0) and np.isclose(grid[-1], 4.0)


def test_arm_curve_is_the_seed_mean():
    runs = [make_run([0, 4], [0.4, 0.2]), make_run([0, 4], [0.4, 0.3])]
    assert np.allclose(arm_curve(runs, "kl", "cosine_distance_v1", [0, 2, 4]), [0.4, 0.325, 0.25])


def test_identical_arms_give_zero_difference_and_a_known_shift_is_recovered():
    ref = [make_run([0, 2, 5, 7], [0.40, 0.35, 0.32, 0.30], noise=0.01, seed=s) for s in range(3)]
    same = [make_run([0, 2, 5, 7], [0.40, 0.35, 0.32, 0.30], noise=0.01, seed=s) for s in range(3)]
    s, _ = compare(same, ref, "kl", "cosine_distance_v1", 20, 300, 0, 0.90)
    assert abs(s["D"]) < 1e-12 and s["lo"] < 0 < s["hi"]
    # Higher diversity by 0.02 at every checkpoint after step 0: D is 0.02 times the share of the grid above 0.
    shifted = [make_run([0, 2, 5, 7], [0.40, 0.37, 0.34, 0.32], noise=0.01, seed=s) for s in range(3)]
    s, curves = compare(shifted, ref, "kl", "cosine_distance_v1", 20, 300, 0, 0.90)
    assert np.isclose(curves["diff"].iloc[-1], 0.02, atol=1e-9) and 0.015 < s["D"] < 0.02
    assert s["lo"] < s["D"] < s["hi"]


def test_shared_prompt_draws_cancel_prompt_noise_that_both_arms_share():
    # Both arms have the same per-prompt values plus a tiny run-level noise: a shared draw keeps the pairing,
    # so its interval is much narrower than with a new draw per seed.
    rng = np.random.default_rng(3)
    prompt_effect = rng.normal(scale=0.05, size=40)

    def run(seed):
        r = make_run([0, 2, 5, 7], [0.40, 0.35, 0.32, 0.30], n_prompts=40, noise=0.001, seed=seed)
        r["cosine_distance_v1"] = r["cosine_distance_v1"] + prompt_effect
        return r

    arm, ref = [run(s) for s in range(3)], [run(s) for s in range(3, 6)]
    per_seed, _ = compare(arm, ref, "kl", "cosine_distance_v1", 20, 400, 0, 0.90, "per_seed")
    shared, _ = compare(arm, ref, "kl", "cosine_distance_v1", 20, 400, 0, 0.90, "shared")
    assert shared["se"] < per_seed["se"] / 3


def test_verdict_rule():
    assert verdict(-0.01, 0.02, 0.025).startswith("H0")
    assert verdict(0.03, 0.05, 0.025).startswith("H1")
    assert verdict(-0.05, -0.03, 0.025).startswith("H1")
    assert verdict(0.001, 0.029, 0.025) == "inconclusive"


def test_lora_runs_are_refused_until_delta_is_set():
    lora = {"treatment": {"type": "lora", "lora": {"r": 4}}}
    with pytest.raises(SystemExit):
        check_arm_label("r4", lora, None)
    check_arm_label("r4", lora, 0.025)
    check_arm_label("full", {"treatment": {"type": "full"}}, None)
    with pytest.raises(SystemExit):
        check_arm_label("r16", lora, 0.025)


def test_arm_labels_check_rank_placement_and_beta():
    def lora(r, modules="all-linear", beta=0.1):
        return {"treatment": {"type": "lora", "lora": {"r": r, "target_modules": modules}}, "training": {"beta": beta}}
    attn, mlp = ["q_proj", "k_proj", "v_proj", "o_proj"], ["gate_proj", "up_proj", "down_proj"]
    check_arm_label("r16attn", lora(16, attn), 0.015)
    check_arm_label("r16mlp", lora(16, mlp), 0.015)
    check_arm_label("r4_b0.05", lora(4, beta=0.05), 0.015)
    check_arm_label("full_b0.5", {"treatment": {"type": "full"}, "training": {"beta": 0.5}}, 0.015)
    for label, cfg in [("r1", lora(16)), ("r16", lora(1)), ("r16", lora(16, attn)), ("r16attn", lora(16, mlp)),
                       ("r4_b0.5", lora(4, beta=0.05)),
                       ("full_b0.1", {"treatment": {"type": "full"}, "training": {"beta": 0.5}})]:
        with pytest.raises(SystemExit):
            check_arm_label(label, cfg, 0.015)


STANDARD = [13, 26, 52, 104, 209, 313, 417, 522, 626]
DENSE = [13, 26, 39, 52, 65, 78, 91, 104, 209, 313, 417, 522, 626]


def write_run(folder, save_steps, extra=None, n_prompts=5):
    """A run directory whose every metric equals its checkpoint step, so a loaded row shows which step it is."""
    training = {"n_checkpoints": 6, "n_early_checkpoints": 3, "stop_fraction": 1.0}
    if extra is not None:
        training["extra_checkpoints"] = extra
    folder.mkdir()
    (folder / "config.yaml").write_text(yaml.safe_dump({"training": training, "treatment": {"type": "full"}}))
    (folder / "planned_steps.json").write_text(json.dumps({"max_steps": 626, "save_steps": save_steps}))
    for step in save_steps:
        (folder / "eval" / f"step_{step}").mkdir(parents=True)
        prompt_table(step, n_prompts).to_parquet(folder / "eval" / f"step_{step}" / "metrics_per_prompt.parquet")
    return folder


def prompt_table(value, n_prompts=5):
    columns = {c: float(value) for c in ["kl", "win_rate"] + METRICS}
    return pd.DataFrame({"prompt_id": [f"p{i}" for i in range(n_prompts)], **columns})


def test_checkpoints_default_to_the_standard_nine(tmp_path):
    dense = write_run(tmp_path / "dense", DENSE, extra=[39, 65, 78, 91])
    assert checkpoint_steps(dense) == STANDARD                      # P65: the primary test
    assert checkpoint_steps(dense, "all") == DENSE
    plain = write_run(tmp_path / "plain", STANDARD)                 # earlier runs have no extra_checkpoints key
    assert checkpoint_steps(plain) == checkpoint_steps(plain, "all") == STANDARD
    with pytest.raises(ValueError):
        checkpoint_steps(dense, "every")


def test_an_extra_step_that_is_also_standard_is_kept(tmp_path):
    run = write_run(tmp_path / "overlap", sorted(set(STANDARD) | {39}), extra=[39, 52])
    assert checkpoint_steps(run) == STANDARD


def test_a_missing_standard_checkpoint_is_an_error(tmp_path):
    run = write_run(tmp_path / "missing", [s for s in DENSE if s != 104], extra=[39, 65, 78, 91])
    with pytest.raises(ValueError, match="104"):
        checkpoint_steps(run)


def test_load_run_reads_only_the_chosen_steps(tmp_path):
    run = write_run(tmp_path / "dense", DENSE, extra=[39, 65, 78, 91])
    ref = prompt_table(0).set_index("prompt_id")
    for choice, steps in ((None, STANDARD), ("all", DENSE)):
        loaded = load_run(run, ref) if choice is None else load_run(run, ref, checkpoints=choice)
        assert loaded["steps"] == [0] + steps
        assert list(loaded["kl"].mean(axis=1)) == [0] + steps       # the rows really come from those checkpoints


def test_all_checkpoints_verdict_is_labelled_robustness(tmp_path):
    for name in ("a", "b"):
        write_run(tmp_path / name, DENSE, extra=[39, 65, 78, 91])
    (tmp_path / "ref").mkdir()
    prompt_table(0).to_parquet(tmp_path / "ref" / "metrics_per_prompt.parquet")
    (tmp_path / "arms.txt").write_text("full a\nfull_b0.1 b\n")
    for name in ("a", "b"):                                          # check_arm_label reads beta
        cfg = yaml.safe_load((tmp_path / name / "config.yaml").read_text())
        cfg["training"]["beta"] = 0.1
        (tmp_path / name / "config.yaml").write_text(yaml.safe_dump(cfg))
    settings = {"delta": 0.02, "reference_arm": "full", "primary_metric": "cosine_distance_v1", "grid_points": 5,
                "bootstrap": {"n_resamples": 20, "seed": 0}, "interval_level": 0.9, "prompt_resampling": "shared"}
    primary = {}
    for choice in ("standard", "all"):
        summary, _, curves = run_analysis(tmp_path, tmp_path / "arms.txt", tmp_path / "ref", settings | {"checkpoints": choice})
        row = summary[(summary["axis"] == "kl") & (summary["metric"] == "cosine_distance_v1")].iloc[0]
        primary[choice] = row["verdict"]
        assert sorted(set(curves["step"])) == [0] + (STANDARD if choice == "standard" else DENSE)
        assert ("Robustness check" in report_markdown(summary, settings | {"checkpoints": choice})) == (choice == "all")
    assert primary["standard"] == "H0 supported (equivalent)"
    assert primary["all"] == "robustness, all checkpoints: H0 supported (equivalent)"
