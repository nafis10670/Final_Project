"""Tests for the equal-step comparison (synthetic data)."""

import numpy as np
import pytest

from loradiv.analysis.equal_step import add_step_axis, compare_steps

STEPS = [0, 10, 20, 30]


def make_run(kl_means, metric_means, run_id, n_prompts=20, noise=0.0, seed=0):
    """Synthetic run with per-prompt values around the given step means (step 0 first)."""
    rng = np.random.default_rng(seed)
    shape = (len(STEPS), n_prompts)
    run = {"run_id": run_id, "steps": list(STEPS)}
    for name, means in (("kl", kl_means), ("cosine_distance_v1", metric_means)):
        run[name] = np.asarray(means, float)[:, None] + noise * rng.normal(size=shape)
    return run


def test_step_axis_repeats_the_checkpoint_steps():
    run = make_run([0, 1, 2, 3], [0.4, 0.38, 0.36, 0.34], "a")
    add_step_axis([("c", {"arm": [run]}, "arm", "folder")])
    assert run["step"].shape == (4, 20) and np.all(run["step"][:, 0] == STEPS) and np.all(run["step"][2] == 20)


def test_runs_with_different_steps_are_refused():
    a = make_run([0, 1, 2, 3], [0.4, 0.38, 0.36, 0.34], "a")
    b = make_run([0, 1, 2, 3], [0.4, 0.38, 0.36, 0.34], "b")
    b["steps"] = [0, 10, 20, 40]
    with pytest.raises(AssertionError):
        add_step_axis([("c", {"arm": [a], "ref": [b]}, "ref", "folder")])


def test_final_and_mean_over_steps_without_noise():
    # Arm minus reference: 0 at step 0, then 0.01, 0.02, 0.03. Final = 0.03; mean over steps 10 to 30 = 0.02.
    arm = [make_run([0, 1, 2, 3], [0.40, 0.39, 0.38, 0.37], f"a{i}") for i in range(3)]
    ref = [make_run([0, 1, 2, 3], [0.40, 0.38, 0.36, 0.34], f"r{i}") for i in range(3)]
    add_step_axis([("c", {"arm": arm, "ref": ref}, "ref", "folder")])
    summaries, curves = compare_steps(arm, ref, "cosine_distance_v1", n_resamples=50, seed=0, level=0.9)
    s = {x["stat"]: x for x in summaries}
    assert np.allclose(curves["diff"], [0, 0.01, 0.02, 0.03])
    assert np.isclose(s["final"]["D_step"], 0.03) and np.isclose(s["mean_over_steps"]["D_step"], 0.02)
    # No noise and identical seeds: every resample gives the same value, so the interval has zero width.
    assert np.isclose(s["final"]["lo"], 0.03) and np.isclose(s["final"]["hi"], 0.03)


def test_interval_covers_the_true_difference_with_noise():
    arm = [make_run([0, 1, 2, 3], [0.40, 0.39, 0.38, 0.37], f"a{i}", noise=0.02, seed=i) for i in range(3)]
    ref = [make_run([0, 1, 2, 3], [0.40, 0.38, 0.36, 0.34], f"r{i}", noise=0.02, seed=10 + i) for i in range(3)]
    add_step_axis([("c", {"arm": arm, "ref": ref}, "ref", "folder")])
    summaries, _ = compare_steps(arm, ref, "cosine_distance_v1", n_resamples=300, seed=0, level=0.9)
    final = next(x for x in summaries if x["stat"] == "final")
    assert final["lo"] < 0.03 < final["hi"] and final["se"] > 0
