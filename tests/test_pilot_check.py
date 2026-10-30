"""Tests for the pilot go/no-go rules (pure functions; no run outputs needed)."""

import json
import math

import numpy as np

from loradiv.analysis.pilot_check import accuracy_check, diversity_drop_check, kl_overlap, win_rate_check


def test_accuracy_check_uses_two_binomial_standard_errors():
    # n = 500: SE at 0.55 is about 0.0222, so 0.55 - 2 SE = 0.5055 > 0.5 passes; 0.54 - 2 SE = 0.4954 fails.
    assert accuracy_check(0.55, 500)["pass"]
    assert not accuracy_check(0.54, 500)["pass"]
    assert math.isclose(accuracy_check(0.5, 100)["se"], 0.05)


def test_win_rate_check():
    assert win_rate_check(0.60, 0.02)["pass"]
    assert not win_rate_check(0.53, 0.02)["pass"]


def test_diversity_drop_must_exceed_seed_spread():
    d = diversity_drop_check(0.40, [0.30, 0.32, 0.31], [0.01, 0.01, 0.01])
    assert math.isclose(d["mean_drop"], 0.09) and math.isclose(d["seed_spread"], 0.02) and d["pass"]
    noisy = diversity_drop_check(0.40, [0.30, 0.42, 0.36], [0.01, 0.01, 0.01])   # drop 0.04, spread 0.12
    assert not noisy["pass"]


def test_kl_overlap_takes_the_smallest_reach():
    arms = {"full_s0": "full", "full_s1": "full", "r4_s0": "r4", "r64_s0": "r64"}
    out = kl_overlap({"full_s0": 10.0, "full_s1": 8.0, "r4_s0": 4.0, "r64_s0": 12.0}, arms)
    assert out["arm_reach"] == {"full": 8.0, "r4": 4.0, "r64": 12.0}
    assert out["shared_max_kl"] == 4.0
    assert math.isclose(out["shared_fraction"]["full"], 0.5) and out["shared_fraction"]["r4"] == 1.0


def test_results_are_json_serializable_with_numpy_inputs():
    # Values read with pandas are NumPy floats, and their comparisons give NumPy bools (report job 565036 failed on this).
    out = [accuracy_check(np.float64(0.7), 500), win_rate_check(np.float64(0.55), np.float64(0.01)),
           diversity_drop_check(np.float64(0.4), [np.float64(0.3), np.float64(0.31)], [np.float64(0.01)] * 2),
           kl_overlap({"a": np.float64(3.0), "b": np.float64(5.0)}, {"a": "full", "b": "r4"})]
    json.dumps(out)
