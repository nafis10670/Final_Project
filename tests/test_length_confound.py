"""Tests for the length-confound helpers (synthetic data)."""

import numpy as np

from loradiv.analysis.length_confound import spearman, within_prompt_slope


def test_spearman_is_rank_based_and_skips_nan():
    a = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    assert np.isclose(spearman(a, a ** 3), 1.0)            # monotone, not linear: still 1
    assert np.isclose(spearman(a, -a), -1.0)


def test_within_prompt_slope_recovers_known_coefficients():
    # diversity = prompt effect + 0.01 per 100 tokens - 0.002 per nat; prompt effects differ per run and prompt.
    rng = np.random.default_rng(0)
    runs = []
    for _ in range(3):
        length = rng.uniform(200, 600, size=(9, 50))
        kl = rng.uniform(0, 10, size=(9, 50))
        y = rng.normal(size=(1, 50)) + 0.01 * length / 100 - 0.002 * kl
        runs.append({"cosine_distance_v1": y, "mean_n_tokens": length, "kl": kl})
    b_len, b_kl, _ = within_prompt_slope(runs, "cosine_distance_v1")
    assert np.isclose(b_len, 0.01) and np.isclose(b_kl, -0.002)
    # a prompt subset (with repeats) gives the same exact coefficients on noise-free data
    b_len, b_kl, _ = within_prompt_slope(runs, "cosine_distance_v1", np.array([0, 0, 3, 7, 7, 9]))
    assert np.isclose(b_len, 0.01) and np.isclose(b_kl, -0.002)
