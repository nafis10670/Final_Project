"""Tests for the B2 run-level curve (synthetic data)."""

import numpy as np

from loradiv.analysis.metrics_report import across_curve


def test_across_curve_interpolates_each_run_then_averages_seeds():
    runs = [{"kl": np.array([[0.0, 0.0], [2.0, 2.0], [4.0, 4.0]]), "across_cosine_distance_v1": np.array([[0.9], [0.8], [0.6]])},
            {"kl": np.array([[0.0, 0.0], [4.0, 4.0], [8.0, 8.0]]), "across_cosine_distance_v1": np.array([[0.9], [0.7], [0.5]])}]
    out = across_curve(runs, "across_cosine_distance_v1", np.array([0.0, 2.0, 4.0]), [0, 1])
    assert np.allclose(out, [0.9, (0.8 + 0.8) / 2, (0.6 + 0.7) / 2])
