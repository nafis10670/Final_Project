"""Simple bootstrap helpers. The hierarchical bootstrap for the main analysis lives in loradiv/analysis/."""

import numpy as np


def bootstrap_mean_se(values, n_resamples=1000, seed=0):
    """Bootstrap standard error of the mean, resampling `values` (for example, per-prompt KL) with replacement."""
    values = np.asarray(values, dtype=np.float64)
    if values.size < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_resamples, values.size))
    means = values[idx].mean(axis=1)
    return float(means.std(ddof=1))
