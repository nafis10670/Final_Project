"""Per-prompt diversity metrics (CLAUDE.md Section 5.4).

Each metric takes the samples of ONE prompt and returns one number. Averaging over prompts happens elsewhere.

Metrics live in a small registry keyed by `<name>_v<version>`. If a metric's definition ever has to
change, register a new version and leave the old one untouched, so semester results stay reproducible.
"""

import numpy as np

# metric id -> {"fn": function, "input": "embeddings" or "texts"}
METRICS = {}


def register(name, version, input_kind):
    """Decorator that adds a metric function to METRICS under the id `<name>_v<version>`."""
    def decorator(fn):
        metric_id = f"{name}_v{version}"
        if metric_id in METRICS:
            raise ValueError(f"metric {metric_id} is already registered")
        METRICS[metric_id] = {"fn": fn, "input": input_kind}
        return fn
    return decorator


def _unit_rows(embeddings):
    """Return the embeddings as float64 with each row scaled to unit length."""
    e = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(e, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("zero-length embedding")
    return e / norms


@register("cosine_distance", version=1, input_kind="embeddings")
def mean_pairwise_cosine_distance(embeddings):
    """Mean of 1 - cos(e_i, e_j) over all pairs i < j. Returns NaN for fewer than 2 samples."""
    e = _unit_rows(embeddings)
    n = e.shape[0]
    if n < 2:
        return float("nan")
    sim = e @ e.T
    upper = np.triu_indices(n, k=1)
    return float(np.mean(1.0 - sim[upper]))


@register("vendi", version=1, input_kind="embeddings")
def vendi_score(embeddings):
    """Vendi score with a cosine kernel (Friedman and Dieng 2023).

    K_ij = cos(e_i, e_j); lambda = eigenvalues of K / n;  Vendi = exp(-sum lambda_i * log lambda_i).
    Ranges from 1 (all samples identical) to n (all samples mutually orthogonal).
    """
    e = _unit_rows(embeddings)
    n = e.shape[0]
    if n == 0:
        return float("nan")
    k = (e @ e.T) / n
    eigvals = np.linalg.eigvalsh(k)
    # K is positive semidefinite, so negative eigenvalues are floating-point noise. 0 * log 0 is taken as 0.
    eigvals = eigvals[eigvals > 1e-12]
    entropy = -np.sum(eigvals * np.log(eigvals))
    return float(np.exp(entropy))
