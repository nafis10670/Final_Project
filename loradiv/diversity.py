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


# ---------------------------------------------------------------- lexical metrics (D9, D14)

# Kirk et al. use the GPT-2 vocabulary size as V, even though they count words. We copy it (D14).
EAD_VOCAB_SIZE = 50257
EAD_N_MAX = 5


def kirk_words(text):
    """Split text into words as Kirk et al.'s code does, with our one fix (D14).

    Kirk: remove every ".", remove every newline, split on single spaces, drop empty strings.
    Fix: a newline becomes a space instead of being removed, so words on two lines are not joined.
    """
    return [w for w in text.replace(".", "").replace("\n", " ").split(" ") if w != ""]


def pooled_ngrams(texts, n):
    """All word n-grams of all texts, pooled into one list (n-grams never cross text boundaries)."""
    grams = []
    for text in texts:
        words = kirk_words(text)
        grams.extend(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return grams


def ead_single_n(texts, n, vocab_size=EAD_VOCAB_SIZE):
    """Expectation-adjusted distinct n-grams (Liu et al. 2022): N / (V * (1 - ((V - 1) / V) ** C)).

    N = unique n-grams, C = total n-grams, V = vocab_size. Returns 0.0 when there are no n-grams,
    as Kirk et al.'s code does.
    """
    grams = pooled_ngrams(texts, n)
    total = len(grams)
    if total == 0:
        return 0.0
    expected_unique = vocab_size * (1.0 - ((vocab_size - 1) / vocab_size) ** total)
    return len(set(grams)) / expected_unique


@register("ead", version=1, input_kind="texts")
def ead(texts):
    """EAD averaged over n = 1..5 (plain mean, as in Kirk et al.)."""
    return float(np.mean([ead_single_n(texts, n) for n in range(1, EAD_N_MAX + 1)]))


def distinct_n(texts, n):
    """Unique n-grams / total n-grams over the pooled texts. NaN when there are no n-grams."""
    grams = pooled_ngrams(texts, n)
    if not grams:
        return float("nan")
    return len(set(grams)) / len(grams)


@register("distinct1", version=1, input_kind="texts")
def distinct1(texts):
    """distinct-1 over the pooled texts."""
    return distinct_n(texts, 1)


@register("distinct2", version=1, input_kind="texts")
def distinct2(texts):
    """distinct-2 over the pooled texts."""
    return distinct_n(texts, 2)


# ---------------------------------------------------------------- applying metrics

def compute_metric(metric_id, texts=None, embeddings=None):
    """Run one registered metric on one set of samples, passing texts or embeddings as it needs."""
    entry = METRICS[metric_id]
    return entry["fn"](texts if entry["input"] == "texts" else embeddings)


def across_input(metric_id, texts_by_prompt=None, emb_by_prompt=None):
    """Across-input diversity (D13).

    texts_by_prompt: list over prompts of lists of K texts; emb_by_prompt: array (P, K, d).
    For each sample index k, apply the metric to sample k of every prompt (P responses), then
    average over k.
    """
    n_samples = len(texts_by_prompt[0]) if texts_by_prompt is not None else emb_by_prompt.shape[1]
    values = []
    for k in range(n_samples):
        texts_k = [samples[k] for samples in texts_by_prompt] if texts_by_prompt is not None else None
        emb_k = emb_by_prompt[:, k, :] if emb_by_prompt is not None else None
        values.append(compute_metric(metric_id, texts=texts_k, embeddings=emb_k))
    return float(np.mean(values))


def quality_conditioned(metric_id, rewards, tau, texts=None, embeddings=None):
    """Diversity among samples with reward >= tau (Section 5.4). NaN if fewer than 2 samples pass."""
    passing = np.asarray(rewards) >= tau
    if passing.sum() < 2:
        return float("nan")
    texts_p = [t for t, p in zip(texts, passing) if p] if texts is not None else None
    emb_p = np.asarray(embeddings)[passing] if embeddings is not None else None
    return compute_metric(metric_id, texts=texts_p, embeddings=emb_p)
