"""Tests for the embedding-based diversity metrics on hand-built embeddings."""

import numpy as np
import pytest

from loradiv.diversity import METRICS, mean_pairwise_cosine_distance, vendi_score


def test_registry_ids():
    assert METRICS["cosine_distance_v1"]["fn"] is mean_pairwise_cosine_distance
    assert METRICS["vendi_v1"]["fn"] is vendi_score


def test_identical_samples():
    e = np.tile([[1.0, 2.0, 3.0]], (16, 1))
    assert mean_pairwise_cosine_distance(e) == pytest.approx(0.0, abs=1e-12)
    assert vendi_score(e) == pytest.approx(1.0)


def test_orthogonal_samples():
    e = np.eye(16)
    assert mean_pairwise_cosine_distance(e) == pytest.approx(1.0)
    assert vendi_score(e) == pytest.approx(16.0)


def test_two_equal_clusters_give_vendi_two():
    # 8 copies of one direction and 8 of an orthogonal one: the effective number of distinct samples is 2.
    e = np.vstack([np.tile([[1.0, 0.0]], (8, 1)), np.tile([[0.0, 1.0]], (8, 1))])
    assert vendi_score(e) == pytest.approx(2.0)


def test_scale_invariance():
    rng = np.random.default_rng(0)
    e = rng.normal(size=(16, 8))
    scaled = e * rng.uniform(0.1, 10.0, size=(16, 1))
    assert mean_pairwise_cosine_distance(scaled) == pytest.approx(mean_pairwise_cosine_distance(e))
    assert vendi_score(scaled) == pytest.approx(vendi_score(e))


def test_permutation_invariance():
    rng = np.random.default_rng(1)
    e = rng.normal(size=(16, 8))
    perm = rng.permutation(16)
    assert mean_pairwise_cosine_distance(e[perm]) == pytest.approx(mean_pairwise_cosine_distance(e))
    assert vendi_score(e[perm]) == pytest.approx(vendi_score(e))


def test_vendi_bounds_on_random_embeddings():
    rng = np.random.default_rng(2)
    for _ in range(20):
        e = rng.normal(size=(16, 32))
        assert 1.0 - 1e-9 <= vendi_score(e) <= 16.0 + 1e-9


def test_small_inputs():
    assert np.isnan(mean_pairwise_cosine_distance(np.ones((1, 3))))
    assert vendi_score(np.ones((1, 3))) == pytest.approx(1.0)


def test_zero_embedding_raises():
    with pytest.raises(ValueError):
        vendi_score(np.zeros((2, 3)))
