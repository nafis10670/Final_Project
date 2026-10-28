"""Tests for the embedding-based diversity metrics on hand-built embeddings."""

import numpy as np
import pytest

from loradiv.diversity import (METRICS, across_input, compute_metric, distinct1, distinct2, ead, ead_single_n,
                               kirk_words, mean_pairwise_cosine_distance, quality_conditioned, vendi_score)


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


# ---------------------------------------------------------------- lexical metrics

def test_kirk_words_with_newline_fix():
    assert kirk_words("The end.\nStart  again.") == ["The", "end", "Start", "again"]
    assert kirk_words("") == []


def test_distinct_n_toy_strings():
    texts = ["a b a", "a b c"]
    # unigrams: a b a a b c -> 3 unique / 6 total; bigrams: (a b)(b a)(a b)(b c) -> 3 unique / 4 total
    assert distinct1(texts) == pytest.approx(3 / 6)
    assert distinct2(texts) == pytest.approx(3 / 4)
    assert np.isnan(distinct2(["a", "b"]))  # no bigrams at all


def test_ngrams_do_not_cross_samples():
    # "x y" + "z" pooled must not produce the bigram (y z).
    assert distinct2(["x y", "z w"]) == pytest.approx(2 / 2)


def test_ead_formula_and_limits():
    texts = ["a b c d"]
    v = 50257
    expected = 4 / (v * (1 - ((v - 1) / v) ** 4))
    assert ead_single_n(texts, 1) == pytest.approx(expected)
    # For C much smaller than V, EAD is about distinct-n.
    assert ead_single_n(texts, 1) == pytest.approx(1.0, rel=1e-3)
    assert ead_single_n(["a"], 2) == 0.0


def test_ead_lower_for_repetitive_samples():
    varied = ["the cat sat on the mat", "a dog ran in the park", "birds sing at dawn"]
    repeated = ["the cat sat on the mat"] * 3
    assert ead(varied) > ead(repeated)


def test_compute_metric_dispatch():
    assert compute_metric("distinct1_v1", texts=["a b"]) == 1.0
    assert compute_metric("vendi_v1", embeddings=np.eye(3)) == pytest.approx(3.0)


def test_across_input():
    # 3 prompts x 2 samples. Sample 0 is identical across prompts, sample 1 is fully distinct.
    emb = np.zeros((3, 2, 3))
    emb[:, 0, 0] = 1.0
    emb[:, 1, :] = np.eye(3)
    assert across_input("vendi_v1", emb_by_prompt=emb) == pytest.approx((1.0 + 3.0) / 2)
    texts = [["same", "a"], ["same", "b"], ["same", "c"]]
    assert across_input("distinct1_v1", texts_by_prompt=texts) == pytest.approx((1 / 3 + 1.0) / 2)


def test_quality_conditioned():
    texts = ["a", "b", "c", "a"]
    rewards = [1.0, 0.0, 2.0, 3.0]
    # tau = 1.0 keeps "a", "c", "a" -> distinct-1 = 2/3
    assert quality_conditioned("distinct1_v1", rewards, 1.0, texts=texts) == pytest.approx(2 / 3)
    assert np.isnan(quality_conditioned("distinct1_v1", rewards, 2.5, texts=texts))  # only 1 passes
