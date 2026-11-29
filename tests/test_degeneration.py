"""Degeneration flag and cosine_distance_v2 (docs/decisions_paper.md P36, P45) on hand-built inputs."""

import numpy as np
import pandas as pd
import pytest

from loradiv.degeneration import (THRESHOLD, WINDOW, cosine_distance_v2, flag_samples, is_degenerate,
                                  lowest_window_mean, per_prompt_v2, shared_prompts, summary)
from loradiv.diversity import mean_pairwise_cosine_distance


def test_lowest_window_mean_finds_the_bad_stretch():
    t = np.full(100, -1.0)
    t[60:60 + WINDOW] = -8.0
    low, start = lowest_window_mean(t)
    assert low == pytest.approx(-8.0) and start == 60


def test_threshold_is_strict_and_short_responses_are_not_flagged():
    assert not is_degenerate(np.full(WINDOW, THRESHOLD))              # mean equal to the threshold: not below
    assert is_degenerate(np.full(WINDOW, THRESHOLD - 1e-6))
    assert not is_degenerate(np.full(WINDOW - 1, -20.0))              # under 32 tokens: never flagged
    assert lowest_window_mean(np.full(WINDOW - 1, -20.0))[1] == -1


def test_a_few_bad_tokens_inside_a_window_do_not_flag():
    t = np.full(200, -0.5)
    t[::10] = -30.0          # 3 or 4 bad tokens per 32-token window: window mean about -3.9
    assert not is_degenerate(t)


def test_cosine_distance_v2_drops_flagged_rows():
    e = np.vstack([np.eye(4), np.tile([[1.0, 0, 0, 0]], (2, 1))])
    deg = np.array([False] * 4 + [True] * 2)
    assert cosine_distance_v2(e, deg) == pytest.approx(mean_pairwise_cosine_distance(np.eye(4)))
    assert cosine_distance_v2(e, np.zeros(6, bool)) == pytest.approx(mean_pairwise_cosine_distance(e))
    assert np.isnan(cosine_distance_v2(e, np.array([False] + [True] * 5)))


def _lps(rows):
    return pd.DataFrame([{"prompt_id": p, "sample_idx": i, "n_tokens": len(t), "token_logp_policy": t}
                         for p, i, t in rows])


def test_tables_and_summary():
    good, bad = np.full(40, -1.0), np.full(40, -9.0)
    lps = _lps([("a", 0, good), ("a", 1, bad), ("a", 2, good), ("b", 0, good), ("b", 1, good), ("b", 2, np.full(5, -9.0))])
    flags = flag_samples(lps)
    assert flags["degenerate"].tolist() == [False, True, False, False, False, False]
    emb = np.random.default_rng(0).normal(size=(6, 8))
    table = per_prompt_v2(flags, emb).set_index("prompt_id")
    assert table.loc["a", "n_clean"] == 2 and table.loc["b", "n_clean"] == 3
    assert table.loc["a", "cosine_distance_v2"] == pytest.approx(mean_pairwise_cosine_distance(emb[[0, 2]]))
    s = summary(flags)
    assert s["degenerate_rate"] == pytest.approx(1 / 6) and s["n_shorter_than_window"] == 1


def test_shared_prompts_needs_k_clean_at_every_checkpoint():
    step0 = pd.DataFrame({"prompt_id": ["a", "b", "c"], "n_clean": [16, 4, 3]})
    step1 = pd.DataFrame({"prompt_id": ["a", "b", "c"], "n_clean": [5, 3, 16]})
    assert shared_prompts([step0], k=4) == ["a", "b"]
    assert shared_prompts([step0, step1], k=4) == ["a"]
