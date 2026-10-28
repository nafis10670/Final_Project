"""Tests for reward scoring, win rate, and pass rate."""

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForSequenceClassification

from loradiv.reward import pass_rate, pass_threshold, score_token_ids, win_rate


def tiny_reward_model():
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                         num_labels=1, pad_token_id=0)
    return LlamaForSequenceClassification(config).eval()


def test_score_matches_model_logits_and_ignores_padding():
    model = tiny_reward_model()
    seqs = [[1, 2, 3, 4], [5, 6], [7, 8, 9]]
    batched = score_token_ids(model, seqs, pad_id=0, batch_size=3)
    for s, r in zip(seqs, batched):
        with torch.no_grad():
            ref = model(input_ids=torch.tensor([s])).logits[0, 0].item()
        assert r == pytest.approx(ref, abs=1e-5)
    single = score_token_ids(model, seqs, pad_id=0, batch_size=1)
    np.testing.assert_allclose(batched, single, atol=1e-5)


def test_win_rate_step0_is_half():
    # Step 0: the policy samples are the reference samples, so the win rate is exactly 0.5.
    r = np.array([1.0, 2.0, 3.0, 3.0])
    wr, tie = win_rate(r, r)
    assert wr == pytest.approx(0.5)
    assert tie == pytest.approx(6 / 16)  # 4 diagonal pairs + 2 pairs between the two 3.0s


def test_win_rate_values():
    assert win_rate([2.0, 2.0], [1.0, 1.0])[0] == 1.0
    assert win_rate([0.0], [1.0])[0] == 0.0
    assert win_rate([1.0], [1.0], tie_value=0.5) == (0.5, 1.0)
    assert win_rate([1.0, 3.0], [2.0])[0] == pytest.approx(0.5)


def test_pass_threshold_and_rate():
    ref = [1.0, 2.0, 3.0, 4.0]
    tau = pass_threshold(ref)
    assert tau == 2.5
    assert pass_rate(ref, tau) == 0.5
    assert pass_rate([2.5, 0.0], tau) == 0.5   # reward equal to tau passes
