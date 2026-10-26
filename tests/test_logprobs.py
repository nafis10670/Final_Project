"""Tests for teacher-forced log-probs and the KL estimator, using a tiny random Qwen2 model on CPU."""

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from loradiv.logprobs import kl_table, response_token_logprobs, sequence_logprobs

VOCAB = 64


def tiny_model(seed):
    """A 2-layer random Qwen2 model in float32. Same seed gives identical weights."""
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
    )
    config._attn_implementation = "eager"
    return Qwen2ForCausalLM(config).eval()


# Prompts and responses of different lengths, so batching needs padding.
PROMPTS = [[1, 2, 3], [4, 5], [6, 7, 8, 9, 10], [11]]
RESPONSES = [[12, 13, 14, 2], [15], [16, 17], [18, 19, 20, 21, 22, 23]]


def manual_logprobs(model, prompt, response):
    """Reference implementation: one unpadded sequence, loop over response tokens one by one."""
    ids = torch.tensor([prompt + response])
    with torch.no_grad():
        logp = torch.log_softmax(model(input_ids=ids).logits[0].float(), dim=-1)
    return np.array([logp[len(prompt) + j - 1, tok].item() for j, tok in enumerate(response)])


def test_matches_manual_computation():
    model = tiny_model(0)
    got = response_token_logprobs(model, PROMPTS, RESPONSES, batch_size=1)
    for p, r, g in zip(PROMPTS, RESPONSES, got):
        np.testing.assert_allclose(g, manual_logprobs(model, p, r), atol=1e-5)


def test_one_value_per_response_token():
    model = tiny_model(0)
    got = response_token_logprobs(model, PROMPTS, RESPONSES)
    assert [len(g) for g in got] == [len(r) for r in RESPONSES]


def test_batching_and_padding_do_not_change_results():
    model = tiny_model(0)
    single = response_token_logprobs(model, PROMPTS, RESPONSES, batch_size=1)
    batched = response_token_logprobs(model, PROMPTS, RESPONSES, batch_size=4)
    for s, b in zip(single, batched):
        np.testing.assert_allclose(s, b, atol=1e-5)


def test_prompt_tokens_are_masked_out():
    # Changing the prompt changes the response log-probs, but the count still equals the response length.
    model = tiny_model(0)
    a = response_token_logprobs(model, [[1, 2, 3]], [[12, 13]])[0]
    b = response_token_logprobs(model, [[1, 2, 3, 4, 5, 6]], [[12, 13]])[0]
    assert len(a) == len(b) == 2


def test_empty_prompt_raises():
    with pytest.raises(ValueError):
        response_token_logprobs(tiny_model(0), [[]], [[1, 2]])


def test_kl_is_zero_when_policy_equals_reference():
    # Step 0: the policy is the reference, so every log-ratio is exactly 0.
    policy, ref = tiny_model(0), tiny_model(0)
    lp_pol = sequence_logprobs(response_token_logprobs(policy, PROMPTS, RESPONSES))
    lp_ref = sequence_logprobs(response_token_logprobs(ref, PROMPTS, RESPONSES))
    table = kl_table(["a", "a", "b", "b"], lp_pol, lp_ref, [len(r) for r in RESPONSES])
    np.testing.assert_allclose(table["kl"], 0.0, atol=1e-6)


def test_kl_is_nonzero_for_different_models():
    policy, ref = tiny_model(0), tiny_model(1)
    lp_pol = sequence_logprobs(response_token_logprobs(policy, PROMPTS, RESPONSES))
    lp_ref = sequence_logprobs(response_token_logprobs(ref, PROMPTS, RESPONSES))
    table = kl_table(["a", "a", "b", "b"], lp_pol, lp_ref, [len(r) for r in RESPONSES])
    assert np.all(np.abs(table["kl"]) > 1e-4)


def test_kl_table_arithmetic():
    # Prompt "a": log-ratios 1 and 3, lengths 2 and 2 -> kl 2.0, kl_per_token 4/4 = 1.0
    # Prompt "b": log-ratio -1, length 4 -> kl -1.0 (negative values are kept), kl_per_token -0.25
    table = kl_table(["a", "a", "b"], [1.0, 3.0, -1.0], [0.0, 0.0, 0.0], [2, 2, 4]).set_index("prompt_id")
    assert table.loc["a", "kl"] == pytest.approx(2.0)
    assert table.loc["a", "kl_per_token"] == pytest.approx(1.0)
    assert table.loc["b", "kl"] == pytest.approx(-1.0)
    assert table.loc["b", "kl_per_token"] == pytest.approx(-0.25)
    assert table.loc["a", "n_samples"] == 2
