"""Tests for the generation helpers and the HF backend, with a tiny random model on CPU."""

import pytest
import torch
from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM

from loradiv.generate import (cut_at_eos, eos_token_ids, generate_hf, make_sample, sampling_settings,
                              verify_settings)

GEN_CFG = {"n_samples": 4, "temperature": 1.0, "top_p": 1.0, "top_k": None,
           "repetition_penalty": 1.0, "max_new_tokens": 6}


def tiny_model():
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    model = Qwen2ForCausalLM(config).eval()
    # Mimic Qwen2.5-Instruct: non-default sampling settings in the model's own generation config.
    model.generation_config = GenerationConfig(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05,
                                               eos_token_id=[5, 6], do_sample=True)
    return model


def test_cut_at_eos():
    assert cut_at_eos([3, 4, 5, 9, 9], [5, 6]) == ([3, 4, 5], "stop")
    assert cut_at_eos([3, 4], [5, 6]) == ([3, 4], "length")
    assert cut_at_eos([6], [5, 6]) == ([6], "stop")


def test_make_sample_trims_backend_logprobs():
    s = make_sample([3, 5, 9], [5], backend_logprobs=[-1.0, -2.0, -3.0])
    assert s == {"ids": [3, 5], "finish_reason": "stop", "backend_logprobs": [-1.0, -2.0]}


def test_eos_token_ids():
    assert eos_token_ids(GenerationConfig(eos_token_id=[6, 5, 5])) == [5, 6]
    assert eos_token_ids(GenerationConfig(eos_token_id=7)) == [7]


def test_sampling_settings_rejects_top_k():
    with pytest.raises(ValueError):
        sampling_settings({**GEN_CFG, "top_k": 50})


def test_verify_settings_catches_wrong_values():
    settings = sampling_settings(GEN_CFG)
    good = {"temperature": 1.0, "top_p": 1.0, "top_k_disabled": True, "repetition_penalty": 1.0,
            "max_new_tokens": 6, "n_samples": 4}
    verify_settings(settings, good)
    for key, bad in [("temperature", 0.7), ("top_p", 0.8), ("top_k_disabled", False),
                     ("repetition_penalty", 1.05), ("min_p", 0.05)]:
        with pytest.raises(AssertionError):
            verify_settings(settings, {**good, key: bad})


def test_generate_hf_ignores_model_defaults_and_is_seeded():
    model = tiny_model()
    settings = sampling_settings(GEN_CFG)
    prompts = [[1, 2, 3], [4, 7]]
    res1, effective = generate_hf(model, prompts, [11, 22], settings, eos_ids=[5, 6], pad_id=0)
    res2, _ = generate_hf(model, prompts, [11, 22], settings, eos_ids=[5, 6], pad_id=0)
    res3, _ = generate_hf(model, prompts, [99, 22], settings, eos_ids=[5, 6], pad_id=0)

    assert effective["temperature"] == 1.0 and effective["top_k_disabled"] and effective["repetition_penalty"] == 1.0
    # The model's own non-default sampling config has been replaced, not merged.
    assert model.generation_config.temperature == 1.0 and model.generation_config.top_p == 1.0
    assert model.generation_config.repetition_penalty == 1.0 and model.generation_config.top_k == 0
    ids_only = lambda res: [[s["ids"] for s in samples] for samples in res]
    assert ids_only(res1) == ids_only(res2)            # same seeds, same samples
    assert ids_only(res1)[0] != ids_only(res3)[0]      # a different seed changes that prompt's samples
    assert ids_only(res1)[1] == ids_only(res3)[1]      # and leaves the other prompt alone
    for samples in res1:
        assert len(samples) == 4
        for s in samples:
            ids, reason = s["ids"], s["finish_reason"]
            assert len(s["backend_logprobs"]) == len(ids)
            assert all(lp <= 0 for lp in s["backend_logprobs"])
            assert len(ids) <= 6
            assert (reason == "stop") == (ids[-1] in (5, 6))
            assert all(t not in (5, 6) for t in ids[:-1])   # nothing after the first EOS


def test_sampler_logprobs_match_teacher_forcing_in_fp32():
    # In fp32 the sampler's own log-probs and the teacher-forced recompute must agree almost exactly;
    # this checks the token alignment and EOS handling between generate.py and logprobs.py.
    from loradiv.logprobs import response_token_logprobs
    model = tiny_model()
    prompts = [[1, 2, 3], [4, 7]]
    res, _ = generate_hf(model, prompts, [11, 22], sampling_settings(GEN_CFG), eos_ids=[5, 6], pad_id=0)
    flat_prompts = [p for p, samples in zip(prompts, res) for _ in samples]
    flat = [s for samples in res for s in samples]
    recomputed = response_token_logprobs(model, flat_prompts, [s["ids"] for s in flat], batch_size=3)
    for s, r in zip(flat, recomputed):
        assert s["backend_logprobs"] == pytest.approx(list(r), abs=1e-4)
