"""Sampling responses with explicit, verified sampling settings (CLAUDE.md Section 5.4).

Two backends:
  - vLLM (GAIVI default), run in its own process by evaluate.py so its GPU memory is freed afterwards;
  - Hugging Face `generate` (fallback for machines without vLLM, and the CPU smoke test).

Qwen2.5-Instruct ships a generation_config.json with non-default sampling settings. Neither backend may
read sampling settings from it: every field is set here and checked by `verify_settings`. Only the
model's end-of-sequence token IDs are taken from the model.

Command line (used by evaluate.py):
    python -m loradiv.generate --model <dir> --prompts <prompts.parquet> --out <generations.parquet>
        --run-id <id> --step <k> --config <config.yaml>
"""

import argparse
import json

import pandas as pd

from loradiv.utils import atomic_path, atomic_write_json, load_config, load_tokenizer, resolve_config, sampling_seed

# What "top_k disabled" means in each backend. vLLM's value must be re-checked against the pinned version.
HF_TOP_K_OFF = 0
VLLM_TOP_K_OFF = -1


def sampling_settings(gen_cfg):
    """The frozen sampling settings from the config, as one dict."""
    if gen_cfg["top_k"] is not None:
        raise ValueError("top_k must be null (disabled) in the frozen design")
    return {
        "n_samples": gen_cfg["n_samples"],
        "temperature": gen_cfg["temperature"],
        "top_p": gen_cfg["top_p"],
        "top_k": None,
        "repetition_penalty": gen_cfg["repetition_penalty"],
        "max_new_tokens": gen_cfg["max_new_tokens"],
    }


def verify_settings(settings, effective):
    """Raise if the backend's effective settings differ from the frozen ones. Returns `effective`."""
    expected = {
        "temperature": 1.0, "top_p": 1.0, "top_k_disabled": True, "repetition_penalty": 1.0,
        "max_new_tokens": settings["max_new_tokens"], "n_samples": settings["n_samples"],
    }
    for key, value in expected.items():
        if effective.get(key) != value:
            raise AssertionError(f"effective sampling setting {key} = {effective.get(key)!r}, expected {value!r}")
    for key in ("min_p", "presence_penalty", "frequency_penalty"):
        if effective.get(key, 0.0) != 0.0:
            raise AssertionError(f"effective sampling setting {key} = {effective[key]!r}, expected 0")
    return effective


def eos_token_ids(generation_config):
    """End-of-sequence token IDs from a model's GenerationConfig, as a sorted list of ints.

    This is the only field taken from the model's generation_config.json.
    """
    eos = generation_config.eos_token_id
    return sorted(set([eos] if isinstance(eos, int) else eos))


def cut_at_eos(token_ids, eos_ids):
    """Keep tokens up to and including the first EOS. Returns (ids, finish_reason)."""
    for i, tok in enumerate(token_ids):
        if tok in eos_ids:
            return list(token_ids[:i + 1]), "stop"
    return list(token_ids), "length"


def make_sample(token_ids, eos_ids, backend_logprobs=None):
    """One sample as a dict: response ids cut at the first EOS, finish reason, and the sampler's own
    log-prob of each kept token (both backends), used only for the sampler-vs-recompute check."""
    ids, reason = cut_at_eos(token_ids, eos_ids)
    lps = None if backend_logprobs is None else [float(x) for x in backend_logprobs[:len(ids)]]
    return {"ids": ids, "finish_reason": reason, "backend_logprobs": lps}


# ---------------------------------------------------------------- Hugging Face backend

def generate_hf(model, prompt_ids_by_prompt, seeds, settings, eos_ids, pad_id):
    """Sample n_samples responses per prompt with HF `generate`; one prompt per call, seeded per prompt.

    Also records the sampler's own log-prob of each sampled token (log_softmax of the raw logits, in fp32),
    used only by the sampler-vs-recompute check in evaluate.py.
    Returns (list over prompts of lists of samples from `make_sample`, effective settings).
    """
    import torch
    from transformers import GenerationConfig

    # A fresh GenerationConfig, so nothing comes from the model's generation_config.json.
    gen_config = GenerationConfig(
        do_sample=True, temperature=settings["temperature"], top_p=settings["top_p"], top_k=HF_TOP_K_OFF,
        repetition_penalty=settings["repetition_penalty"], max_new_tokens=settings["max_new_tokens"],
        num_return_sequences=settings["n_samples"], eos_token_id=eos_ids, pad_token_id=pad_id,
    )
    # `generate` fills unset fields from model.generation_config, and some transformers versions also
    # replace fields that equal the library default. Replacing the model's config removes both paths.
    model.generation_config = gen_config
    effective = verify_settings(settings, {
        "backend": "hf", "temperature": gen_config.temperature, "top_p": gen_config.top_p,
        "top_k_disabled": gen_config.top_k == HF_TOP_K_OFF, "repetition_penalty": gen_config.repetition_penalty,
        "max_new_tokens": gen_config.max_new_tokens, "n_samples": gen_config.num_return_sequences,
        "eos_token_ids": eos_ids,
    })

    device = next(model.parameters()).device
    results = []
    for prompt_ids, seed in zip(prompt_ids_by_prompt, seeds):
        torch.manual_seed(seed)
        input_ids = torch.tensor([list(prompt_ids)], device=device)
        with torch.no_grad():
            out = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                 generation_config=gen_config, return_dict_in_generate=True, output_logits=True)
        new_tokens = out.sequences[:, input_ids.shape[1]:]
        # out.logits has one (n_samples, vocab) tensor of raw logits per generated position.
        sampler_lp = torch.stack([torch.log_softmax(step.float(), dim=-1).gather(1, new_tokens[:, t:t + 1])[:, 0]
                                  for t, step in enumerate(out.logits)], dim=1)
        results.append([make_sample(seq, eos_ids, backend_logprobs=lp)
                        for seq, lp in zip(new_tokens.tolist(), sampler_lp.cpu().tolist())])
    return results, effective


# ---------------------------------------------------------------- vLLM backend

def generate_vllm(model_dir, prompt_ids_by_prompt, seeds, settings, eos_ids, gpu_memory_utilization=0.85):
    """Sample n_samples responses per prompt with vLLM, one seeded request per prompt.

    `generation_config="vllm"` stops vLLM from loading the model's default sampling settings
    (check that the pinned vLLM version supports this argument).
    Returns (list over prompts of lists of samples from `make_sample`, effective settings).
    `logprobs=0` makes vLLM return the log-prob of each sampled token, kept only for the sanity check.
    The FlashInfer top-k/top-p sampler is turned off, so vLLM samples with its PyTorch sampler: FlashInfer
    JIT-compiles its sampling kernel, which needs nvcc and ninja that GAIVI's GPU nodes lack (smoke job 562474).
    """
    import os
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"   # must be set before vLLM is imported
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(model=model_dir, dtype="bfloat16", generation_config="vllm", seed=0,
              gpu_memory_utilization=gpu_memory_utilization)
    params = [SamplingParams(n=settings["n_samples"], temperature=settings["temperature"], top_p=settings["top_p"],
                             top_k=VLLM_TOP_K_OFF, min_p=0.0, repetition_penalty=settings["repetition_penalty"],
                             presence_penalty=0.0, frequency_penalty=0.0, max_tokens=settings["max_new_tokens"],
                             seed=seed, stop_token_ids=eos_ids, logprobs=0)
              for seed in seeds]
    p0 = params[0]
    effective = verify_settings(settings, {
        "backend": "vllm", "temperature": p0.temperature, "top_p": p0.top_p,
        "top_k_disabled": p0.top_k in (VLLM_TOP_K_OFF, 0), "repetition_penalty": p0.repetition_penalty,
        "max_new_tokens": p0.max_tokens, "n_samples": p0.n, "min_p": p0.min_p,
        "presence_penalty": p0.presence_penalty, "frequency_penalty": p0.frequency_penalty,
        "eos_token_ids": eos_ids, "flashinfer_sampler": False,
    })

    # Token IDs read from parquet are NumPy integers, which vLLM's request serializer rejects.
    prompts = [TokensPrompt(prompt_token_ids=[int(t) for t in p]) for p in prompt_ids_by_prompt]
    outputs = llm.generate(prompts, params)
    results = []
    for out in outputs:
        samples = []
        for completion in out.outputs:
            ids = list(completion.token_ids)
            # completion.logprobs has one dict per position, mapping token id -> Logprob.
            lps = [step[tok].logprob for step, tok in zip(completion.logprobs, ids)]
            # vLLM keeps an EOS that ends generation in token_ids; cut_at_eos also guards against
            # anything after it. The finish reason is recomputed the same way as for HF.
            samples.append(make_sample(ids, eos_ids, backend_logprobs=lps))
        results.append(samples)
    return results, effective


# ---------------------------------------------------------------- shared output

def package_versions(backend):
    """Versions of the packages that produced the samples (generation may run in its own environment)."""
    import sys
    import torch
    import transformers
    versions = {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__}
    if backend == "vllm":
        import vllm
        versions["vllm"] = vllm.__version__
    return versions



def generations_table(prompts, results, seeds, tokenizer):
    """Build the generations.parquet table (Section 6.1) from per-prompt sampling results."""
    rows = []
    for prompt, samples, seed in zip(prompts.itertuples(), results, seeds):
        for idx, s in enumerate(samples):
            rows.append({
                "prompt_id": prompt.prompt_id, "sample_idx": idx, "sampling_seed": seed,
                "prompt_token_ids": list(prompt.prompt_token_ids), "response_token_ids": s["ids"],
                "response_text": tokenizer.decode(s["ids"], skip_special_tokens=True),
                "n_tokens": len(s["ids"]), "finish_reason": s["finish_reason"],
                "backend_logprobs": s["backend_logprobs"],
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="model directory (merged weights) or hub name")
    parser.add_argument("--prompts", required=True, help="parquet with prompt_id, prompt_token_ids")
    parser.add_argument("--out", required=True, help="generations.parquet to write")
    parser.add_argument("--settings-out", required=True, help="sampling_params.json to write")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = resolve_config(load_config(args.config))
    settings = sampling_settings(cfg["generation"])
    prompts = pd.read_parquet(args.prompts)
    seeds = [sampling_seed(args.run_id, args.step, pid) for pid in prompts["prompt_id"]]

    from transformers import GenerationConfig
    tokenizer = load_tokenizer(cfg["model"], args.model)   # P29: the HF backend needs a pad token
    eos_ids = eos_token_ids(GenerationConfig.from_pretrained(args.model))

    if cfg["generation"]["backend"] == "vllm":
        results, effective = generate_vllm(args.model, list(prompts["prompt_token_ids"]), seeds, settings, eos_ids)
    else:
        import torch
        from transformers import AutoModelForCausalLM
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
        results, effective = generate_hf(model, list(prompts["prompt_token_ids"]), seeds, settings, eos_ids,
                                         pad_id=tokenizer.pad_token_id)

    table = generations_table(prompts, results, seeds, tokenizer)
    effective["truncation_rate"] = float((table["finish_reason"] == "length").mean())
    effective["model"] = args.model
    effective["versions"] = package_versions(cfg["generation"]["backend"])
    with atomic_path(args.out) as tmp:
        table.to_parquet(tmp, index=False)
    atomic_write_json(args.settings_out, effective)
    print(json.dumps(effective, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # After an error, vLLM's engine-core child process can keep this process alive and hold the GPU
        # until the job's time limit (smoke job 562483). Print the error, then exit without waiting for it.
        import os
        import sys
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
