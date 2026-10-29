"""Evaluate one checkpoint (CLAUDE.md Sections 5.4 and 6.1).

Stages, in order; each writes its outputs atomically, then a `.done_<stage>` marker, and is skipped
if the marker already exists, so a resumed job never redoes finished work:

  prompts     prompts.parquet          eval prompts with their chat-template token IDs (D24)
  generate    generations.parquet      16 samples per prompt (vLLM in a child process, or HF)
              sampling_params.json     effective sampling settings, checked
  logprobs    logprobs.parquet         teacher-forced log-probs under the policy and the reference
              logprobs_sanity.json     vLLM vs HF log-prob agreement on a few samples
  reward      rewards.parquet          reward per sample
  embeddings  embeddings.npy           float16 sentence embeddings, rows in embeddings_index.parquet
  metrics     metrics_per_prompt.parquet, metrics.json

The evaluated policy for a LoRA checkpoint is the base model with the adapter merged in, in bf16.
Generation and the policy log-probs both use these same merged weights, so the samples and log pi
come from one and the same model.

Command line:
    # step 0 (untuned model) of the reference run; it is its own reference
    python -m loradiv.evaluate --config configs/base.yaml --step0      # run dir: <runs_dir>/ref_<config hash>
    # every planned checkpoint of a finished training run (D27: checkpoints/checkpoint-<step>)
    python -m loradiv.evaluate --config <run dir>/config.yaml --run-dir <run dir>
        --reference-eval-dir <reference run dir>/eval/step_0
    # one checkpoint
    python -m loradiv.evaluate ... --step <k> --checkpoint <checkpoint dir> --reference-eval-dir ...
"""

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from loradiv import diversity, logprobs, reward
from loradiv.data import prompt_token_ids, read_jsonl
from loradiv.stats import bootstrap_mean_se
from loradiv.utils import (atomic_path, atomic_write_json, atomic_write_text, collect_provenance, file_sha256,
                           git_is_dirty, load_config, make_run_id, resolve_config, update_index)

STAGES = ["prompts", "generate", "logprobs", "reward", "embeddings", "metrics"]


# ---------------------------------------------------------------- stage bookkeeping

def stage_done(eval_dir, stage):
    """True if this stage already finished for this checkpoint."""
    return (Path(eval_dir) / f".done_{stage}").exists()


def mark_done(eval_dir, stage, seconds):
    """Record a finished stage and its wall time (also merged into timing.json)."""
    eval_dir = Path(eval_dir)
    timing_path = eval_dir / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    timing[stage] = {"seconds": round(seconds, 2)}
    atomic_write_json(timing_path, timing)
    atomic_write_json(eval_dir / f".done_{stage}", {"stage": stage, "seconds": round(seconds, 2)})


def write_parquet(path, df):
    """Write a DataFrame to parquet atomically."""
    with atomic_path(path) as tmp:
        df.to_parquet(tmp, index=False)


def _device_and_dtype():
    import torch
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    return "cpu", torch.float32  # CPU smoke test only


def _free_gpu():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- policy weights

def prepare_policy(cfg, checkpoint_dir, scratch_dir):
    """Return a model directory (or hub name) that holds the policy's full weights.

    Step 0: the base model name. Full fine-tuning: the checkpoint itself. LoRA: merge the adapter into
    the base weights in bf16 and save to `scratch_dir` (derived files, deleted after evaluation).
    """
    if checkpoint_dir is None:
        return cfg["model"]["name"]
    if cfg["treatment"]["type"] == "full":
        return str(checkpoint_dir)

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    base = AutoModelForCausalLM.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"],
                                                torch_dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, str(checkpoint_dir)).merge_and_unload()
    out = Path(scratch_dir)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out)
    AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"]).save_pretrained(out)
    del base, merged
    _free_gpu()
    return str(out)


# ---------------------------------------------------------------- stages

def stage_prompts(cfg, eval_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"])
    rows = read_jsonl(cfg["data"]["eval_prompts"])
    df = pd.DataFrame({
        "prompt_id": [r["prompt_id"] for r in rows],
        "source": [r["source"] for r in rows],
        "prompt": [r["prompt"] for r in rows],
        "prompt_token_ids": [prompt_token_ids(tok, r["prompt"]) for r in rows],
    })
    write_parquet(eval_dir / "prompts.parquet", df)


def stage_generate(cfg, eval_dir, policy_dir, run_id, step, config_path):
    """Run loradiv.generate in a child process, so vLLM's GPU memory is released when it exits.

    generation.python (optional) names the Python interpreter of a separate environment for vLLM;
    null means the LORADIV_VLLM_PYTHON environment variable if set (it keeps machine paths out of configs),
    else this same interpreter. sampling_params.json records the package versions that generated the samples.
    """
    python = cfg["generation"].get("python") or os.environ.get("LORADIV_VLLM_PYTHON") or sys.executable
    cmd = [python, "-m", "loradiv.generate", "--model", policy_dir,
           "--prompts", str(eval_dir / "prompts.parquet"), "--out", str(eval_dir / "generations.parquet"),
           "--settings-out", str(eval_dir / "sampling_params.json"),
           "--run-id", run_id, "--step", str(step), "--config", str(config_path)]
    subprocess.run(cmd, check=True)


def _load_causal_lm(name_or_dir, revision=None):
    from transformers import AutoModelForCausalLM
    device, dtype = _device_and_dtype()
    return AutoModelForCausalLM.from_pretrained(name_or_dir, revision=revision, torch_dtype=dtype).to(device).eval()


def stage_logprobs(cfg, eval_dir, policy_dir):
    gens = pd.read_parquet(eval_dir / "generations.parquet")
    prompts, responses = list(gens["prompt_token_ids"]), list(gens["response_token_ids"])
    bs = cfg["logprobs"]["batch_size"]

    policy = _load_causal_lm(policy_dir)
    tok_pol = logprobs.response_token_logprobs(policy, prompts, responses, batch_size=bs)
    del policy
    _free_gpu()
    ref = _load_causal_lm(cfg["model"]["name"], cfg["model"]["revision"])
    tok_ref = logprobs.response_token_logprobs(ref, prompts, responses, batch_size=bs)
    del ref
    _free_gpu()

    df = pd.DataFrame({
        "prompt_id": gens["prompt_id"], "sample_idx": gens["sample_idx"], "n_tokens": gens["n_tokens"],
        "logp_policy": logprobs.sequence_logprobs(tok_pol), "logp_ref": logprobs.sequence_logprobs(tok_ref),
        "token_logp_policy": [lp.astype(np.float16) for lp in tok_pol],
        "token_logp_ref": [lp.astype(np.float16) for lp in tok_ref],
    })
    write_parquet(eval_dir / "logprobs.parquet", df)

    sampling = json.loads((eval_dir / "sampling_params.json").read_text())
    sanity = sampler_vs_recompute(list(gens["backend_logprobs"]), tok_pol)
    sanity["generation_model"] = sampling.get("model")
    sanity["logprob_policy_model"] = str(policy_dir)
    if sanity["generation_model"] != sanity["logprob_policy_model"]:
        raise RuntimeError(f"samples came from {sanity['generation_model']} but log pi from {policy_dir}")
    atomic_write_json(eval_dir / "logprobs_sanity.json", sanity)


def sampler_vs_recompute(sampler_logprobs, recomputed_logprobs):
    """Compare the sampler's own per-token log-probs with the HF teacher-forced recomputation (Section 5.4).

    For samples y ~ q (the sampler, with its own numerics) and the recomputed policy p:
        seq_gap_mean = mean over samples of sum_t [log q(y_t) - log p(y_t)]  ~  KL(q || p) >= 0.
    KL_hat estimates KL(q || pi_ref) - KL(q || p), so seq_gap_mean is the size of a downward bias in
    KL_hat that the step-0 check cannot see (at step 0 the policy and reference recompute identically).
    """
    pairs = [(np.asarray(s, dtype=np.float64), np.asarray(r, dtype=np.float64))
             for s, r in zip(sampler_logprobs, recomputed_logprobs) if s is not None]
    if not pairs:
        return {"n_compared": 0}
    token_gap = np.concatenate([s - r for s, r in pairs])
    seq_gap = np.array([np.sum(s - r) for s, r in pairs])
    return {
        "n_compared": len(pairs), "n_tokens_compared": int(token_gap.size),
        "token_abs_diff_max": float(np.abs(token_gap).max()), "token_abs_diff_mean": float(np.abs(token_gap).mean()),
        "token_gap_mean": float(token_gap.mean()),
        "seq_gap_mean": float(seq_gap.mean()),
        "seq_gap_se": float(seq_gap.std(ddof=1) / np.sqrt(seq_gap.size)) if seq_gap.size > 1 else None,
    }


def stage_reward(cfg, eval_dir, model_name, revision):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    gens = pd.read_parquet(eval_dir / "generations.parquet")
    prompts = pd.read_parquet(eval_dir / "prompts.parquet").set_index("prompt_id")["prompt"]
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    device, dtype = _device_and_dtype()
    model = AutoModelForSequenceClassification.from_pretrained(model_name, revision=revision, torch_dtype=dtype,
                                                               num_labels=1).to(device).eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = [reward.format_for_reward(tok, prompts[p], r) for p, r in zip(gens["prompt_id"], gens["response_text"])]
    scores = reward.score_token_ids(model, ids, pad_id=pad_id)
    del model
    _free_gpu()
    write_parquet(eval_dir / "rewards.parquet",
                  pd.DataFrame({"prompt_id": gens["prompt_id"], "sample_idx": gens["sample_idx"], "reward": scores}))
    atomic_write_json(eval_dir / "rewards_meta.json", {"reward_model": model_name, "revision": revision,
                                                       "head_dtype": "float32", "body_dtype": str(dtype)})


def stage_embeddings(cfg, eval_dir):
    from sentence_transformers import SentenceTransformer
    gens = pd.read_parquet(eval_dir / "generations.parquet")
    device, _ = _device_and_dtype()
    model = SentenceTransformer(cfg["embeddings"]["model"], revision=cfg["embeddings"]["revision"], device=device)
    emb = model.encode(list(gens["response_text"]), batch_size=64, convert_to_numpy=True).astype(np.float16)
    del model
    _free_gpu()
    with atomic_path(eval_dir / "embeddings.npy") as tmp:
        with open(tmp, "wb") as f:
            np.save(f, emb)
    write_parquet(eval_dir / "embeddings_index.parquet",
                  pd.DataFrame({"row": np.arange(len(gens)), "prompt_id": gens["prompt_id"],
                                "sample_idx": gens["sample_idx"]}))
    atomic_write_json(eval_dir / "embeddings_meta.json", {"model": cfg["embeddings"]["model"],
                                                          "revision": cfg["embeddings"]["revision"]})


def per_prompt_metrics(cfg, gens, lps, rewards, emb, ref_rewards):
    """One row per prompt with every per-prompt quantity. Inputs are sorted by (prompt_id, sample_idx)."""
    kl = logprobs.kl_table(lps["prompt_id"], lps["logp_policy"], lps["logp_ref"], lps["n_tokens"])
    kl = kl.set_index("prompt_id")
    tie_value = cfg["reward"]["win_rate_tie_value"]
    metric_ids = cfg["diversity"]["per_input"]
    rows = []
    for pid, idx in gens.groupby("prompt_id", sort=True).indices.items():
        texts = list(gens["response_text"].iloc[idx])
        e = emb[idx]
        r = rewards["reward"].to_numpy()[idx]
        ref_r = ref_rewards.loc[pid].to_numpy()
        tau = reward.pass_threshold(ref_r)
        wr, tie = reward.win_rate(r, ref_r, tie_value=tie_value)
        row = {"prompt_id": pid, "kl": kl.loc[pid, "kl"], "kl_per_token": kl.loc[pid, "kl_per_token"],
               "mean_reward": float(np.mean(r)), "win_rate": wr, "tie_rate": tie, "tau": tau,
               "pass_rate": reward.pass_rate(r, tau), "mean_n_tokens": float(gens["n_tokens"].iloc[idx].mean()),
               "truncation_rate": float((gens["finish_reason"].iloc[idx] == "length").mean())}
        for m in metric_ids:
            row[m] = diversity.compute_metric(m, texts=texts, embeddings=e)
            row[f"cond_{m}"] = diversity.quality_conditioned(m, r, tau, texts=texts, embeddings=e)
        rows.append(row)
    return pd.DataFrame(rows)


def stage_metrics(cfg, eval_dir, reference_eval_dir):
    key = ["prompt_id", "sample_idx"]
    gens = pd.read_parquet(eval_dir / "generations.parquet").sort_values(key).reset_index(drop=True)
    lps = pd.read_parquet(eval_dir / "logprobs.parquet").sort_values(key).reset_index(drop=True)
    rewards = pd.read_parquet(eval_dir / "rewards.parquet").sort_values(key).reset_index(drop=True)
    index = pd.read_parquet(eval_dir / "embeddings_index.parquet").sort_values(key)
    emb = np.load(eval_dir / "embeddings.npy").astype(np.float64)[index["row"].to_numpy()]
    for df in (lps, rewards):
        if not (df[key].to_numpy() == gens[key].to_numpy()).all():
            raise ValueError("stage outputs do not line up by (prompt_id, sample_idx)")
    # Reference rewards indexed by (prompt_id, sample_idx); .loc[pid] gives one prompt's 16 rewards.
    ref = pd.read_parquet(Path(reference_eval_dir) / "rewards.parquet").sort_values(key)
    ref_rewards = ref.set_index(["prompt_id", "sample_idx"])["reward"]

    table = per_prompt_metrics(cfg, gens, lps, rewards, emb, ref_rewards)
    write_parquet(eval_dir / "metrics_per_prompt.parquet", table)

    # Across-input diversity (D13): needs the same number of samples for every prompt.
    n_samples = gens.groupby("prompt_id").size()
    if n_samples.nunique() != 1:
        raise ValueError("prompts have different numbers of samples")
    pids = sorted(gens["prompt_id"].unique())
    k = int(n_samples.iloc[0])
    texts_by_prompt = [list(gens.loc[gens["prompt_id"] == p, "response_text"]) for p in pids]
    emb_by_prompt = emb.reshape(len(pids), k, -1)
    across = {f"across_{m}": diversity.across_input(m, texts_by_prompt=texts_by_prompt, emb_by_prompt=emb_by_prompt)
              for m in cfg["diversity"]["across_input"]}

    b = cfg["bootstrap"]
    summary = {}
    for col in table.columns:
        if col == "prompt_id":
            continue
        values = table[col].to_numpy(dtype=np.float64)
        values = values[~np.isnan(values)]
        summary[col] = {"mean": float(values.mean()) if values.size else None,
                        "se": bootstrap_mean_se(values, b["n_resamples"], b["seed"]),
                        "n_prompts": int(values.size)}
    sampling = json.loads((eval_dir / "sampling_params.json").read_text())
    sanity_path = eval_dir / "logprobs_sanity.json"
    sanity = json.loads(sanity_path.read_text()) if sanity_path.exists() else {}
    log_ratio = (lps["logp_policy"] - lps["logp_ref"]).to_numpy()
    atomic_write_json(eval_dir / "metrics.json", {
        "per_prompt_means": summary, **across,
        # Per-sample spread of log pi - log pi_ref, and the sampler-vs-recompute gap (a downward bias in KL).
        "kl_sample_sd": float(log_ratio.std(ddof=1)) if log_ratio.size > 1 else None,
        "sampler_recompute_seq_gap": sanity.get("seq_gap_mean"),
        "truncation_rate": sampling.get("truncation_rate"),
        "eval_prompts_sha256": file_sha256(cfg["data"]["eval_prompts"]),
        "reference_eval_dir": str(reference_eval_dir), "n_prompts": len(pids), "n_samples_per_prompt": k,
    })


# ---------------------------------------------------------------- driver

def evaluate(cfg, config_path, run_dir, step, checkpoint_dir, reference_eval_dir, scratch_dir):
    """Run every unfinished stage for one checkpoint. Returns the eval directory."""
    run_dir = Path(run_dir)
    run_id = run_dir.name
    eval_dir = run_dir / "eval" / f"step_{step}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    reference_eval_dir = Path(reference_eval_dir) if reference_eval_dir else eval_dir
    rm_name = cfg["reward"]["model"]
    rm_rev = cfg["reward"]["revision"]

    policy_dir = None
    for stage in STAGES:
        if stage_done(eval_dir, stage):
            continue
        if stage in ("generate", "logprobs") and policy_dir is None:
            policy_dir = prepare_policy(cfg, checkpoint_dir, scratch_dir)
        start = time.time()
        if stage == "prompts":
            stage_prompts(cfg, eval_dir)
        elif stage == "generate":
            stage_generate(cfg, eval_dir, policy_dir, run_id, step, config_path)
        elif stage == "logprobs":
            stage_logprobs(cfg, eval_dir, policy_dir)
        elif stage == "reward":
            stage_reward(cfg, eval_dir, rm_name, rm_rev)
        elif stage == "embeddings":
            stage_embeddings(cfg, eval_dir)
        elif stage == "metrics":
            if not stage_done(reference_eval_dir, "reward"):
                raise RuntimeError(f"reference rewards missing in {reference_eval_dir}; evaluate step 0 first")
            stage_metrics(cfg, eval_dir, reference_eval_dir)
        mark_done(eval_dir, stage, time.time() - start)
        print(f"[{run_id} step {step}] {stage} done in {time.time() - start:.1f}s", flush=True)

    # The merged LoRA weights are derived from the saved adapter and can be rebuilt; remove the scratch copy.
    if policy_dir is not None and scratch_dir and Path(policy_dir) == Path(scratch_dir):
        shutil.rmtree(scratch_dir)
    return eval_dir


def planned_checkpoints(run_dir):
    """(step, checkpoint dir) for each planned evaluation checkpoint of a trained run (D27).

    Reads planned_steps.json written by train.py; the checkpoint for step k is checkpoints/checkpoint-<k>.
    An extra checkpoint saved on SIGTERM is not in the plan and is never evaluated.
    Raises if a planned checkpoint is missing.
    """
    run_dir = Path(run_dir)
    plan = json.loads((run_dir / "planned_steps.json").read_text())
    out = []
    for step in plan["save_steps"]:
        ckpt = run_dir / "checkpoints" / f"checkpoint-{step}"
        if not ckpt.is_dir():
            raise FileNotFoundError(f"planned checkpoint missing: {ckpt}")
        out.append((step, ckpt))
    return out


def evaluate_run(cfg, config_path, run_dir, reference_eval_dir, scratch_root=None):
    """Evaluate every planned checkpoint of a finished training run, in step order (skip-if-done per stage)."""
    run_dir = Path(run_dir)
    status = run_dir / "status.json"
    if not status.exists() or json.loads(status.read_text()).get("status") != "finished":
        raise RuntimeError(f"{run_dir.name} has not finished training")
    for step, ckpt in planned_checkpoints(run_dir):
        scratch = Path(scratch_root or run_dir) / f"_merged_step_{step}"
        evaluate(cfg, config_path, run_dir, step, ckpt, reference_eval_dir, scratch)


def start_reference_run(cfg, run_dir):
    """Create (or resume) the step-0 reference run directory with the same provenance files as train.py:
    config.yaml, scope.txt, provenance.json, and a row in runs/index.csv. Refuses a dirty git tree."""
    import yaml
    if git_is_dirty("."):
        raise SystemExit("git working tree is dirty; commit first (CLAUDE.md rule 3.4)")
    run_dir = Path(run_dir)
    if run_dir.exists():
        saved = yaml.safe_load((run_dir / "config.yaml").read_text())
        if saved != cfg:
            raise SystemExit(f"{run_dir} exists with a different config; refusing to reuse it")
        print(f"resuming {run_dir.name}", flush=True)
    else:
        run_dir.mkdir(parents=True)
        atomic_write_text(run_dir / "config.yaml", yaml.safe_dump(cfg, sort_keys=True))
        atomic_write_text(run_dir / "scope.txt", cfg["scope"] + "\n")
        prov = collect_provenance(".", [cfg["data"]["train_subset_ids"], cfg["data"]["val_ids"],
                                        cfg["data"]["eval_prompts"]])
        prov["vllm_python"] = os.environ.get("LORADIV_VLLM_PYTHON")
        atomic_write_json(run_dir / "provenance.json", prov)
    update_index(cfg["paths"]["runs_dir"], run_dir.name, {"status": "running", "prefix": "ref", "path": str(run_dir)})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", default=None,
                        help="required for a trained run; with --step0 it defaults to <runs_dir>/ref_<config hash>")
    parser.add_argument("--step", type=int, default=None,
                        help="one step; omit together with --checkpoint to evaluate every planned checkpoint")
    parser.add_argument("--step0", action="store_true", help="evaluate the untuned model as step 0")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--reference-eval-dir", default=None,
                        help="the reference run's eval/step_0 (omit only when evaluating that run itself)")
    parser.add_argument("--scratch-dir", default=None, help="where merged LoRA weights are written temporarily")
    args = parser.parse_args()
    cfg = resolve_config(load_config(args.config))
    if args.step0:
        run_dir = Path(args.run_dir or Path(cfg["paths"]["runs_dir"]) / make_run_id("ref", cfg))
        start_reference_run(cfg, run_dir)
        evaluate(cfg, str(run_dir / "config.yaml"), run_dir, 0, None, args.reference_eval_dir, None)
        update_index(cfg["paths"]["runs_dir"], run_dir.name, {"status": "finished"})
        return
    if args.run_dir is None:
        raise SystemExit("--run-dir is required for a trained run")
    if args.step is None:
        if args.reference_eval_dir is None:
            raise SystemExit("--reference-eval-dir is required for a trained run")
        evaluate_run(cfg, args.config, args.run_dir, args.reference_eval_dir, args.scratch_dir)
    else:
        scratch = args.scratch_dir or str(Path(args.run_dir) / f"_merged_step_{args.step}")
        evaluate(cfg, args.config, args.run_dir, args.step, args.checkpoint, args.reference_eval_dir, scratch)


if __name__ == "__main__":
    main()
