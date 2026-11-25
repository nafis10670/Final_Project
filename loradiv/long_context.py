"""Long-context embedding check: re-embed saved generations with a long-context model (robustness check, D52).

Why: the primary metric embeds responses with all-mpnet-base-v2, which reads only the first 384 word pieces;
36% to 52% of responses are longer (D49, D3). This module embeds the full responses with a long-context model
and recomputes the embedding-based diversity metrics. The metric formulas are unchanged (diversity.py,
cosine_distance_v1 and vendi_v1); only the embedding model changes, so the columns are named by model:
    cosine_distance_<key>, vendi_<key>     (key: gte or qwen3, see MODELS)

Existing run directories are only read. Outputs go to a separate tree:
    <out_root>/<key>/<run_id>/step_<k>/
        embeddings.npy            float16, rows in the (prompt_id, sample_idx) order of embeddings_index.parquet
        embeddings_index.parquet
        metrics_per_prompt.parquet   prompt_id, cosine_distance_<key>, vendi_<key>, n_over_max
        meta.json                 model, revision, dtype, max_seq_length, token counts, timing
A step whose meta.json exists is skipped, so a resumed job never redoes finished work.

Command line (on a GPU node through SLURM; slurm/long_context.sbatch):
    python -m loradiv.long_context --key gte --run-list configs/semester/long_context_runs.txt \
        --runs-dir /data/nafisazad/lora-div/runs --out-root /data/nafisazad/lora-div/long_context [--max-evals 1]
The run list has one run ID per line; the reference run (ref_<hash>) contributes its eval/step_0.
Tests: tests/test_long_context.py.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from loradiv import diversity
from loradiv.evaluate import write_parquet
from loradiv.utils import atomic_path, atomic_write_json

# Pinned on 2026-11-25 from the Hugging Face API (sha of main). Both load natively (no trust_remote_code) and are
# Apache-2.0. No prompt: Qwen3-Embedding's default is its "document" mode (empty prompt), used for every text,
# which keeps the similarity symmetric. max_seq_length: the longest response is 1,024 Qwen2.5 tokens (1,029 in
# Qwen3's tokenizer), but the ModernBERT tokenizer split one step-0 response into 2,101 tokens (timing job 636255),
# so gte uses its native 8,192.
MODELS = {
    "gte": {"model": "Alibaba-NLP/gte-modernbert-base", "revision": "e7f32e3c00f91d699e8c43b53106206bcc72bb22",
            "dtype": "float32", "max_seq_length": 8192, "batch_size": 32},
    "qwen3": {"model": "Qwen/Qwen3-Embedding-0.6B", "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
              "dtype": "bfloat16", "max_seq_length": 2048, "batch_size": 32},
}
KEY_COLS = ["prompt_id", "sample_idx"]


def read_run_list(path):
    """Run IDs, one per line; blank lines and # comments are skipped."""
    return [line.split()[0] for line in Path(path).read_text().splitlines() if line.strip() and not line.startswith("#")]


def eval_steps(run_dir):
    """[(step, eval dir)] of a run, sorted by step."""
    dirs = [(int(p.name.split("_")[1]), p) for p in (Path(run_dir) / "eval").glob("step_*") if p.is_dir()]
    return sorted(dirs)


def per_prompt_table(gens, emb, key, n_over_max):
    """One row per prompt: cosine distance and Vendi on the given embeddings. Rows of gens and emb line up."""
    rows = []
    for pid, idx in gens.groupby("prompt_id", sort=True).indices.items():
        e = emb[idx].astype(np.float64)
        rows.append({"prompt_id": pid, f"cosine_distance_{key}": diversity.mean_pairwise_cosine_distance(e),
                     f"vendi_{key}": diversity.vendi_score(e), "n_over_max": int(n_over_max[idx].sum())})
    return pd.DataFrame(rows)


def load_model(key):
    import torch
    from sentence_transformers import SentenceTransformer
    spec = MODELS[key]
    model = SentenceTransformer(spec["model"], revision=spec["revision"], device="cuda",
                                model_kwargs={"torch_dtype": getattr(torch, spec["dtype"])})
    model.max_seq_length = spec["max_seq_length"]
    return model


def embed_step(model, key, eval_dir, out_dir):
    """Embed one checkpoint's responses and write its outputs. Returns the meta dict."""
    spec = MODELS[key]
    t0 = time.time()
    gens = pd.read_parquet(eval_dir / "generations.parquet").sort_values(KEY_COLS).reset_index(drop=True)
    texts = list(gens["response_text"])
    n_tokens = np.array([len(ids) for ids in model.tokenizer(texts, add_special_tokens=True)["input_ids"]])
    n_over_max = n_tokens > spec["max_seq_length"]
    emb = model.encode(texts, batch_size=spec["batch_size"], convert_to_numpy=True, normalize_embeddings=False)
    emb = emb.astype(np.float32)
    if not np.isfinite(emb).all():
        raise ValueError(f"{eval_dir}: non-finite embeddings")
    table = per_prompt_table(gens, emb, key, n_over_max)
    out_dir.mkdir(parents=True, exist_ok=True)
    with atomic_path(out_dir / "embeddings.npy") as tmp:
        with open(tmp, "wb") as f:
            np.save(f, emb.astype(np.float16))
    write_parquet(out_dir / "embeddings_index.parquet", gens[KEY_COLS].assign(row=np.arange(len(gens))))
    write_parquet(out_dir / "metrics_per_prompt.parquet", table)
    meta = {"model": spec["model"], "revision": spec["revision"], "dtype": spec["dtype"],
            "max_seq_length": spec["max_seq_length"], "n_samples": len(texts),
            "n_over_max": int(n_over_max.sum()), "max_tokens": int(n_tokens.max()),
            "mean_tokens": float(n_tokens.mean()), "seconds": round(time.time() - t0, 1),
            "source": str(eval_dir / "generations.parquet")}
    atomic_write_json(out_dir / "meta.json", meta)          # written last: marks the step as done
    return meta


def work_items(run_ids, runs_dir, shard=0, num_shards=1):
    """[(run_id, step, eval dir)] for this shard: every checkpoint of the run list, taken round-robin, so that
    shards get a similar mix of short (early) and long (late) checkpoints."""
    items = [(run_id, step, eval_dir) for run_id in run_ids for step, eval_dir in eval_steps(Path(runs_dir) / run_id)]
    return items[shard::num_shards]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--key", required=True, choices=sorted(MODELS))
    parser.add_argument("--run-list", required=True)
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--max-evals", type=int, default=None, help="stop after this many new evaluations (timing)")
    parser.add_argument("--shard", type=int, default=0, help="this task's share of the checkpoints (0-based)")
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    assert 0 <= args.shard < args.num_shards
    items = work_items(read_run_list(args.run_list), args.runs_dir, args.shard, args.num_shards)
    model = load_model(args.key)
    print(json.dumps({"key": args.key, "shard": args.shard, "num_shards": args.num_shards, "n_items": len(items),
                      **MODELS[args.key]}))
    done = 0
    for run_id, step, eval_dir in items:
        out_dir = Path(args.out_root) / args.key / run_id / f"step_{step}"
        if (out_dir / "meta.json").exists():
            continue
        meta = embed_step(model, args.key, eval_dir, out_dir)
        print(f"{run_id} step {step}: {meta['seconds']} s, {meta['n_over_max']} over max, "
              f"max {meta['max_tokens']} tokens", flush=True)
        done += 1
        if args.max_evals is not None and done >= args.max_evals:
            print(f"stopped after {done} evaluations (--max-evals)")
            return
    print(f"done: {done} new evaluations")


if __name__ == "__main__":
    main()
