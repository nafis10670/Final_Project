"""Data files: training subset, validation set, evaluation prompts, and the leakage check.

Command line (run from the repo root; downloads the datasets and the tokenizer):
    python -m loradiv.data subsets    --config configs/base.yaml   # D16 filter, then 10k train + 500 val
    python -m loradiv.data candidates --config configs/base.yaml   # D20 review file for Nafis
    python -m loradiv.data extend     --config configs/base.yaml   # grow that file to n_candidates, keeping its rows
    python -m loradiv.data finalize   --config configs/base.yaml   # 100 NoveltyBench + 100 accepted UF prompts
    python -m loradiv.data leakage    --config configs/base.yaml   # D19 exact + embedding check

All prompts are formatted as one user turn with the model's chat template (D24). With Qwen2.5 the
template adds its default system message, so the token counts here include it.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from loradiv.utils import (atomic_write_json, atomic_write_text, file_sha256, load_config, load_tokenizer,
                           pinned_revision, resolve_config)


# ---------------------------------------------------------------- shared helpers

def normalize_text(text):
    """Lowercase and collapse all whitespace to single spaces (used for exact-match comparison)."""
    return " ".join(text.lower().split())


def chat_token_ids(tokenizer, messages, add_generation_prompt=False):
    """Token IDs of `messages` with the chat template applied, as a plain list of ints.

    transformers v5 returns a BatchEncoding dict from apply_chat_template by default, and len() of that
    dict is its number of keys (2), not the number of tokens. return_dict=False asks for the plain list
    in both v4 and v5; the check below fails loudly if a version still returns something else.
    """
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tokenize=True,
                                        return_dict=False)
    if not (isinstance(ids, list) and all(isinstance(i, int) for i in ids)):
        raise TypeError(f"apply_chat_template returned {type(ids).__name__}, expected a list of token IDs")
    return ids


def prompt_token_ids(tokenizer, prompt):
    """Token IDs of `prompt` as one user turn, with the generation prompt (assistant header) appended."""
    return chat_token_ids(tokenizer, [{"role": "user", "content": prompt}], add_generation_prompt=True)


def conversation_length(tokenizer, messages):
    """Number of tokens in a full (user, assistant) conversation with the chat template applied."""
    return len(chat_token_ids(tokenizer, messages))


def write_jsonl(path, rows):
    """Write a list of dicts as JSON lines, atomically."""
    atomic_write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def read_jsonl(path):
    """Read a JSON-lines file into a list of dicts."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- training subset and validation set

def filter_pairs(rows, tokenizer, max_length, max_prompt_length):
    """Apply the D16 filter to UltraFeedback preference rows.

    Each row needs: prompt_id, prompt, chosen, rejected (message lists), score_chosen, score_rejected.
    Drops a row if its prompt_id occurs on more than one row of `rows` (every such row is dropped, so each
    kept ID names exactly one pair), its scores tie, its prompt is longer than max_prompt_length, or prompt
    plus chosen or rejected response is longer than max_length. Rules are checked in that order and each
    dropped row is counted once, under the first rule it fails.
    Returns (kept prompt_ids, counts per rule).
    """
    id_counts = Counter(row["prompt_id"] for row in rows)
    counts = {"total": 0, "duplicate_prompt_id": 0, "tied_scores": 0, "prompt_too_long": 0, "pair_too_long": 0,
              "kept": 0}
    kept = []
    for row in rows:
        counts["total"] += 1
        if id_counts[row["prompt_id"]] > 1:
            counts["duplicate_prompt_id"] += 1
            continue
        if row["score_chosen"] == row["score_rejected"]:
            counts["tied_scores"] += 1
            continue
        if len(prompt_token_ids(tokenizer, row["prompt"])) > max_prompt_length:
            counts["prompt_too_long"] += 1
            continue
        longest = max(conversation_length(tokenizer, row["chosen"]),
                      conversation_length(tokenizer, row["rejected"]))
        if longest > max_length:
            counts["pair_too_long"] += 1
            continue
        kept.append(row["prompt_id"])
        counts["kept"] += 1
    return kept, counts


def draw_subsets(ids, subset_size, val_size, seed):
    """Shuffle `ids` with `seed`; return (first subset_size, next val_size). Disjoint by construction."""
    ids = sorted(ids)  # fixed starting order, so the result depends only on the set of IDs and the seed
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate example IDs")
    if subset_size + val_size > len(ids):
        raise ValueError(f"need {subset_size + val_size} examples, only {len(ids)} passed the filter")
    order = np.random.default_rng(seed).permutation(len(ids))
    shuffled = [ids[i] for i in order]
    return shuffled[:subset_size], shuffled[subset_size:subset_size + val_size]


# ---------------------------------------------------------------- evaluation prompts

def keyword_candidates(rows, keywords, n_candidates, seed, tokenizer=None, max_prompt_length=None,
                       exclude_texts=()):
    """D20: UltraFeedback test prompts that contain a keyword as a whole word, in a seeded random order.

    Whole-word matching means "write" matches "Write a poem" but not "rewrite this".
    Prompts longer than max_prompt_length tokens, and prompts equal (after normalize_text) to any
    of `exclude_texts`, are skipped. Returns up to n_candidates rows with accept = None for review.
    """
    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in keywords) + r")\b", re.IGNORECASE)
    excluded = {normalize_text(t) for t in exclude_texts}
    seen = set()
    matches = []
    for row in rows:
        norm = normalize_text(row["prompt"])
        if norm in seen or norm in excluded or not pattern.search(row["prompt"]):
            continue
        if tokenizer is not None and len(prompt_token_ids(tokenizer, row["prompt"])) > max_prompt_length:
            continue
        seen.add(norm)
        matches.append({"prompt_id": f"uf_{row['prompt_id']}", "source": "ultrafeedback_test_prefs",
                        "prompt": row["prompt"], "accept": None})
    matches.sort(key=lambda r: r["prompt_id"])
    order = np.random.default_rng(seed).permutation(len(matches))
    return [matches[i] for i in order[:n_candidates]]


def extend_candidates(existing, fresh):
    """Return `existing` plus the rows of `fresh` beyond len(existing), checking that `fresh` starts with `existing`.

    keyword_candidates takes the first n rows of one seeded order, so a larger n gives the same first rows
    (the check makes sure of it). Existing rows, including any "accept" values, are kept unchanged.
    """
    if [r["prompt_id"] for r in fresh[:len(existing)]] != [r["prompt_id"] for r in existing]:
        raise ValueError("the larger candidate list does not start with the existing candidates")
    return existing + fresh[len(existing):]


def select_accepted(candidates, n_select):
    """Return the first n_select candidates (in file order) that Nafis marked accept = true."""
    accepted = [c for c in candidates if c.get("accept") is True]
    if len(accepted) < n_select:
        unreviewed = sum(c.get("accept") is None for c in candidates)
        raise ValueError(f"only {len(accepted)} accepted, need {n_select} ({unreviewed} rows not reviewed yet)")
    return [{"prompt_id": c["prompt_id"], "source": c["source"], "prompt": c["prompt"]}
            for c in accepted[:n_select]]


def noveltybench_prompts(rows):
    """Convert NoveltyBench curated rows (id, prompt) to eval-prompt records."""
    return [{"prompt_id": f"nb_{r['id']}", "source": "noveltybench_curated", "prompt": r["prompt"]} for r in rows]


# ---------------------------------------------------------------- leakage check

def leakage_check(eval_prompts, train_prompts, embed_fn, threshold):
    """D19: compare every eval prompt with every training prompt.

    eval_prompts: list of {"prompt_id", "prompt"}; train_prompts: dict prompt_id -> prompt text.
    embed_fn: function from a list of texts to an (n, d) array of embeddings.
    Returns a report with exact matches (after normalize_text) and pairs with cosine >= threshold.
    """
    train_ids = list(train_prompts)
    train_texts = [train_prompts[i] for i in train_ids]
    norm_to_train = {}
    for tid, text in zip(train_ids, train_texts):
        norm_to_train.setdefault(normalize_text(text), tid)

    exact = [{"eval_id": p["prompt_id"], "train_id": norm_to_train[normalize_text(p["prompt"])]}
             for p in eval_prompts if normalize_text(p["prompt"]) in norm_to_train]

    def unit(x):
        x = np.asarray(x, dtype=np.float64)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    eval_emb = unit(embed_fn([p["prompt"] for p in eval_prompts]))
    train_emb = unit(embed_fn(train_texts))
    sims = eval_emb @ train_emb.T
    flagged = []
    for i, j in zip(*np.nonzero(sims >= threshold)):
        flagged.append({"eval_id": eval_prompts[i]["prompt_id"], "train_id": train_ids[j],
                        "cosine": round(float(sims[i, j]), 4),
                        "eval_prompt": eval_prompts[i]["prompt"], "train_prompt": train_texts[j]})
    flagged.sort(key=lambda f: -f["cosine"])
    return {"n_eval": len(eval_prompts), "n_train": len(train_ids), "threshold": threshold,
            "n_exact": len(exact), "exact_matches": exact,
            "n_flagged": len(flagged), "flagged_pairs": flagged,
            "max_cosine_per_eval": {eval_prompts[i]["prompt_id"]: round(float(sims[i].max()), 4)
                                    for i in range(len(eval_prompts))}}


# ---------------------------------------------------------------- command line

def _load_split(name, split, revision):
    """Load a Hugging Face dataset split as a list of dicts."""
    from datasets import load_dataset
    return list(load_dataset(name, split=split, revision=revision))


def _tokenizer(cfg):
    return load_tokenizer(cfg["model"])   # P28, P29: no change for Qwen


def cmd_subsets(cfg):
    d, t = cfg["data"], cfg["training"]
    for path in (d["train_subset_ids"], d["val_ids"]):
        if Path(path).exists():
            raise SystemExit(f"{path} exists; every run depends on it. Not overwriting.")
    rows = _load_split(d["dataset"], d["train_split"], d["dataset_revision"])
    kept, counts = filter_pairs(rows, _tokenizer(cfg), t["max_length"], t["max_prompt_length"])
    train_ids, val_ids = draw_subsets(kept, d["subset_size"], d["val_size"], d["data_seed"])
    meta = {"dataset": d["dataset"], "revision": d["dataset_revision"], "split": d["train_split"],
            "data_seed": d["data_seed"], "model_for_token_counts": cfg["model"]["name"],
            "max_length": t["max_length"], "max_prompt_length": t["max_prompt_length"], "filter_counts": counts}
    atomic_write_json(d["train_subset_ids"], {**meta, "ids": train_ids})
    atomic_write_json(d["val_ids"], {**meta, "ids": val_ids})
    print(json.dumps(counts, indent=2))


def _uf_candidates(cfg):
    """The first n_candidates UltraFeedback eval candidates (D20), in their seeded order."""
    d = cfg["data"]
    nb = noveltybench_prompts(_load_split(d["noveltybench"]["dataset"], d["noveltybench"]["split"],
                                          d["noveltybench"]["revision"]))
    rows = _load_split(d["dataset"], d["eval_split"], d["dataset_revision"])
    return keyword_candidates(rows, d["uf_eval"]["keywords"], d["uf_eval"]["n_candidates"], d["data_seed"],
                              tokenizer=_tokenizer(cfg), max_prompt_length=cfg["training"]["max_prompt_length"],
                              exclude_texts=[p["prompt"] for p in nb])


def cmd_candidates(cfg):
    path = cfg["data"]["uf_eval"]["candidates_file"]
    if Path(path).exists():
        raise SystemExit(f"{path} exists; it may hold Nafis's review. Not overwriting (use `extend`).")
    cands = _uf_candidates(cfg)
    write_jsonl(path, cands)
    print(f"wrote {len(cands)} candidates to {path}")


def cmd_extend(cfg):
    """Grow the existing candidates file to n_candidates rows, keeping every existing row unchanged."""
    path = cfg["data"]["uf_eval"]["candidates_file"]
    existing = read_jsonl(path)
    if cfg["data"]["uf_eval"]["n_candidates"] <= len(existing):
        raise SystemExit(f"{path} already has {len(existing)} rows; raise data.uf_eval.n_candidates first.")
    extended = extend_candidates(existing, _uf_candidates(cfg))
    write_jsonl(path, extended)
    print(f"extended {path} from {len(existing)} to {len(extended)} candidates")


def cmd_finalize(cfg):
    d = cfg["data"]
    nb = noveltybench_prompts(_load_split(d["noveltybench"]["dataset"], d["noveltybench"]["split"],
                                          d["noveltybench"]["revision"]))
    uf = select_accepted(read_jsonl(d["uf_eval"]["candidates_file"]), d["uf_eval"]["n_select"])
    write_jsonl(d["eval_prompts"], nb + uf)
    print(f"wrote {len(nb) + len(uf)} prompts; sha256 {file_sha256(d['eval_prompts'])}")


def cmd_leakage(cfg):
    from sentence_transformers import SentenceTransformer
    d = cfg["data"]
    rows = _load_split(d["dataset"], d["train_split"], d["dataset_revision"])
    by_id = {r["prompt_id"]: r["prompt"] for r in rows}
    with open(d["train_subset_ids"]) as f:
        train_ids = json.load(f)["ids"]
    with open(d["val_ids"]) as f:
        train_ids += json.load(f)["ids"]
    model = SentenceTransformer(cfg["embeddings"]["model"],
                                revision=pinned_revision(cfg["embeddings"]["model"], cfg["embeddings"]["revision"]))
    report = leakage_check(read_jsonl(d["eval_prompts"]), {i: by_id[i] for i in train_ids},
                           lambda texts: model.encode(texts, batch_size=64, show_progress_bar=True),
                           d["leakage"]["embedding_threshold"])
    report["eval_prompts_sha256"] = file_sha256(d["eval_prompts"])
    report["embedding_model"] = cfg["embeddings"]["model"]
    atomic_write_json(d["leakage"]["report_file"], report)
    print(f"exact matches: {report['n_exact']}, flagged pairs: {report['n_flagged']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["subsets", "candidates", "extend", "finalize", "leakage"])
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    cfg = resolve_config(load_config(args.config))
    {"subsets": cmd_subsets, "candidates": cmd_candidates, "extend": cmd_extend,
     "finalize": cmd_finalize, "leakage": cmd_leakage}[args.command](cfg)


if __name__ == "__main__":
    main()
