"""Prompt overlap between our data files and a model's own post-training data (docs/decisions_paper.md P39, P40).

Command line (on a compute node; reads a dataset already in the Hugging Face cache):
    python -m loradiv.check_overlap --config configs/paper/o1b_base.yaml \
        --dataset allenai/olmo-2-0425-1b-preference-mix --revision <sha> --out <dir>

For our 10k training prompts, 500 validation prompts and 200 eval prompts, it counts how many appear in the
external dataset, by two rules on normalized text (lowercase, whitespace collapsed; data.normalize_text):
  exact:  the normalized prompt equals the normalized first user turn of an external pair;
  prefix: the first 100 normalized characters are equal (a looser signal for small edits).
Counts are also split by the external dataset's `source` column. Writes <dir>/overlap.json.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from loradiv.data import normalize_text, read_jsonl
from loradiv.utils import atomic_write_json, load_config, resolve_config

PREFIX_CHARS = 100


def first_user_turn(messages):
    """Content of the first user message in a chat message list, or None."""
    for m in messages:
        if m["role"] == "user":
            return m["content"]
    return None


def external_prompts(dataset, revision):
    """{normalized prompt: Counter of sources} and the same keyed by prefix, from the cached parquet files.

    The conversation column is `chosen` (preference data) or `messages` (SFT data, P40).
    """
    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download(dataset, repo_type="dataset", revision=revision))
    full, prefix, n = {}, {}, 0
    for f in sorted(root.glob("data/*.parquet")):
        names = pq.read_schema(f).names
        column = "chosen" if "chosen" in names else "messages"
        df = pd.read_parquet(f, columns=[column, "source"])
        for msgs, source in zip(df[column], df["source"]):
            text = first_user_turn(msgs)
            if text is None:
                continue
            n += 1
            key = normalize_text(text)
            full.setdefault(key, Counter())[source] += 1
            prefix.setdefault(key[:PREFIX_CHARS], Counter())[source] += 1
    return full, prefix, n


def our_prompts(cfg):
    """{set name: list of (id, prompt text)} for train, val and the eval prompts (split by eval source)."""
    from datasets import load_dataset
    d = cfg["data"]
    rows = load_dataset(d["dataset"], split=d["train_split"], revision=d["dataset_revision"])
    by_id = {r["prompt_id"]: r["prompt"] for r in rows}
    out = {}
    for name, path in (("train", d["train_subset_ids"]), ("val", d["val_ids"])):
        out[name] = [(pid, by_id[pid]) for pid in json.loads(Path(path).read_text())["ids"]]
    for r in read_jsonl(d["eval_prompts"]):
        out.setdefault(f"eval_{r['source']}", []).append((r["prompt_id"], r["prompt"]))
    return out


def count(ours, full, prefix):
    """Overlap counts per set, with sources and a few example IDs."""
    result = {}
    for name, items in ours.items():
        exact_ids, prefix_ids, sources = [], [], Counter()
        for pid, text in items:
            key = normalize_text(text)
            if key in full:
                exact_ids.append(pid)
                sources.update(full[key].keys())
            elif key[:PREFIX_CHARS] in prefix:
                prefix_ids.append(pid)
        result[name] = {"n": len(items), "exact": len(exact_ids), "exact_rate": len(exact_ids) / len(items),
                        "prefix_only": len(prefix_ids), "exact_by_source": dict(sources.most_common()),
                        "exact_examples": exact_ids[:5], "prefix_examples": prefix_ids[:5]}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cfg = resolve_config(load_config(args.config))
    full, prefix, n_external = external_prompts(args.dataset, args.revision)
    report = {"dataset": args.dataset, "revision": args.revision, "n_external_pairs": n_external,
              "n_external_unique_prompts": len(full), "prefix_chars": PREFIX_CHARS,
              "overlap": count(our_prompts(cfg), full, prefix)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out / "overlap.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
