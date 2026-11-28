"""Tokenization check for a new model family (docs/decisions_paper.md P28 to P31). CPU only; no training step.

Command line (on a compute node; the login node cannot import NumPy):
    python -m loradiv.check_tokenization --config configs/paper/l1b_base.yaml --out <dir> [--n-trl-pairs 8]

Writes <dir>/tokenization.json with three parts:
  1. eval_prompts: the 200 eval prompts with the policy tokenizer: one BOS each, the fixed template date (P28) in
     every prompt, prompt lengths against max_prompt_length.
  2. lengths (P30): the 10k training and 500 validation pairs with this tokenizer, counted by the D16 rules
     (prompt longer than max_prompt_length; prompt plus chosen or rejected longer than max_length). The D16 filter
     used the Qwen tokenizer, so these counts are the truncation the new family sees.
  3. trl: the first n pairs as TRL's DPOTrainer tokenizes them: one BOS, prompt tokens equal to the eval-side
     prompt tokens, each response ending in exactly one EOS token, and no pad token inside any sequence (P29).
The job fails (exit 1) if a check in parts 1 or 3 fails; part 2 is a count to report, not a check.
"""

import argparse
import json
import sys
from pathlib import Path

from loradiv.data import conversation_length, prompt_token_ids, read_jsonl
from loradiv.utils import atomic_write_json, load_config, load_tokenizer, resolve_config


def eval_prompt_part(tok, cfg):
    """Check 1: BOS count, fixed date and lengths of the eval prompts."""
    date = cfg["model"].get("chat_template_date")
    rows = read_jsonl(cfg["data"]["eval_prompts"])
    lengths, bad_bos, bad_date = [], [], []
    for r in rows:
        ids = prompt_token_ids(tok, r["prompt"])
        lengths.append(len(ids))
        if ids.count(tok.bos_token_id) != 1:
            bad_bos.append(r["prompt_id"])
        if date is not None and f"Today Date: {date}" not in tok.decode(ids):
            bad_date.append(r["prompt_id"])
    limit = cfg["training"]["max_prompt_length"]
    return {"n": len(rows), "bad_bos": bad_bos, "bad_date": bad_date, "max_tokens": max(lengths),
            "over_max_prompt_length": sum(n > limit for n in lengths),
            "example": tok.decode(prompt_token_ids(tok, rows[0]["prompt"]))}


def length_part(tok, cfg):
    """Count 2 (P30): pairs that the D16 length rules would drop with this tokenizer."""
    from datasets import load_dataset
    d, t = cfg["data"], cfg["training"]
    rows = load_dataset(d["dataset"], split=d["train_split"], revision=d["dataset_revision"])
    by_id = {r["prompt_id"]: r for r in rows}
    out = {}
    for name, path in (("train", d["train_subset_ids"]), ("val", d["val_ids"])):
        ids = json.loads(Path(path).read_text())["ids"]
        prompt_long = pair_long = 0
        longest = 0
        for pid in ids:
            row = by_id[pid]
            if len(prompt_token_ids(tok, row["prompt"])) > t["max_prompt_length"]:
                prompt_long += 1
            n = max(conversation_length(tok, row["chosen"]), conversation_length(tok, row["rejected"]))
            longest = max(longest, n)
            pair_long += n > t["max_length"]
        out[name] = {"n": len(ids), "prompt_over_max_prompt_length": prompt_long,
                     "pair_over_max_length": pair_long, "pair_over_max_length_rate": pair_long / len(ids),
                     "longest_pair_tokens": longest}
    return out


def trl_part(tok, cfg, n_pairs, out_dir):
    """Check 3: TRL's tokenized rows for the first n training pairs (LoRA config; the model loads on CPU)."""
    from loradiv.train import build_trainer, load_pairs
    train_ds, val_ds = load_pairs(cfg)
    train_ds = train_ds.select(range(n_pairs))
    val_ds = val_ds.select(range(min(n_pairs, len(val_ds))))
    trainer = build_trainer(cfg, out_dir / "trl_scratch", train_ds, val_ds)
    pad, eos = tok.pad_token_id, tok.eos_token_id
    keys = sorted(trainer.train_dataset.column_names)
    # TRL 1.16 columns: prompt_ids, then chosen_ids and rejected_ids, which hold the response tokens only.
    needed = {"prompt_ids", "chosen_ids", "rejected_ids"}
    if not needed <= set(keys):
        return {"keys": keys, "error": f"expected columns {sorted(needed)}; inspect `keys` and adapt this check"}
    rows = []
    for i, row in enumerate(trainer.train_dataset):
        expected_prompt = prompt_token_ids(tok, train_ds[i]["prompt"][0]["content"])
        p = list(row["prompt_ids"])
        rec = {"prompt_equals_eval_side": p == expected_prompt}
        for side in ("chosen", "rejected"):
            r = list(row[f"{side}_ids"])
            full = p + r
            # P37: OLMo 2 uses one token as BOS and EOS, so the final EOS is not counted as a BOS.
            body = full[:-1] if r and r[-1] == eos else full
            rec[f"{side}_bos_count"] = body.count(tok.bos_token_id)
            rec[f"{side}_ends_with_eos"] = len(r) > 0 and r[-1] == eos
            rec[f"{side}_double_eos"] = len(r) > 1 and r[-2] == eos and r[-1] == eos
            rec[f"{side}_has_pad"] = pad in full
        rows.append(rec)
    return {"keys": keys, "eos_token": tok.eos_token, "pad_token": tok.pad_token, "pad_token_id": pad,
            "rows": rows, "example_chosen_tail": tok.decode(list(trainer.train_dataset[0]["chosen_ids"])[-8:])}


def failures(report):
    """Every failed check in parts 1 and 3, as readable strings."""
    out = []
    e = report["eval_prompts"]
    if e["bad_bos"]:
        out.append(f"eval prompts without exactly one BOS: {e['bad_bos'][:5]}")
    if e["bad_date"]:
        out.append(f"eval prompts without the fixed date: {e['bad_date'][:5]}")
    t = report["trl"]
    if "error" in t:
        out.append(t["error"])
        return out
    for i, r in enumerate(t["rows"]):
        for side in ("chosen", "rejected"):
            if r[f"{side}_bos_count"] != 1:
                out.append(f"TRL pair {i} {side}: {r[f'{side}_bos_count']} BOS tokens")
            if not r[f"{side}_ends_with_eos"]:
                out.append(f"TRL pair {i} {side}: response does not end with {t['eos_token']}")
            if r[f"{side}_double_eos"]:
                out.append(f"TRL pair {i} {side}: response ends with two {t['eos_token']} tokens")
            if r[f"{side}_has_pad"]:
                out.append(f"TRL pair {i} {side}: pad token inside the sequence")
        if not r["prompt_equals_eval_side"]:
            out.append(f"TRL pair {i}: prompt tokens differ from the eval-side prompt tokens")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-trl-pairs", type=int, default=8)
    args = parser.parse_args()

    cfg = resolve_config(load_config(args.config))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(cfg["model"])
    report = {"config": args.config, "model": cfg["model"]}
    report["eval_prompts"] = eval_prompt_part(tok, cfg)
    report["lengths"] = length_part(tok, cfg)
    report["trl"] = trl_part(tok, cfg, args.n_trl_pairs, out_dir)
    report["failures"] = failures(report)
    atomic_write_json(out_dir / "tokenization.json", report)
    print(json.dumps({k: report[k] for k in ("eval_prompts", "lengths", "failures")}, indent=2))
    sys.exit(1 if report["failures"] else 0)


if __name__ == "__main__":
    main()
