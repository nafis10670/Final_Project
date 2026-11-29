"""Degenerate samples and the filtered diversity metric (docs/decisions_paper.md P36, P45). CPU only, from saved files.

Command line (one evaluated checkpoint; reads generations.parquet, logprobs.parquet, embeddings.npy):
    python -m loradiv.degeneration --eval-dir <run>/eval/step_<k> --out <dir> [--sheet]

Rule (P35, P36): a sample is degenerate if any window of WINDOW consecutive response tokens has a mean
policy log-prob below THRESHOLD. A response shorter than WINDOW tokens is never flagged.

Outputs in <dir> (new files only; an existing file is never overwritten):
  degeneration.parquet             one row per sample: the lowest window mean, its start token, the flag
  degeneration_per_prompt.parquet  one row per prompt: n_clean and cosine_distance_v2
  degeneration.json                degenerate_rate and counts for this checkpoint
  inspection.md (with --sheet)     flagged and unflagged samples for a manual check of the rule

Sampling stays frozen, so KL, reward and every `_v1` metric still use all samples (P36). Only
cosine_distance_v2 drops degenerate samples. It is not in diversity.METRICS, because it needs the flags as
well as the embeddings; evaluate.py does not compute it.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from loradiv.diversity import mean_pairwise_cosine_distance
from loradiv.utils import atomic_write_json

WINDOW = 32          # tokens (P35)
THRESHOLD = -6.0     # mean policy log-prob per token over the window (P35)
MIN_CLEAN = 4        # k: a prompt enters a v2 comparison only with >= k clean samples at every checkpoint (P45)


def lowest_window_mean(token_logps, window=WINDOW):
    """(lowest mean over all windows of `window` consecutive tokens, start index of that window).

    Returns (NaN, -1) for a response shorter than `window` tokens.
    """
    t = np.asarray(token_logps, dtype=np.float64)
    if t.size < window:
        return float("nan"), -1
    c = np.concatenate([[0.0], np.cumsum(t)])
    means = (c[window:] - c[:-window]) / window   # means[i] = mean of t[i : i + window]
    i = int(np.argmin(means))
    return float(means[i]), i


def is_degenerate(token_logps, window=WINDOW, threshold=THRESHOLD):
    """True if some window of `window` tokens has a mean log-prob below `threshold`."""
    low, _ = lowest_window_mean(token_logps, window)
    return bool(low < threshold)   # NaN < x is False: short responses are not flagged


def flag_samples(lps, window=WINDOW, threshold=THRESHOLD):
    """Per-sample table from a logprobs.parquet frame (policy per-token log-probs)."""
    lows = [lowest_window_mean(t, window) for t in lps["token_logp_policy"]]
    out = lps[["prompt_id", "sample_idx", "n_tokens"]].copy()
    out["lowest_window_mean"] = [x[0] for x in lows]
    out["window_start"] = [x[1] for x in lows]
    out["degenerate"] = out["lowest_window_mean"] < threshold
    return out


def cosine_distance_v2(embeddings, degenerate):
    """cosine_distance_v1 over the non-degenerate samples of one prompt. NaN for fewer than 2 clean samples."""
    clean = ~np.asarray(degenerate, dtype=bool)
    if clean.sum() < 2:
        return float("nan")
    return mean_pairwise_cosine_distance(np.asarray(embeddings)[clean])


def per_prompt_v2(flags, emb):
    """One row per prompt: n_clean and cosine_distance_v2. `flags` and `emb` rows are in the same order."""
    rows = []
    for pid, idx in flags.groupby("prompt_id", sort=True).indices.items():
        deg = flags["degenerate"].to_numpy()[idx]
        rows.append({"prompt_id": pid, "n_samples": len(idx), "n_clean": int((~deg).sum()),
                     "cosine_distance_v2": cosine_distance_v2(emb[idx], deg)})
    return pd.DataFrame(rows)


def shared_prompts(per_prompt_tables, k=MIN_CLEAN):
    """Prompt IDs with at least k clean samples in every table (every checkpoint of every run in a comparison)."""
    keep = None
    for t in per_prompt_tables:
        ids = set(t.loc[t["n_clean"] >= k, "prompt_id"])
        keep = ids if keep is None else keep & ids
    return sorted(keep or [])


def load_eval_dir(eval_dir):
    """Generations, log-probs and embeddings of one checkpoint, sorted by (prompt_id, sample_idx)."""
    eval_dir = Path(eval_dir)
    key = ["prompt_id", "sample_idx"]
    gens = pd.read_parquet(eval_dir / "generations.parquet").sort_values(key).reset_index(drop=True)
    lps = pd.read_parquet(eval_dir / "logprobs.parquet").sort_values(key).reset_index(drop=True)
    if not (lps[key].to_numpy() == gens[key].to_numpy()).all():
        raise ValueError("generations and logprobs do not line up by (prompt_id, sample_idx)")
    emb = None
    if (eval_dir / "embeddings.npy").exists():
        index = pd.read_parquet(eval_dir / "embeddings_index.parquet").sort_values(key)
        emb = np.load(eval_dir / "embeddings.npy").astype(np.float64)[index["row"].to_numpy()]
    return gens, lps, emb


def summary(flags):
    """Checkpoint-level counts: degenerate_rate and how the flags spread over prompts."""
    per_prompt = flags.groupby("prompt_id")["degenerate"].sum()
    return {"window": WINDOW, "threshold": THRESHOLD, "n_samples": len(flags),
            "degenerate_rate": float(flags["degenerate"].mean()),
            "n_degenerate": int(flags["degenerate"].sum()),
            "n_prompts_with_degenerate": int((per_prompt > 0).sum()),
            "max_degenerate_per_prompt": int(per_prompt.max()),
            "n_shorter_than_window": int((flags["n_tokens"] < WINDOW).sum())}


def _snippet(text, n_tokens, start, chars=700):
    """About `chars` characters of `text` around token `start` (position mapped by token fraction; approximate)."""
    if start < 0 or len(text) <= chars:
        return text[:chars]
    centre = int(len(text) * (start + WINDOW / 2) / max(n_tokens, 1))
    lo = max(0, min(len(text) - chars, centre - chars // 2))
    return ("..." if lo > 0 else "") + text[lo:lo + chars] + ("..." if lo + chars < len(text) else "")


def inspection_sheet(gens, flags, lps, n_flagged=50, n_clean=40, n_short=10, seed=0):
    """Markdown sheet for the manual check of the rule (P36): random flagged, unflagged and short samples.

    The order inside the sheet is shuffled and the flag is shown at the end of each entry, so the reader can
    judge a sample before seeing its label.
    """
    rng = np.random.default_rng(seed)
    long_clean = flags.index[(~flags["degenerate"]) & (flags["n_tokens"] >= WINDOW)]
    short = flags.index[flags["n_tokens"] < WINDOW]
    flagged = flags.index[flags["degenerate"]]
    picks = []
    for group, pool, n in (("flagged", flagged, n_flagged), ("unflagged", long_clean, n_clean),
                           ("short", short, n_short)):
        picks += [(group, int(i)) for i in rng.choice(pool, size=min(n, len(pool)), replace=False)]
    order = rng.permutation(len(picks))
    lines = ["# Degeneration rule: inspection sheet", "",
             f"Rule: some window of {WINDOW} response tokens has a mean policy log-prob below {THRESHOLD}. "
             f"Responses under {WINDOW} tokens are never flagged.", "",
             "For each entry, write G (gibberish or broken text) or OK before you read the label line.", ""]
    for n, j in enumerate(order, 1):
        group, i = picks[j]
        f, g = flags.loc[i], gens.loc[i]
        mean_lp = float(np.mean(lps.loc[i, "token_logp_policy"])) if f["n_tokens"] else float("nan")
        where = (f"lowest window at token {f['window_start']} of {f['n_tokens']}; text shown near it (approximate)"
                 if f["degenerate"] else f"{f['n_tokens']} tokens")
        lines += [f"## {n}. `{f['prompt_id']}` sample {f['sample_idx']}", "", f"_{where}_", "", "```text",
                  _snippet(g["response_text"], f["n_tokens"], f["window_start"] if f["degenerate"] else -1),
                  "```", "", f"Your call: ____  |  label: **{group}**, lowest window mean "
                  f"{f['lowest_window_mean']:.2f}, mean token log-prob {mean_lp:.2f}, finish {g['finish_reason']}", ""]
    return "\n".join(lines)


def _write_new(path, write):
    """Call write(path) only if the file does not exist yet (run outputs are write-once)."""
    if path.exists():
        raise FileExistsError(f"{path} exists; write to a new --out directory")
    write(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sheet", action="store_true", help="also write inspection.md")
    args = parser.parse_args()

    gens, lps, emb = load_eval_dir(args.eval_dir)
    flags = flag_samples(lps)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_new(out / "degeneration.parquet", lambda p: flags.to_parquet(p, index=False))
    report = {"eval_dir": str(args.eval_dir), **summary(flags)}
    if emb is not None:
        table = per_prompt_v2(flags, emb)
        _write_new(out / "degeneration_per_prompt.parquet", lambda p: table.to_parquet(p, index=False))
        report["n_clean_counts"] = {str(k): int(v) for k, v in table["n_clean"].value_counts().sort_index().items()}
        report["n_prompts_with_min_clean"] = int((table["n_clean"] >= MIN_CLEAN).sum())
        report["min_clean"] = MIN_CLEAN
        report["cosine_distance_v2_mean"] = float(table["cosine_distance_v2"].mean())
    _write_new(out / "degeneration.json", lambda p: atomic_write_json(p, report))
    if args.sheet:
        _write_new(out / "inspection.md", lambda p: p.write_text(inspection_sheet(gens, flags, lps)))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
