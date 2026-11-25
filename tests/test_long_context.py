"""Tests for the long-context embedding check (synthetic data; no model download)."""

import json

import numpy as np
import pandas as pd

from loradiv import diversity
from loradiv.analysis.long_context_check import drop_and_margin
from loradiv.long_context import MODELS, embed_step, eval_steps, per_prompt_table, read_run_list, work_items


def test_models_are_pinned():
    for spec in MODELS.values():
        assert len(spec["revision"]) == 40 and spec["max_seq_length"] >= 2048


def test_run_list_skips_comments(tmp_path):
    p = tmp_path / "runs.txt"
    p.write_text("# header\nref_a\n\nfull_s0  # note\n")
    assert read_run_list(p) == ["ref_a", "full_s0"]


def test_eval_steps_sort_numerically(tmp_path):
    for s in (104, 13, 0):
        (tmp_path / "eval" / f"step_{s}").mkdir(parents=True)
    assert [s for s, _ in eval_steps(tmp_path)] == [0, 13, 104]


def test_per_prompt_table_uses_the_v1_formulas():
    rng = np.random.default_rng(0)
    gens = pd.DataFrame({"prompt_id": ["a"] * 4 + ["b"] * 4, "sample_idx": list(range(4)) * 2})
    emb = rng.normal(size=(8, 5))
    t = per_prompt_table(gens, emb, "gte", np.array([0, 1, 0, 0, 0, 0, 0, 0], bool)).set_index("prompt_id")
    assert np.isclose(t.loc["a", "cosine_distance_gte"], diversity.mean_pairwise_cosine_distance(emb[:4]))
    assert np.isclose(t.loc["b", "vendi_gte"], diversity.vendi_score(emb[4:]))
    assert t.loc["a", "n_over_max"] == 1 and t.loc["b", "n_over_max"] == 0


class FakeModel:
    """Stands in for a SentenceTransformer: one token per character, embedding = (length, 1, index)."""

    def __init__(self):
        self.tokenizer = lambda texts, add_special_tokens: {"input_ids": [list(t) for t in texts]}

    def encode(self, texts, **kwargs):
        return np.array([[len(t), 1.0, i] for i, t in enumerate(texts)], dtype=np.float32)


def test_embed_step_sorts_rows_and_writes_outputs(tmp_path):
    eval_dir, out_dir = tmp_path / "eval", tmp_path / "out"
    eval_dir.mkdir()
    gens = pd.DataFrame({"prompt_id": ["b", "a", "a", "b"], "sample_idx": [1, 1, 0, 0],
                         "response_text": ["bb1", "a1", "a0", "b0"]})
    gens.to_parquet(eval_dir / "generations.parquet")
    meta = embed_step(FakeModel(), "gte", eval_dir, out_dir)
    index = pd.read_parquet(out_dir / "embeddings_index.parquet")
    assert list(zip(index["prompt_id"], index["sample_idx"])) == [("a", 0), ("a", 1), ("b", 0), ("b", 1)]
    emb = np.load(out_dir / "embeddings.npy")
    assert emb.shape == (4, 3) and emb[3, 0] == 3                # the row of ("b", 1) is "bb1", 3 characters
    assert json.loads((out_dir / "meta.json").read_text())["n_samples"] == 4 and meta["n_over_max"] == 0
    assert set(pd.read_parquet(out_dir / "metrics_per_prompt.parquet")["prompt_id"]) == {"a", "b"}


def test_margin_is_20_percent_of_the_full_fine_tuning_drop():
    runs = [{"m": np.array([[0.40, 0.40], [0.30, 0.32]])}, {"m": np.array([[0.40, 0.40], [0.34, 0.32]])}]
    drop, delta = drop_and_margin(runs, "m")
    assert np.isclose(drop, 0.08) and np.isclose(delta, 0.016)


def test_shards_split_every_checkpoint_once(tmp_path):
    for run in ("ref", "r1"):
        for s in (0, 13, 26) if run == "r1" else (0,):
            (tmp_path / run / "eval" / f"step_{s}").mkdir(parents=True)
    every = [(r, s) for r, s, _ in work_items(["ref", "r1"], tmp_path)]
    shards = [[(r, s) for r, s, _ in work_items(["ref", "r1"], tmp_path, i, 2)] for i in range(2)]
    assert every == [("ref", 0), ("r1", 0), ("r1", 13), ("r1", 26)]
    assert shards == [[("ref", 0), ("r1", 13)], [("r1", 0), ("r1", 26)]]
