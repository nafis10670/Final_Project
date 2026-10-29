"""Tests for the data helpers, using a fake tokenizer and fake embeddings (no downloads)."""

import numpy as np
import pytest

from loradiv.data import (draw_subsets, extend_candidates, filter_pairs, keyword_candidates, leakage_check, normalize_text,
                          select_accepted)


class WordTokenizer:
    """Stand-in for a chat tokenizer: one token per word, plus 5 template tokens per message,
    plus 3 for the generation prompt. Like transformers v5, it returns a dict unless return_dict=False."""

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True, return_dict=True):
        n = sum(len(m["content"].split()) + 5 for m in messages) + (3 if add_generation_prompt else 0)
        ids = list(range(n))
        return {"input_ids": ids, "attention_mask": [1] * n} if return_dict else ids


def test_prompt_token_ids_is_a_plain_list():
    from loradiv.data import conversation_length, prompt_token_ids
    tok = WordTokenizer()
    assert prompt_token_ids(tok, "write a poem") == list(range(3 + 5 + 3))
    messages = [{"role": "user", "content": "a b"}, {"role": "assistant", "content": "c d e"}]
    assert conversation_length(tok, messages) == (2 + 5) + (3 + 5)


def pair(pid, prompt, chosen, rejected, sc=8.0, sr=4.0):
    return {"prompt_id": pid, "prompt": prompt, "score_chosen": sc, "score_rejected": sr,
            "chosen": [{"role": "user", "content": prompt}, {"role": "assistant", "content": chosen}],
            "rejected": [{"role": "user", "content": prompt}, {"role": "assistant", "content": rejected}]}


def test_normalize_text():
    assert normalize_text("  Write a\n\tPOEM  ") == "write a poem"


def test_filter_pairs_drops_ties_and_long_pairs():
    rows = [
        pair("ok", "a b", "c d", "e"),                     # prompt 2+5+3=10, longest conv 2+5+2+5=14
        pair("tie", "a b", "c d", "e", sc=5.0, sr=5.0),
        pair("long_prompt", "w " * 20, "c", "e"),          # prompt 20+5+3=28 > 20
        pair("long_pair", "a b", "x " * 30, "e"),          # conv 2+5+30+5=42 > 30
    ]
    kept, counts = filter_pairs(rows, WordTokenizer(), max_length=30, max_prompt_length=20)
    assert kept == ["ok"]
    assert counts == {"total": 4, "duplicate_prompt_id": 0, "tied_scores": 1, "prompt_too_long": 1,
                      "pair_too_long": 1, "kept": 1}


def test_filter_pairs_drops_every_row_of_a_repeated_prompt_id():
    rows = [
        pair("ok", "a b", "c d", "e"),
        pair("dup", "a b", "c d", "e"),
        pair("dup", "a b", "f g", "h", sc=3.0, sr=1.0),   # same ID, different pair: both rows go
    ]
    kept, counts = filter_pairs(rows, WordTokenizer(), max_length=30, max_prompt_length=20)
    assert kept == ["ok"]
    assert counts["duplicate_prompt_id"] == 2 and counts["kept"] == 1


def test_draw_subsets_sizes_disjoint_deterministic():
    ids = [f"id{i}" for i in range(100)]
    train, val = draw_subsets(ids, 60, 20, seed=1234)
    assert len(train) == 60 and len(val) == 20
    assert not set(train) & set(val)
    assert draw_subsets(list(reversed(ids)), 60, 20, seed=1234) == (train, val)  # input order does not matter
    assert draw_subsets(ids, 60, 20, seed=1) != (train, val)


def test_draw_subsets_errors():
    with pytest.raises(ValueError):
        draw_subsets(["a", "a", "b"], 1, 1, seed=0)
    with pytest.raises(ValueError):
        draw_subsets(["a", "b"], 2, 1, seed=0)


def test_keyword_candidates_whole_words_and_exclusions():
    rows = [
        {"prompt_id": "1", "prompt": "Write a poem about rain"},
        {"prompt_id": "2", "prompt": "Rewrite this sentence in passive voice"},  # 'rewrite' is not 'write'
        {"prompt_id": "3", "prompt": "What is 2 + 2?"},
        {"prompt_id": "4", "prompt": "write a POEM about rain"},                 # duplicate after normalizing
        {"prompt_id": "5", "prompt": "Imagine a city on Mars"},                  # excluded (in NoveltyBench)
        {"prompt_id": "6", "prompt": "Tell me a story " + "x " * 50},           # too long
    ]
    cands = keyword_candidates(rows, ["write", "poem", "imagine", "story"], n_candidates=10, seed=0,
                               tokenizer=WordTokenizer(), max_prompt_length=20,
                               exclude_texts=["imagine a city on mars"])
    assert [c["prompt_id"] for c in cands] == ["uf_1"]
    assert cands[0]["accept"] is None


def test_keyword_candidates_order_is_seeded():
    rows = [{"prompt_id": str(i), "prompt": f"Write story number {i}"} for i in range(30)]
    a = keyword_candidates(rows, ["write"], 10, seed=0)
    assert a == keyword_candidates(list(reversed(rows)), ["write"], 10, seed=0)
    assert len(a) == 10


def test_extend_candidates_keeps_reviewed_rows_and_appends():
    rows = [{"prompt_id": str(i), "prompt": f"Write story number {i}"} for i in range(30)]
    small = keyword_candidates(rows, ["write"], 10, seed=0)
    small[0]["accept"], small[1]["accept"] = True, False                 # a partial review
    big = keyword_candidates(rows, ["write"], 25, seed=0)
    out = extend_candidates(small, big)
    assert [r["prompt_id"] for r in out] == [r["prompt_id"] for r in big]  # same seeded order, longer
    assert out[0]["accept"] is True and out[1]["accept"] is False        # review kept
    assert all(r["accept"] is None for r in out[10:])                    # new rows not reviewed
    with pytest.raises(ValueError):
        extend_candidates(small, keyword_candidates(rows, ["write"], 25, seed=1))


def test_select_accepted():
    cands = [{"prompt_id": f"uf_{i}", "source": "s", "prompt": f"p{i}", "accept": i % 2 == 0} for i in range(10)]
    chosen = select_accepted(cands, 3)
    assert [c["prompt_id"] for c in chosen] == ["uf_0", "uf_2", "uf_4"]
    assert "accept" not in chosen[0]
    with pytest.raises(ValueError):
        select_accepted(cands, 6)


def test_leakage_check():
    eval_prompts = [{"prompt_id": "e1", "prompt": "Write a Poem"},
                    {"prompt_id": "e2", "prompt": "Describe Mars"},
                    {"prompt_id": "e3", "prompt": "Invent a game"}]
    train = {"t1": "write a poem", "t2": "Describe the planet Mars", "t3": "Sort a list in Python"}
    fake = {"Write a Poem": [1, 0, 0], "write a poem": [1, 0, 0],
            "Describe Mars": [0, 1, 0], "Describe the planet Mars": [0, 0.95, 0.31],
            "Invent a game": [0, 0, 1], "Sort a list in Python": [1, 1, 0]}
    report = leakage_check(eval_prompts, train, lambda texts: np.array([fake[t] for t in texts]), threshold=0.9)
    assert report["exact_matches"] == [{"eval_id": "e1", "train_id": "t1"}]
    flagged = {(f["eval_id"], f["train_id"]) for f in report["flagged_pairs"]}
    assert flagged == {("e1", "t1"), ("e2", "t2")}
    assert report["n_flagged"] == 2
