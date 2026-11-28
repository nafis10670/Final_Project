"""Prompt overlap counts (loradiv/check_overlap.py, docs/decisions_paper.md P39)."""

from collections import Counter

from loradiv.check_overlap import PREFIX_CHARS, count, first_user_turn
from loradiv.data import normalize_text


def test_first_user_turn():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q1"}, {"role": "user", "content": "q2"}]
    assert first_user_turn(msgs) == "q1"
    assert first_user_turn([{"role": "assistant", "content": "a"}]) is None


def test_exact_and_prefix_counts():
    long = "x" * PREFIX_CHARS
    external = {normalize_text("Write  a POEM"): Counter({"uf": 2}), normalize_text(long + " tail A"): Counter({"wc": 1})}
    prefix = {k[:PREFIX_CHARS]: v for k, v in external.items()}
    ours = {"train": [("a", "write a poem"), ("b", long + " tail B"), ("c", "unrelated")]}
    r = count(ours, external, prefix)["train"]
    assert (r["n"], r["exact"], r["prefix_only"]) == (3, 1, 1)
    assert r["exact_by_source"] == {"uf": 1} and r["exact_examples"] == ["a"] and r["prefix_examples"] == ["b"]


def test_external_prompts_reads_chosen_and_messages_columns(tmp_path, monkeypatch):
    import pandas as pd
    import loradiv.check_overlap as co
    (tmp_path / "data").mkdir()
    turn = lambda q: [{"role": "user", "content": q}, {"role": "assistant", "content": "a"}]
    pd.DataFrame({"chosen": [turn("Pref Q")], "source": ["p"]}).to_parquet(tmp_path / "data" / "a.parquet")
    pd.DataFrame({"messages": [turn("SFT Q")], "source": ["s"]}).to_parquet(tmp_path / "data" / "b.parquet")
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: str(tmp_path))
    full, prefix, n = co.external_prompts("x", "y")
    assert n == 2 and full["pref q"] == Counter({"p": 1}) and full["sft q"] == Counter({"s": 1})
