"""Tests for the failure-analysis helpers."""

from loradiv.analysis.failure_analysis import all_runs, first_words


def test_first_words_cuts_and_marks():
    assert first_words("a  b\nc d", 3) == "a b c ..."
    assert first_words("a b", 3) == "a b"


def test_every_run_gets_one_label_with_a_beta():
    runs = all_runs()
    assert len(runs) == 39 and all("_b" in arm for arm in runs.values())
    assert runs["full_b0.1_s0_be13d0"] == "full_b0.1" and runs["r16attn_b0.1_s0_e795ff"] == "r16attn_b0.1"
