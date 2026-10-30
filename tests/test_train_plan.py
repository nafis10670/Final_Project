"""Tests for the training plan and data formatting (no TRL needed)."""

import pytest

from loradiv.train import build_pairs, planned_steps, run_prefix


def test_planned_steps_main_run():
    save, ev, stop = planned_steps(626, 6, 1.0)
    assert save == [104, 209, 313, 417, 522, 626]
    assert ev == save
    assert stop == 626


def test_planned_steps_lr_tuning():
    save, ev, stop = planned_steps(626, 0, 0.25)
    assert stop == 157          # ceil(0.25 * 626)
    assert save == []
    assert ev == [157]


def test_planned_steps_tuning_keeps_early_checkpoints():
    save, ev, stop = planned_steps(626, 6, 0.25)
    assert save == [104]
    assert ev == [104, 157]


def test_planned_steps_with_early_checkpoints():   # D31
    save, ev, stop = planned_steps(626, 6, 1.0, n_early=3)
    assert save == [13, 26, 52, 104, 209, 313, 417, 522, 626]
    assert ev == save and stop == 626
    save, _, _ = planned_steps(8, 2, 1.0, n_early=3)   # tiny runs: duplicates and step 0 are dropped
    assert save == [1, 2, 4, 8]


def test_run_prefix():
    cfg = {"treatment": {"type": "lora", "lora": {"r": 4}}, "training": {"beta": 0.1, "seed": 2, "stop_fraction": 1.0}}
    assert run_prefix(cfg) == "r4_b0.1_s2"
    cfg["treatment"]["type"] = "full"
    cfg["training"]["stop_fraction"] = 0.25
    assert run_prefix(cfg) == "lrtune_full_b0.1_s2"


def test_build_pairs():
    rows = {"a": {"prompt": "Write a poem",
                  "chosen": [{"role": "user", "content": "Write a poem"}, {"role": "assistant", "content": "Roses"}],
                  "rejected": [{"role": "user", "content": "Write a poem"}, {"role": "assistant", "content": "No"}]}}
    pairs = build_pairs(rows, ["a"])
    assert pairs == [{"prompt": [{"role": "user", "content": "Write a poem"}],
                      "chosen": [{"role": "assistant", "content": "Roses"}],
                      "rejected": [{"role": "assistant", "content": "No"}]}]
    rows["a"]["chosen"].append({"role": "user", "content": "more"})
    with pytest.raises(ValueError):
        build_pairs(rows, ["a"])
