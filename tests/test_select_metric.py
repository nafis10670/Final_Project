"""Tests for the D8 primary-metric rule and the hierarchical bootstrap (no run outputs needed)."""

import math

import numpy as np
import pandas as pd
import pytest
import yaml

from loradiv.analysis.select_metric import (hierarchical_bootstrap_means, load_full_run_final, metric_summary,
                                            select_primary)


def test_highest_positive_score_wins():
    assert select_primary({"cosine_distance_v1": 5.0, "vendi_v1": 9.0, "ead_v1": 1.0}) == "vendi_v1"


def test_cosine_wins_a_near_tie_with_the_top():
    # Top two within 10% of the top score, cosine among them: cosine wins.
    assert select_primary({"vendi_v1": 10.0, "cosine_distance_v1": 9.5, "ead_v1": 1.0}) == "cosine_distance_v1"
    # Gap larger than 10%: the top score wins.
    assert select_primary({"vendi_v1": 10.0, "cosine_distance_v1": 8.0}) == "vendi_v1"
    # Near tie without cosine in the top two: the top score wins.
    assert select_primary({"vendi_v1": 10.0, "ead_v1": 9.9, "cosine_distance_v1": 9.8}) == "vendi_v1"


def test_non_positive_scores_are_excluded():
    assert select_primary({"cosine_distance_v1": -1.0, "ead_v1": 0.0, "vendi_v1": 0.5}) == "vendi_v1"
    assert select_primary({"cosine_distance_v1": -1.0, "ead_v1": 0.0}) is None


def test_bootstrap_is_exact_without_noise_and_reproducible():
    flat = np.full((3, 50), 0.2)
    assert np.allclose(hierarchical_bootstrap_means(flat, 200, 0), 0.2)
    rng = np.random.default_rng(1)
    noisy = rng.normal(size=(3, 50))
    assert np.array_equal(hierarchical_bootstrap_means(noisy, 100, 7), hierarchical_bootstrap_means(noisy, 100, 7))


def test_bootstrap_se_reflects_seed_variance():
    # Seeds differ by a constant and prompts carry no noise: the SE comes only from resampling seeds.
    values = np.array([[0.0] * 40, [1.0] * 40, [2.0] * 40])
    se = hierarchical_bootstrap_means(values, 20000, 0).std(ddof=1)
    expected = np.std([0.0, 1.0, 2.0]) / math.sqrt(3)   # plug-in bootstrap SE of a mean of 3 values
    assert abs(se - expected) < 0.02


def test_metric_summary_pairs_prompts():
    # Every final value is step 0 minus 0.05: the drop is exactly 0.05 with zero SE.
    step0 = np.linspace(0.3, 0.5, 20)
    s = metric_summary(step0, np.stack([step0 - 0.05] * 3), 100, 0)
    assert math.isclose(s["mean_drop"], 0.05) and s["drop_se"] < 1e-12
    assert math.isclose(s["arm_diff_se"], math.sqrt(2) * s["final_se"])


def test_refuses_lora_runs(tmp_path):
    run = tmp_path / "r4_run"
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump({"treatment": {"type": "lora"}}))
    with pytest.raises(SystemExit):
        load_full_run_final(run)


def test_loads_the_final_checkpoint_of_a_full_run(tmp_path):
    run = tmp_path / "full_run"
    (run / "eval" / "step_626").mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump({"treatment": {"type": "full"}}))
    (run / "planned_steps.json").write_text('{"stop_step": 626}')
    pd.DataFrame({"prompt_id": [1, 0], "vendi_v1": [2.0, 3.0]}).to_parquet(
        run / "eval" / "step_626" / "metrics_per_prompt.parquet")
    df = load_full_run_final(run)
    assert df.loc[0, "vendi_v1"] == 3.0
