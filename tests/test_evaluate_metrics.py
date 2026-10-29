"""Test the metrics stage of evaluate.py on hand-built stage outputs (no models)."""

import json

import numpy as np
import pandas as pd
import pytest

from loradiv.evaluate import mark_done, sampler_vs_recompute, stage_done, stage_metrics

CFG = {
    "reward": {"win_rate_tie_value": 0.5},
    "diversity": {"per_input": ["cosine_distance_v1", "vendi_v1", "distinct1_v1"],
                  "across_input": ["vendi_v1"]},
    "bootstrap": {"n_resamples": 200, "seed": 0},
}


def write_eval_dir(d, rewards, log_ratio):
    """2 prompts x 2 samples. Rows deliberately stored out of order to test the alignment by key."""
    keys = [("p2", 1), ("p1", 0), ("p2", 0), ("p1", 1)]
    texts = {("p1", 0): "a b", ("p1", 1): "a c", ("p2", 0): "x y", ("p2", 1): "x y"}
    emb = {("p1", 0): [1, 0], ("p1", 1): [0, 1], ("p2", 0): [1, 1], ("p2", 1): [1, 1]}
    gens = pd.DataFrame({"prompt_id": [k[0] for k in keys], "sample_idx": [k[1] for k in keys],
                         "response_text": [texts[k] for k in keys], "n_tokens": [2, 2, 2, 2],
                         "finish_reason": ["stop", "stop", "length", "stop"]})
    gens.to_parquet(d / "generations.parquet")
    pd.DataFrame({"prompt_id": gens["prompt_id"], "sample_idx": gens["sample_idx"], "n_tokens": 2,
                  "logp_policy": [log_ratio[k] for k in keys], "logp_ref": 0.0}).to_parquet(d / "logprobs.parquet")
    pd.DataFrame({"prompt_id": gens["prompt_id"], "sample_idx": gens["sample_idx"],
                  "reward": [rewards[k] for k in keys]}).to_parquet(d / "rewards.parquet")
    np.save(d / "embeddings.npy", np.array([emb[k] for k in keys], dtype=np.float16))
    pd.DataFrame({"row": range(4), "prompt_id": gens["prompt_id"],
                  "sample_idx": gens["sample_idx"]}).to_parquet(d / "embeddings_index.parquet")
    (d / "sampling_params.json").write_text(json.dumps({"truncation_rate": 0.25}))


def test_stage_metrics(tmp_path, monkeypatch):
    prompts = tmp_path / "eval_prompts.jsonl"
    prompts.write_text('{"prompt_id": "p1"}\n')
    cfg = {**CFG, "data": {"eval_prompts": str(prompts)}}

    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    ref_rewards = {("p1", 0): 1.0, ("p1", 1): 3.0, ("p2", 0): 0.0, ("p2", 1): 0.0}
    write_eval_dir(ref_dir, ref_rewards, {k: 0.0 for k in ref_rewards})

    pol_dir = tmp_path / "pol"
    pol_dir.mkdir()
    pol_rewards = {("p1", 0): 3.0, ("p1", 1): 4.0, ("p2", 0): 0.0, ("p2", 1): 1.0}
    write_eval_dir(pol_dir, pol_rewards, {("p1", 0): 1.0, ("p1", 1): 3.0, ("p2", 0): -1.0, ("p2", 1): -1.0})

    stage_metrics(cfg, pol_dir, ref_dir)
    t = pd.read_parquet(pol_dir / "metrics_per_prompt.parquet").set_index("prompt_id")

    assert t.loc["p1", "kl"] == pytest.approx(2.0)
    assert t.loc["p2", "kl"] == pytest.approx(-1.0)
    # p1: policy {3, 4} vs ref {1, 3}: pairs 3>1, 3=3 (tie), 4>1, 4>3 -> (3 + 0.5) / 4
    assert t.loc["p1", "win_rate"] == pytest.approx(3.5 / 4)
    assert t.loc["p1", "tau"] == pytest.approx(2.0)
    assert t.loc["p1", "pass_rate"] == 1.0
    assert t.loc["p2", "truncation_rate"] == 0.5
    assert t.loc["p1", "vendi_v1"] == pytest.approx(2.0)
    assert t.loc["p2", "vendi_v1"] == pytest.approx(1.0)
    assert t.loc["p2", "distinct1_v1"] == pytest.approx(2 / 4)

    m = json.loads((pol_dir / "metrics.json").read_text())
    assert m["per_prompt_means"]["kl"]["mean"] == pytest.approx(0.5)
    assert m["n_prompts"] == 2 and m["n_samples_per_prompt"] == 2
    assert "across_vendi_v1" in m


def test_sampler_vs_recompute():
    sampler = [[-1.0, -2.0], None, [-0.5]]           # None: a sample without sampler log-probs
    recomputed = [np.array([-1.1, -2.2]), np.array([-3.0]), np.array([-0.5])]
    out = sampler_vs_recompute(sampler, recomputed)
    assert out["n_compared"] == 2 and out["n_tokens_compared"] == 3
    assert out["token_abs_diff_max"] == pytest.approx(0.2)
    assert out["seq_gap_mean"] == pytest.approx((0.3 + 0.0) / 2)   # per-sample sums of (sampler - recompute)
    assert sampler_vs_recompute([None], [np.array([-1.0])]) == {"n_compared": 0}


def test_stage_markers(tmp_path):
    assert not stage_done(tmp_path, "reward")
    mark_done(tmp_path, "reward", 1.234)
    assert stage_done(tmp_path, "reward")
    assert json.loads((tmp_path / "timing.json").read_text())["reward"]["seconds"] == 1.23


def test_start_reference_run_writes_provenance_and_refuses_changed_config(tmp_path, monkeypatch):
    import loradiv.evaluate as ev
    monkeypatch.setattr(ev, "git_is_dirty", lambda repo: False)
    monkeypatch.setattr(ev, "collect_provenance", lambda repo, files: {"git_commit": "abc"})
    cfg = {"scope": "semester", "paths": {"runs_dir": str(tmp_path)},
           "data": {"train_subset_ids": "a", "val_ids": "b", "eval_prompts": "c"}}
    run_dir = tmp_path / "ref_x"
    ev.start_reference_run(cfg, run_dir)
    assert (run_dir / "scope.txt").read_text() == "semester\n"
    assert json.loads((run_dir / "provenance.json").read_text())["git_commit"] == "abc"
    assert "ref_x" in (tmp_path / "index.csv").read_text()
    ev.start_reference_run(cfg, run_dir)                       # same config: resumes
    with pytest.raises(SystemExit):
        ev.start_reference_run({**cfg, "scope": "paper"}, run_dir)
    monkeypatch.setattr(ev, "git_is_dirty", lambda repo: True)
    with pytest.raises(SystemExit):
        ev.start_reference_run(cfg, tmp_path / "ref_y")
