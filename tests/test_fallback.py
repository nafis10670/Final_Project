"""Tests for the fallback's settings (no GPU, no model download)."""

import json

from loradiv.fallback import ARMS, fallback_overrides, write_eval_prompts
from loradiv.train import planned_steps, run_prefix
from loradiv.utils import deep_merge, load_config, resolve_config


def test_fallback_prompts_are_25_per_source(tmp_path):
    n = write_eval_prompts("data/eval_prompts.jsonl", tmp_path / "p.jsonl")
    rows = [json.loads(line) for line in open(tmp_path / "p.jsonl")]
    sources = [r["source"] for r in rows]
    assert n == 50 and sources.count("noveltybench_curated") == 25 and sources.count("ultrafeedback_test_prefs") == 25


def test_fallback_arms_use_the_main_sweep_settings_at_reduced_scale(tmp_path):
    base = deep_merge(load_config("configs/base.yaml"), fallback_overrides(tmp_path, None))
    prefixes = []
    for treatment, lr in ARMS.values():
        cfg = resolve_config(deep_merge(base, {"treatment": treatment, "training": {"learning_rate": lr}}))
        assert cfg["training"]["beta"] == 0.1 and cfg["training"]["epochs"] == 1
        assert cfg["data"]["max_train_pairs"] == 1000 and cfg["generation"]["n_samples"] == 8
        assert cfg["data"]["train_subset_ids"] == "data/train_subset_ids.json"   # prefix of the frozen subset
        assert cfg["paths"]["runs_dir"] == str(tmp_path)
        prefixes.append(run_prefix(cfg))
    assert prefixes == ["r4_b0.1_s0", "full_b0.1_s0"]
    save_steps, _, _ = planned_steps(32, 4, 1.0)
    assert save_steps == [8, 16, 24, 32]


def test_child_process_trains_into_the_run_dir_the_parent_expects(tmp_path):
    # fallback.py writes each arm's resolved config to YAML and trains it with `python -m loradiv.train --config`;
    # the child reloads it, so the YAML round trip must give the same run directory (same config hash).
    import yaml
    from loradiv.train import run_dir_for
    base = deep_merge(load_config("configs/base.yaml"), fallback_overrides(tmp_path, "vllm"))
    for treatment, lr in ARMS.values():
        cfg = resolve_config(deep_merge(base, {"treatment": treatment, "training": {"learning_rate": lr}}))
        path = tmp_path / "arm.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=True))
        assert run_dir_for(resolve_config(load_config(path))) == run_dir_for(cfg)


def test_committed_fallback_prompts_are_every_4th_frozen_prompt(tmp_path):
    from loradiv.data import read_jsonl
    from loradiv.fallback import FALLBACK_PROMPTS
    assert read_jsonl(FALLBACK_PROMPTS) == read_jsonl("data/eval_prompts.jsonl")[::4]
    assert fallback_overrides(tmp_path, None)["data"]["eval_prompts"] == FALLBACK_PROMPTS   # fixed path: same hash
