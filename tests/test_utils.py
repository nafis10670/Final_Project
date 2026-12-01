"""Tests for config handling, run IDs, atomic writes, and sampling seeds."""

import json

import pytest

from loradiv.stats import bootstrap_mean_se
from loradiv.utils import (atomic_path, atomic_write_json, config_hash, deep_merge, load_config,
                           resolve_config, sampling_seed)


def test_deep_merge_overrides_nested_values_only():
    base = {"a": 1, "b": {"x": 1, "y": 2}}
    merged = deep_merge(base, {"b": {"y": 3}})
    assert merged == {"a": 1, "b": {"x": 1, "y": 3}}
    assert base["b"]["y"] == 2  # base is not modified


def test_load_config_with_base(tmp_path):
    (tmp_path / "base.yaml").write_text("training:\n  beta: 0.1\n  epochs: 2\n")
    (tmp_path / "exp.yaml").write_text("base: base.yaml\ntraining:\n  beta: 0.5\n")
    cfg = load_config(tmp_path / "exp.yaml")
    assert cfg == {"training": {"beta": 0.5, "epochs": 2}}


def test_base_yaml_resolves_alpha_to_2r(monkeypatch):
    monkeypatch.delenv("LORADIV_RUNS_DIR", raising=False)
    cfg = resolve_config(load_config("configs/base.yaml"))
    assert cfg["treatment"]["lora"]["alpha"] == 2 * cfg["treatment"]["lora"]["r"]
    assert cfg["paths"]["runs_dir"] == "runs"


def test_config_hash_ignores_key_order_and_paths():
    a = {"training": {"beta": 0.1, "epochs": 2}, "paths": {"runs_dir": "/data/x"}}
    b = {"paths": {"runs_dir": "/content/drive"}, "training": {"epochs": 2, "beta": 0.1}}
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash({"training": {"beta": 0.5, "epochs": 2}})


def test_atomic_write_leaves_no_temp_files(tmp_path):
    atomic_write_json(tmp_path / "out.json", {"k": 1})
    assert json.loads((tmp_path / "out.json").read_text()) == {"k": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["out.json"]


def test_atomic_path_keeps_old_file_on_failure(tmp_path):
    target = tmp_path / "out.txt"
    target.write_text("old")
    with pytest.raises(RuntimeError):
        with atomic_path(target) as tmp:
            tmp.write_text("half-written")
            raise RuntimeError("crash")
    assert target.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["out.txt"]


def test_sampling_seed_is_deterministic_and_distinct():
    assert sampling_seed("r16_ab12cd", 104, "p001") == sampling_seed("r16_ab12cd", 104, "p001")
    assert sampling_seed("r16_ab12cd", 104, "p001") != sampling_seed("r16_ab12cd", 209, "p001")
    assert 0 <= sampling_seed("r16_ab12cd", 104, "p001") < 2**31


def test_bootstrap_se_close_to_analytic():
    import numpy as np
    values = np.random.default_rng(0).normal(size=400)
    analytic = values.std(ddof=1) / np.sqrt(values.size)
    assert bootstrap_mean_se(values, n_resamples=4000) == pytest.approx(analytic, rel=0.1)


def test_pinned_revision_fills_only_a_null_config_value():
    from loradiv.utils import PINNED_REVISIONS, pinned_revision
    name = "sentence-transformers/all-mpnet-base-v2"
    assert pinned_revision(name, None) == PINNED_REVISIONS[name] == "e8c3b32edf5434bc2275fc9bab85f82640a19130"
    assert pinned_revision(name, "abc123") == "abc123"          # an explicit config value wins
    assert pinned_revision("some/other-model", None) is None     # unpinned models still load hub main
