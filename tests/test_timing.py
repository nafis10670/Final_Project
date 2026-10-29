"""Tests for the timing script's config handling (no GPU or TRL needed)."""

from pathlib import Path

from loradiv.timing import ARMS, arm_config
from loradiv.utils import load_config, resolve_config

BASE = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


def test_arm_config_sets_rank_alpha_batch_and_lr():
    cfg = resolve_config(load_config(BASE))
    lora = arm_config(cfg, ARMS["lora_r64"], 4)
    assert lora["treatment"]["type"] == "lora"
    assert lora["treatment"]["lora"]["r"] == 64
    assert lora["treatment"]["lora"]["alpha"] == 128   # alpha = 2r, re-resolved for the new rank
    assert lora["training"]["per_device_batch_size"] == 4
    assert lora["training"]["learning_rate"] is not None

    full = arm_config(cfg, ARMS["full"], 2)
    assert full["treatment"]["type"] == "full"
    assert full["training"]["per_device_batch_size"] == 2
    assert cfg["training"]["per_device_batch_size"] == 16   # the input config is not changed (D28 value)
