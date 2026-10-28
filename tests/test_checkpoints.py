"""Tests for checkpoint housekeeping (D25) and planned-checkpoint discovery (D27)."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from loradiv.evaluate import planned_checkpoints
from loradiv.train import checkpoint_dirs, slim_checkpoint


def fake_checkpoint(path, dtype=torch.float32):
    path.mkdir(parents=True)
    save_file({"w": torch.ones(2, 2, dtype=dtype), "step": torch.tensor([3])}, str(path / "model.safetensors"),
              metadata={"format": "pt"})
    torch.save({"state": 1}, path / "optimizer.pt")
    (path / "trainer_state.json").write_text("{}")


def test_slim_full_finetune_checkpoint(tmp_path):
    ckpt = tmp_path / "checkpoint-104"
    fake_checkpoint(ckpt)
    slim_checkpoint(ckpt, full_finetune=True)
    tensors = load_file(str(ckpt / "model.safetensors"))
    assert tensors["w"].dtype == torch.bfloat16          # weights converted
    assert tensors["step"].dtype == torch.int64          # non-float tensors untouched
    assert not (ckpt / "optimizer.pt").exists()          # resume-only state removed
    assert (ckpt / "trainer_state.json").exists()        # everything else kept
    assert not list(ckpt.glob("*.tmp"))


def test_slim_lora_checkpoint_keeps_fp32(tmp_path):
    ckpt = tmp_path / "checkpoint-104"
    fake_checkpoint(ckpt)
    slim_checkpoint(ckpt, full_finetune=False)
    assert load_file(str(ckpt / "model.safetensors"))["w"].dtype == torch.float32
    assert not (ckpt / "optimizer.pt").exists()


def test_slim_is_idempotent(tmp_path):
    ckpt = tmp_path / "checkpoint-1"
    fake_checkpoint(ckpt)
    slim_checkpoint(ckpt, full_finetune=True)
    slim_checkpoint(ckpt, full_finetune=True)
    assert load_file(str(ckpt / "model.safetensors"))["w"].dtype == torch.bfloat16


def test_checkpoint_dirs_sorted_by_step(tmp_path):
    for s in (522, 104, 1000, 209):
        (tmp_path / f"checkpoint-{s}").mkdir()
    (tmp_path / "checkpoint-tmp").mkdir()
    assert [p.name for p in checkpoint_dirs(tmp_path)] == ["checkpoint-104", "checkpoint-209",
                                                           "checkpoint-522", "checkpoint-1000"]


def test_planned_checkpoints(tmp_path):
    (tmp_path / "planned_steps.json").write_text(json.dumps({"save_steps": [104, 209]}))
    for s in (104, 150, 209):  # 150 is an extra SIGTERM checkpoint, not planned
        (tmp_path / "checkpoints" / f"checkpoint-{s}").mkdir(parents=True)
    assert [s for s, _ in planned_checkpoints(tmp_path)] == [104, 209]
    (tmp_path / "checkpoints" / "checkpoint-209").rmdir()
    with pytest.raises(FileNotFoundError):
        planned_checkpoints(tmp_path)
