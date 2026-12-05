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


# ---------------------------------------------------------------- P59: spill of weights-only checkpoints

from loradiv.train import choose_folder, dir_size_gb, parse_spill, spill_checkpoint


def test_parse_spill():
    assert parse_spill("checkpoints=60, /g/spill=45.5") == [("checkpoints", 60.0), ("/g/spill", 45.5)]
    assert parse_spill("") == [] and parse_spill(None) == []


def test_choose_folder_takes_the_first_with_room():
    budgets = [("checkpoints", 30.0), ("/a", 20.0), ("/b", 100.0)]
    assert choose_folder(15, budgets, [0, 0, 0]) == 0
    assert choose_folder(15, budgets, [15, 0, 0]) == 0      # 15 + 15 = 30 still fits the first
    assert choose_folder(15, budgets, [16, 0, 0]) == 1
    assert choose_folder(15, budgets, [16, 6, 0]) == 2
    assert choose_folder(15, budgets, [16, 6, 90]) is None


def make_ckpt(path, n_bytes):
    path.mkdir(parents=True)
    (path / "model.safetensors").write_bytes(b"x" * n_bytes)
    (path / "config.json").write_text("{}")


def test_spill_checkpoint_moves_and_links(tmp_path):
    out = tmp_path / "runs" / "o7bsft_full_b0.1_s0_abc123" / "checkpoints"
    spill_dir = tmp_path / "general" / "spill"
    budgets = [("checkpoints", 2.5e-6), (str(spill_dir), 1.0)]   # run folder: 2,500 bytes
    for step in (13, 26):
        make_ckpt(out / f"checkpoint-{step}", 1000)
        assert spill_checkpoint(out / f"checkpoint-{step}", budgets) == out   # 1,000 then 2,000 bytes: stays
    make_ckpt(out / "checkpoint-52", 1000)
    root = spill_checkpoint(out / "checkpoint-52", budgets)                   # 3,000 > 2,500: moved
    assert root == spill_dir / "o7bsft_full_b0.1_s0_abc123"
    link = out / "checkpoint-52"
    assert link.is_symlink() and link.resolve() == (root / "checkpoint-52").resolve()
    assert (link / "model.safetensors").read_bytes() == b"x" * 1000      # readable at the usual path
    assert abs(dir_size_gb(link) - 1002e-9) < 1e-12
    assert [p.name for p in checkpoint_dirs(out)] == ["checkpoint-13", "checkpoint-26", "checkpoint-52"]


def test_spill_checkpoint_counts_earlier_spilled_checkpoints(tmp_path):
    out = tmp_path / "runs" / "r" / "checkpoints"
    a, b = tmp_path / "a", tmp_path / "b"
    budgets = [("checkpoints", 0.0), (str(a), 1.5e-3), (str(b), 1.0)]   # folder a holds one 1 MB checkpoint
    make_ckpt(out / "checkpoint-1", 10**6)
    assert spill_checkpoint(out / "checkpoint-1", budgets) == a / "r"
    make_ckpt(out / "checkpoint-2", 10**6)
    assert spill_checkpoint(out / "checkpoint-2", budgets) == b / "r"


def test_spill_checkpoint_keeps_it_when_nothing_fits(tmp_path):
    out = tmp_path / "runs" / "r" / "checkpoints"
    make_ckpt(out / "checkpoint-1", 1000)
    assert spill_checkpoint(out / "checkpoint-1", [("checkpoints", 0.0)]) is None
    assert (out / "checkpoint-1").is_dir() and not (out / "checkpoint-1").is_symlink()
