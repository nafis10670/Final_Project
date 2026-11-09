"""Paper-scope 1.5B configs keep the frozen semester protocol (CLAUDE.md Section 8; docs/decisions_paper.md P2).

The 1.5B base config may differ from configs/base.yaml only in the scope, the run tag, and the model.
Any other difference (data files, sampling, KL, reward model, metrics, training settings) is a protocol
change and must be a logged P decision, with this list updated.
"""

import re
from pathlib import Path

from loradiv.utils import load_config

REPO = Path(__file__).resolve().parents[1]
SEMESTER_BASE = REPO / "configs" / "base.yaml"
PAPER_BASE = REPO / "configs" / "paper" / "q1.5b_base.yaml"

ALLOWED_CHANGES = {("scope",), ("run_tag",), ("model", "name"), ("model", "revision"),
                   ("training", "per_device_batch_size")}  # P4: the batch does not change the update (D28)
MISSING = object()


def flatten(d, prefix=()):
    """Nested dict -> {key path tuple: leaf value}."""
    out = {}
    for key, value in d.items():
        if isinstance(value, dict):
            out.update(flatten(value, prefix + (key,)))
        else:
            out[prefix + (key,)] = value
    return out


def test_paper_base_changes_only_scope_tag_and_model():
    semester = flatten(load_config(SEMESTER_BASE))
    paper = flatten(load_config(PAPER_BASE))
    changed = {k for k in semester.keys() | paper.keys() if semester.get(k, MISSING) != paper.get(k, MISSING)}
    assert changed <= ALLOWED_CHANGES, f"protocol keys changed: {sorted(changed - ALLOWED_CHANGES)}"


def test_paper_base_values():
    cfg = load_config(PAPER_BASE)
    assert cfg["scope"] == "paper"
    assert cfg["run_tag"] == "q1.5b"
    assert cfg["training"]["per_device_batch_size"] == 8  # P4
    assert cfg["model"]["name"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert re.fullmatch(r"[0-9a-f]{40}", cfg["model"]["revision"]), "the 1.5B model revision must be pinned"


def test_semester_base_has_no_run_tag():
    # Semester run IDs must not change: configs/base.yaml never gets a run tag.
    assert "run_tag" not in load_config(SEMESTER_BASE)
