"""FSDP2 trainer settings (P59 to P62, P68). The library checks skip where TRL is not installed (the Mac); they run
in the pytest step of slurm/paper_timing_fsdp.sbatch and slurm/paper_train_fsdp.sbatch, against GAIVI's versions."""

import pytest

from loradiv.train import fsdp_fields

CFG = {"model": {"name": "allenai/OLMo-2-1124-7B-SFT", "revision": "abc123"}}


def test_fsdp_fields_reduce_gradients_every_micro_batch():
    f = fsdp_fields(CFG)
    assert f["accelerator_config"] == {"gradient_accumulation_kwargs": {"sync_each_batch": True}}   # P68
    assert f["precompute_ref_log_probs"] is True                                                    # P62
    assert f["model_init_kwargs"] == {"device_map": None, "revision": "abc123"}                      # P61
    assert f["fsdp_config"]["version"] == 2 and f["fsdp_config"]["state_dict_type"] == "FULL_STATE_DICT"


def test_accelerate_plugin_carries_sync_each_batch():
    """The Trainer skips accelerator.no_sync when gradient_state.plugin_kwargs has sync_each_batch (P68)."""
    accelerate_utils = pytest.importorskip("accelerate.utils")
    kwargs = dict(fsdp_fields(CFG)["accelerator_config"]["gradient_accumulation_kwargs"], num_steps=1)
    plugin = accelerate_utils.GradientAccumulationPlugin(**kwargs)
    assert plugin.to_kwargs()["sync_each_batch"] is True


def test_dpo_config_keeps_the_accelerator_config(tmp_path):
    trl = pytest.importorskip("trl")
    f = fsdp_fields(CFG)
    args = trl.DPOConfig(output_dir=str(tmp_path), accelerator_config=f["accelerator_config"], report_to=[])
    assert args.accelerator_config.gradient_accumulation_kwargs == {"sync_each_batch": True}


def test_trainer_skips_no_sync_with_sync_each_batch():
    """Guards the exact Trainer logic P68 relies on: a future transformers version could change it.
    A source-text check, not a run of the Trainer. It skips where TRL is missing only so that it runs against the
    cluster's transformers (in the FSDP sbatch scripts), not the Mac's older one."""
    pytest.importorskip("trl")
    import inspect
    from transformers import Trainer
    src = inspect.getsource(Trainer)
    assert 'plugin_kwargs.get("sync_each_batch", False)' in src
