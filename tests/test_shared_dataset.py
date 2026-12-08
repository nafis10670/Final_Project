"""shared_file_dataset (P66): an in-memory dataset becomes a file-backed copy with the same rows."""

import pytest

datasets = pytest.importorskip("datasets")
pytest.importorskip("torch")

from loradiv.train import shared_file_dataset


class OneProcess:
    """Stands in for the Accelerator of a single process."""
    is_main_process = True

    def wait_for_everyone(self):
        pass


def test_in_memory_dataset_gets_a_file_in_the_shared_folder(tmp_path):
    rows = [{"prompt": f"p{i}", "chosen": f"c{i}", "rejected": f"r{i}"} for i in range(5)]
    ds = datasets.Dataset.from_list(rows)
    assert not ds.cache_files
    out = shared_file_dataset(ds, tmp_path / "cache", "train", OneProcess())
    assert out.to_list() == rows
    assert [f["filename"] for f in out.cache_files] == [str((tmp_path / "cache" / f"train_{ds._fingerprint}.arrow").resolve())]
    # TRL puts its cache file next to the dataset's own file, so it now lands in the shared folder too
    assert str(tmp_path / "cache") in out._get_cache_file_path("abc")


def test_second_call_reuses_the_file_and_file_backed_datasets_pass_through(tmp_path):
    ds = datasets.Dataset.from_list([{"x": 1}, {"x": 2}])
    first = shared_file_dataset(ds, tmp_path, "eval", OneProcess())
    again = shared_file_dataset(ds, tmp_path, "eval", OneProcess())
    assert again.to_list() == first.to_list()
    assert shared_file_dataset(first, tmp_path / "other", "eval", OneProcess()) is first
    assert not (tmp_path / "other").exists()
