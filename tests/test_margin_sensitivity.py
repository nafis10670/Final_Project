"""Tests for the margin-sensitivity helpers (synthetic data)."""

import pandas as pd

from loradiv.analysis.margin_sensitivity import full_ft_drop, min_margin, sensitivity


def test_min_margin_is_the_larger_end():
    assert min_margin(-0.002, 0.009) == 0.009 and min_margin(-0.012, 0.003) == 0.012


def test_drop_is_step0_minus_final_seed_mean():
    c = pd.DataFrame({"arm": ["full"] * 4 + ["r4"] * 2, "step": [0, 10, 0, 10, 0, 10],
                      "m": [0.40, 0.30, 0.40, 0.32, 0.40, 0.20]})
    assert abs(full_ft_drop(c, "m") - 0.09) < 1e-12


def test_verdicts_change_with_the_margin(tmp_path):
    folder = tmp_path / "cmp"
    folder.mkdir()
    pd.DataFrame({"axis": ["kl", "win_rate"], "metric": ["m", "m"], "arm": ["r4", "r4"],
                  "D": [0.005, 0.0], "lo": [0.001, -1.0], "hi": [0.009, 1.0]}).to_csv(folder / "summary.csv", index=False)
    t = sensitivity([("main", "arms.txt", "full", str(folder))], "m", drop=0.1, delta=0.02)
    r = t.iloc[0]
    assert len(t) == 1 and abs(r["min_margin_share"] - 0.09) < 1e-12        # only the KL row is read
    assert r["verdict_5pct"] == "inconclusive" and r["verdict_10pct"] == "H0 supported (equivalent)"
    assert r["verdict_delta"] == "H0 supported (equivalent)"
