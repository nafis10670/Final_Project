"""Tests for the A2 and A3 helpers (synthetic data)."""

import math

import numpy as np

from loradiv.analysis.promised_analyses import at_mean_kl, concentration, joint_compare


def run(kl_rows, div_rows, win_rows=None):
    kl, div = np.array(kl_rows, float), np.array(div_rows, float)
    win = np.array(win_rows, float) if win_rows is not None else 0.5 + 0.01 * kl
    return {"kl": kl, "cosine_distance_v1": div, "win_rate": win}


def test_at_mean_kl_interpolates_at_the_first_crossing():
    # two prompts; mean KL per checkpoint: 0, 2, 6, 3. Level 4 is first crossed between steps 1 and 2 (t = 0.5).
    r = run([[0, 0], [1, 3], [5, 7], [2, 4]], [[0.5, 0.5], [0.4, 0.4], [0.2, 0.3], [0.3, 0.3]])
    kl_p, ddiv_p = at_mean_kl(r, 4.0)
    assert np.allclose(kl_p, [3, 5]) and np.allclose(ddiv_p, [-0.2, -0.15])
    assert at_mean_kl(r, 9.0) is None


def test_concentration_measures():
    kl_p = np.array([1.0] * 18 + [10.0, 10.0])          # 20 prompts; top 10% = the two 10s
    out = concentration(kl_p, -kl_p)
    assert math.isclose(out["top10_share"], 20 / 38) and math.isclose(out["rho_kl_ddiv"], -1.0)
    assert math.isclose(out["p90"], np.percentile(kl_p, 90))


def test_joint_matching_needs_overlapping_win_rate_curves():
    kl = [[0] * 30, [2] * 30, [4] * 30]
    same = [run(kl, [[0.4] * 30, [0.35] * 30, [0.3] * 30], [[0.5] * 30, [0.52] * 30, [0.54] * 30]) for _ in range(2)]
    shifted = [run(kl, [[0.4] * 30, [0.36] * 30, [0.32] * 30], [[0.5] * 30, [0.55] * 30, [0.60] * 30]) for _ in range(2)]
    r = joint_compare(same, same, 21, 50, 0, 0.9)
    assert r["status"] == "ok" and r["n_points"] == 21 and abs(r["D"]) < 1e-12
    r = joint_compare(shifted, same, 21, 50, 0, 0.9)        # win-rate gap exceeds 0.01 beyond KL 0.67
    assert r["n_points"] < 21
