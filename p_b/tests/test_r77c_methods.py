# -*- coding: utf-8 -*-
"""R77-C 不变量测试：观测/测量/成本/统计/主体隔离。

只测**可判定的性质**，不测数值大小（数值在 R77C_RESULTS.md 里）。
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "_evidence"))

import r77_measure as M            # noqa: E402
import r77_train as T              # noqa: E402
import r77c_common as CM           # noqa: E402
import r77c_fast as FT             # noqa: E402
import r77c_pert as PT             # noqa: E402
import r77c_stats as CS            # noqa: E402


# ------------------------------------------------------------------ 快速内核
def test_gram_kernel_matches_masked_ridge():
    """列子集 Gram 解必须与 masked Ridge 逐位等价（1e-6 内）。"""
    assert FT.selftest(0) < 1e-6


def test_gram_wide_matches_flat_layout():
    """`wide` 的列选择必须与 `flat_layout` 的列顺序一致（逐位）。"""
    rng = np.random.RandomState(1)
    n = 40
    bank = {g: rng.randn(n, 72 * FT.PER[g]).astype(np.float32)
            for g in ("region_mean", "region_stats", "sub2x2", "point")}
    lay = [3, 17, 44, 60]
    gran = ["region_mean", "region_stats", "sub2x2", "point"]
    A = CM.flat_layout(bank, lay, gran)
    Z = FT.wide(bank)[:, FT.col_index(lay, gran)]
    assert np.allclose(A, Z, atol=1e-6)


# ------------------------------------------------------------------ 观测契约
def _small():
    rng = np.random.RandomState(2)
    xn = rng.randn(24, M.R, M.C).astype(np.float32)
    lay = [0, 7, 30, 71]
    gran = ["region_mean", "region_stats", "sub2x2", "region_mean"]
    return xn, lay, gran


def test_build_normal_is_bitwise_bank_free():
    """无扰动时逐槽读数必须与直接测量逐位一致（不允许有二次读取）。"""
    xn, lay, gran = _small()
    s, st = PT.build(xn, lay, gran, "normal", fill=0.0)
    assert np.array_equal(PT.flat(s, 0.0), CM.flat_layout(
        {g: M.measure(xn, list(range(72)), g)[0] for g in set(gran)}, lay, gran))
    assert st["scalars_visible"] == st["scalars_true"] == 1 + 3 + 4 + 1


def test_known_and_unknown_shift_share_readings():
    """§2.3 硬约束：同一扰动实例下 known/unknown 只差位置元数据。"""
    xn, lay, gran = _small()
    a, _ = PT.build(xn, lay, gran, "shift_common_known", np.random.RandomState(5))
    b, _ = PT.build(xn, lay, gran, "shift_common_unknown", np.random.RandomState(5))
    assert np.array_equal(a["reads"], b["reads"])
    assert not np.allclose(a["coord"], b["coord"])


def test_unknown_loss_exposes_more_budget_than_true():
    xn, lay, gran = _small()
    _, sk = PT.build(xn, lay, gran, "loss_known", np.random.RandomState(3))
    _, su = PT.build(xn, lay, gran, "loss_unknown", np.random.RandomState(3))
    assert su["scalars_visible"] > su["scalars_true"]
    assert su["fill_leak"] is True
    assert sk["n_lost_known"] >= 1 and sk["n_lost_unknown"] == 0


def test_region_plan_is_layout_independent():
    """扰动按区预分配 ⇒ 同一 cond/seed 的 plan 与布局无关。"""
    p1 = PT.region_plan("loss_unknown", 11)
    p2 = PT.region_plan("loss_unknown", 11)
    assert np.array_equal(p1["lost"], p2["lost"])
    assert p1["lost"].sum() >= 1


# ------------------------------------------------------------------ 成本三本账
def test_cost_three_ledgers_differ():
    lay = [0, 1, 2]
    gran = ["region_mean", "region_stats", "sub2x2"]
    c = CM.cost_of(lay, gran)
    assert c["scalars"] == 1 + 3 + 4
    assert c["samples"] == 3 * M.AREA
    assert c["support_px"] == 3 * M.AREA
    assert c["n_derived"] == 3


def test_point_support_is_one_pixel():
    lay = [5]
    c = CM.cost_of(lay, ["point"])
    assert c["scalars"] == 1 and c["samples"] == 1
    c2 = CM.cost_of(lay, ["region_mean"])
    assert c2["samples"] == M.AREA and c2["support_px"] == M.AREA


# ------------------------------------------------------------------ 主体隔离
def test_design_split_never_leaks_test_subjects():
    ds = CM.dataset()
    tr, te = CM.outer(ds, 0)
    dtr, dva, val_s, fit_s = CM.design_split(ds, tr, 0.25, 2026)
    assert set(np.unique(ds.sid[dtr])) & set(np.unique(ds.sid[dva])) == set()
    assert set(np.unique(ds.sid[dtr])) & set(np.unique(ds.sid[te])) == set()
    assert len(val_s) >= 1 and len(fit_s) > len(val_s)


# ------------------------------------------------------------------ 统计
def test_tost_requires_ci_within_margin():
    rng = np.random.RandomState(0)
    tight = rng.normal(0.0, 0.02, 40)          # 差值小且稳定 ⇒ 等效
    noisy = rng.normal(0.0, 3.0, 40)           # 差值点估计为 0 但方差大 ⇒ 不能判等效
    assert CS.tost(tight, 0.30)["equiv"] is True
    assert CS.tost(noisy, 0.30)["equiv"] is False
    assert CS.tost(noisy, 0.30)["p_tost"] is not None


def test_collapse_uses_seed_intersection():
    cells = [
        {"variant": "A", "fold": 0, "seed": 0, "k": 4, "layout_name": "energy",
         "by_subject": {"1": 10.0, "2": 12.0}},
        {"variant": "A", "fold": 0, "seed": 1, "k": 4, "layout_name": "energy",
         "by_subject": {"1": 14.0, "2": 16.0}},
        {"variant": "B", "fold": 0, "seed": 0, "k": 4, "layout_name": "energy",
         "by_subject": {"1": 9.0, "2": 11.0}},
    ]
    diffs, info = CS.collapse(cells, ("A", "B"), 4, "energy")
    # 只用两侧共有的 seed 0 ⇒ A 的 seed1 不得参与
    assert info["seeds_used"] == [0]
    assert np.allclose(sorted(diffs), [1.0, 1.0])


def test_margin_is_prefixed():
    assert CS.MARGIN == 0.30
