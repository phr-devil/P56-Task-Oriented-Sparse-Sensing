# -*- coding: utf-8 -*-
"""R77 方法测试：多粒度测量 / 扰动契约 / 统计口径 / 折内预处理（全部合成数据）。"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "_evidence"))

import r77_contract as KC       # noqa: E402
import r77_measure as MS        # noqa: E402
import r77_prep as PP           # noqa: E402
import r77_stats as ST          # noqa: E402


@pytest.fixture
def P():
    rng = np.random.RandomState(0)
    return rng.randint(0, 60, size=(6, 192, 84)).astype(np.uint8)


# ------------------------------------------------------------------ 测量
def test_measure_kinds_shapes(P):
    lay = [38, 40, 9, 21]
    for kd, per in (("point", 1), ("region_mean", 1), ("sub2x2", 4),
                    ("region_stats", 3), ("full", MS.AREA)):
        X, meta = MS.measure(P, lay, kd)
        assert X.shape == (6, per * len(lay))
        assert meta["n_scalars"] == per * len(lay)
        assert meta["feature_dim"] == X.shape[1]
        assert meta["n_regions"] == len(lay)


def test_measure_granularity_isolation(P):
    lay = [38, 40, 9, 21]
    for kd in ("point", "region_mean", "sub2x2", "region_stats"):
        r = MS.assert_no_hidden_info(P, lay, kd, seed=3)
        assert r["ok"], (kd, r)
        assert r["max_abs_diff"] == 0.0


def test_cost_accounting_is_explicit():
    c = MS.cost("region_mean", 4)
    assert c["n_regions"] == 4 and c["n_scalars"] == 4
    assert c["coverage_px"] == 4 * MS.AREA
    # 四本账各自独立
    assert c["nominal_cover_px"] == c["actual_support_px"] == 4 * MS.AREA
    assert "传感器" in c["note"]        # 明确不把标量数当硬件数
    assert MS.cost("sub2x2", 4)["n_scalars"] == 16
    assert MS.cost("full", 4)["n_scalars"] == 4 * MS.AREA


def test_plan_three_objectives_differ():
    cr = MS.plan("C-R", 4)
    cs = MS.plan("C-S", 12)
    ca = MS.plan("C-A", 4 * MS.AREA)
    assert all(cr[k]["k"] == 4 for k in cr)
    # C-S：真预算约束（floor），不做 ceil 超预算
    assert cs["sub2x2"]["k"] == 3 and cs["region_stats"]["k"] == 4
    assert cs["sub2x2"]["n_readouts"] == 12 <= 12
    # full 每区需 224 个读数 ⇒ B=12 不可行，不得强行纳入等预算比较
    assert cs["full"]["k"] == 0 and cs["full"]["feasible"] is False
    # C-A：等面积分区下与 C-R 重合（region_mean），point 因 1 px/区而不可行
    assert ca["region_mean"]["k"] == 4
    assert ca["point"]["feasible"] is False and "caveat" in ca["point"]
    assert "equivalent_to" in ca["region_mean"]


def test_to_field_does_not_invent_detail(P):
    lay = [38, 40]
    X, meta = MS.measure(P[:1], lay, "region_mean")
    F, mask = MS.to_field(X, meta, fill=0.0)
    assert F.shape == (1, 1, 192, 84) and mask.shape == F.shape
    ys, xs = MS.RSLICES[lay[0]]
    blk = F[0, 0, ys, xs]
    assert np.allclose(blk, blk.flat[0])          # 区域内常数
    assert blk.flat[0] == pytest.approx(X[0, 0], abs=1e-5)


def test_region_stats_field_is_lossless_multichannel(P):
    """M1：region_stats 的场必须是 mean/max/std 三通道，不能只留均值。"""
    lay = [38, 40]
    X, meta = MS.measure(P, lay, "region_stats")
    F, _m = MS.to_field(X, meta, fill=0.0)
    assert F.shape[1] == 3
    for i, r in enumerate(lay):
        ys, xs = MS.RSLICES[r]
        for ch in range(3):
            assert F[:, ch, ys, xs].mean((1, 2)) == pytest.approx(X[:, 3 * i + ch], abs=1e-5)


def test_point_support_is_one_pixel_not_whole_region():
    """M2：单点的实际支持是 1 px/区，measure 与 cost 必须一致。"""
    c = MS.cost("point", 4)
    assert c["actual_support_px"] == 4
    assert c["nominal_cover_px"] == 4 * MS.AREA      # 名义足迹仍是 4 个区
    P = np.random.RandomState(0).rand(2, 192, 84).astype(np.float32)
    X, meta = MS.measure(P, [38, 40, 9, 21], "point")
    assert meta["actual_support_px"] == 4
    assert meta["n_samples_total"] == 4
    assert meta["n_readouts"] == 4


def test_region_stats_readouts_are_derived_not_samples():
    """M3：3 个输出特征来自 224 个底层采样，不能当成 3 次采样。"""
    c = MS.cost("region_stats", 4)
    assert c["n_readouts"] == 12 and c["n_derived_per_region"] == 3
    assert c["n_samples_per_region"] == MS.AREA
    assert c["n_samples_total"] == 4 * MS.AREA


# ------------------------------------------------------------------ 契约
def test_nine_conditions_present():
    assert len(KC.CONDITIONS) == 9
    assert set(KC.CONDITIONS) == {
        "normal", "shift_known", "shift_unknown", "loss_known", "loss_unknown",
        "noise", "drift", "stuck", "multi_fail"}


def test_known_vs_unknown_mask_semantics():
    xn = np.ones((192, 84), np.float32)
    lay = [38, 40, 9, 21]
    kn = KC.make(xn, lay, "loss_known", x0=0.0, drop=[38])
    un = KC.make(xn, lay, "loss_unknown", x0=0.0, drop=[38])
    m = KC._RM[38]
    assert kn.mask[m].max() == 0.0            # 已知失效：掩码告诉模型
    assert un.mask[m].min() == 1.0            # 未知失效：掩码不说
    assert kn.n_lost == 1 and un.n_lost == 1
    # 未知失效 le 不得把真实有效预算透给模型
    assert kn.exposed_budget == 3 and kn.true_budget == 3
    assert un.exposed_budget == 4 and un.true_budget == 3
    assert not kn.fill_leak and un.fill_leak
    assert un.exposed_positions is None


def test_shift_counts_out_of_bounds():
    xn = np.zeros((192, 84), np.float32)
    obs = KC.make(xn, [0, 1, 2, 3], "shift_known", x0=0.0, dr=-1, dc=0)
    assert obs.n_out_of_bounds == 4
    assert obs.true_budget == 0 and obs.exposed_budget == 0
    # 槽数组不压缩：仍是 4 个槽，只改状态
    assert len(obs.slot_status) == 4
    assert all(s == KC.SLOT_OOB for s in obs.slot_status)
    assert obs.slot_actual == [-1, -1, -1, -1]


def test_rigid_shift_has_no_collision_but_per_region_shift_can():
    """刚体平移不产生碰撞；逐区不同位移才会（R68 的隐含前提显式化）。"""
    xn = np.zeros((192, 84), np.float32)
    obs = KC.make(xn, [0, 6, 12, 18], "shift_known", x0=0.0, dr=1, dc=0)
    assert obs.n_collisions == 0
    assert obs.n_unique_actual == 4
    # 逐槽位移：把第 2 槽(区域 40)移到区域 38，与第 1 槽重合
    o2 = KC.make(xn, [38, 40, 9, 21], "shift_known", x0=0.0,
                 jitter=[(0, 0), (0, -2), (0, 0), (0, 0)])
    assert o2.slot_actual[:2] == [38, 38]
    assert o2.n_collisions == 1 and o2.n_unique_actual == 3
    # 重复读取不增加有效信息量
    assert o2.info_units == 3


def test_legal_observation_shape_and_fill():
    xn = np.ones((192, 84), np.float32)
    obs = KC.make(xn, [38], "normal", x0=-0.5)
    o = obs.legal()
    assert o["field"].shape == (2, 192, 84)
    outside = ~KC._RM[38]
    assert np.allclose(o["field"][0][outside], -0.5)
    assert np.allclose(o["field"][1][KC._RM[38]], 1.0)
    assert o["budget"] == 1 and o["positions"] == [38]


def test_shift_known_and_unknown_share_readings():
    """C1：已知/未知偏移必须用**同一批读数**，只差位置元数据。"""
    rng = np.random.RandomState(0)
    xn = rng.rand(192, 84).astype(np.float32)
    lay = [38, 40, 9, 21]
    r = KC.shift_readings_identical(xn, lay, x0=0.0, dr=1, dc=0)
    assert r["ok"], r
    assert r["readings_identical"] and r["metadata_differs"]
    kn = KC.make(xn, lay, "shift_known", x0=0.0, dr=1, dc=0)
    un = KC.make(xn, lay, "shift_unknown", x0=0.0, dr=1, dc=0)
    assert kn.exposed_positions is not None
    assert un.exposed_positions is None
    # 关键：未知偏移的读数落在**名义**槽位，实际位置字段不进模型
    assert un.slot_placement == un.slot_nominal
    assert kn.slot_placement == kn.slot_actual


def test_information_isolation_holds_for_hidden_regions():
    """C4：反事实比较必须用同一随机数状态（噪声/漂移实现逐位相同）。"""
    xn = np.random.RandomState(0).rand(192, 84).astype(np.float32)
    lay = [38, 40, 9, 21]
    hidden = [r for r in range(72) if r not in lay]
    f = lambda o: np.array([float(o["field"].sum()), float(o["budget"])])  # noqa: E731
    for cond, kw in (("normal", {}), ("noise", {"sigma": 0.3}),
                     ("drift", {}), ("stuck", {})):
        r = KC.information_isolation(f, xn, lay, cond, hidden, x0=0.0, **kw)
        assert r["ok"], (cond, r)
        assert r["input_max_abs_diff"] == 0.0


# ------------------------------------------------------------------ 统计
def test_pp_is_not_pct():
    a = {"s1": 13.0, "s2": 26.0}
    b = {"s1": 10.0, "s2": 20.0}
    nom = {"s1": 12.5, "s2": 25.0}
    pp = ST.paired(a, b, nominal=nom, mode="pp")
    pc = ST.paired(a, b, mode="pct")
    assert pp["values"][0] == pytest.approx(100 * 3 / 12.5)
    assert pc["values"][0] == pytest.approx(100 * 3 / 10)
    assert not np.allclose(pp["values"], pc["values"])


def test_paired_uses_common_subjects_only():
    a = {"s1": 1.0, "s2": 2.0, "s3": 3.0}
    b = {"s2": 1.0, "s3": 1.0}
    d = ST.paired(a, b, mode="diff")
    assert d["sids"] == ["s2", "s3"] and d["n"] == 2


def test_zero_denominator_is_counted_not_filled():
    a = {"s1": 1.0, "s2": 2.0}
    b = {"s1": 0.0, "s2": 1.0}
    d = ST.paired(a, b, mode="pct")
    assert d["n"] == 1 and d["n_skipped_zero_denom"] == 1


def test_bootstrap_ci_brackets_mean():
    rng = np.random.RandomState(1)
    v = rng.normal(1.0, 0.2, 200)
    ci = ST.bootstrap_ci(v, n_boot=2000, seed=5)
    assert ci["lo"] < v.mean() < ci["hi"]
    assert "重训" in ci["caveat"]


def test_mdd_is_not_a_significance_test():
    v = np.random.RandomState(2).normal(0, 0.2, 50)
    m = ST.mdd(v)
    assert m["mdd"] > 0
    assert "不作显著性判据" in m["note"]


def test_holm_is_monotone_and_bounded():
    out = ST.holm([("A", 0.001), ("B", 0.02), ("C", 0.5)])
    adj = [out[k]["p_holm"] for k in ("A", "B", "C")]
    assert adj == sorted(adj)
    assert all(0 <= x <= 1 for x in adj)
    assert out["A"]["p_holm"] == pytest.approx(0.003)


def test_mean_of_max_differs_from_max_of_mean():
    per = {"c1": {"s1": 1.0, "s2": 5.0}, "c2": {"s1": 5.0, "s2": 1.0}}
    mom = ST.mean_of_max(per)
    assert mom == {"s1": 5.0, "s2": 5.0}
    assert np.mean(list(mom.values())) == 5.0
    k, v = ST.max_of_mean(per)
    assert v == pytest.approx(3.0)     # 先平均再取最大


# ------------------------------------------------------------------ 预处理
def test_preproc_fits_only_on_train_index():
    rng = np.random.RandomState(0)
    P = rng.randint(0, 60, size=(20, 192, 84)).astype(np.uint8)
    J = rng.rand(20, 14, 2).astype(np.float32) * [84, 192]
    V = np.ones((20, 14), np.uint8)
    sid = np.repeat(np.arange(10), 2)
    tr = np.arange(12)
    pr = PP.fit(P, J, V, tr, sid, fold=0, scope="outer_train")
    mu_train, sd_train = PP.fold_stats(P, tr)
    assert pr.mu == pytest.approx(mu_train)
    assert pr.sd == pytest.approx(sd_train)
    assert pr.x0 == pytest.approx((0 - mu_train) / sd_train)
    assert len(pr.subjects) == len(set(sid[tr].tolist()))


def test_preproc_roundtrip():
    import tempfile
    rng = np.random.RandomState(0)
    P = rng.randint(0, 60, size=(10, 192, 84)).astype(np.uint8)
    J = rng.rand(10, 14, 2).astype(np.float32) * [84, 192]
    V = np.ones((10, 14), np.uint8)
    sid = np.arange(10)
    pr = PP.fit(P, J, V, np.arange(6), sid, fold=1, scope="outer_train")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "p.json"
        pr.to_json(str(p))
        pr2 = PP.Preproc.from_json(str(p))
    assert pr2.mu == pr.mu and pr2.sd == pr.sd
    assert np.allclose(pr2.prior, pr.prior)


def test_preproc_fill_uses_own_x0():
    rng = np.random.RandomState(0)
    P = rng.randint(0, 60, size=(8, 192, 84)).astype(np.uint8)
    J = rng.rand(8, 14, 2).astype(np.float32) * [84, 192]
    V = np.ones((8, 14), np.uint8)
    pr = PP.fit(P, J, V, np.arange(8), np.arange(8), fold=0, scope="outer_train")
    xn = pr.apply(P)
    keep = np.zeros((192, 84), np.float32)
    keep[0:16, 0:14] = 1
    v = pr.fill(xn[0], keep)
    assert v[0, 0] == pytest.approx(xn[0, 0, 0], abs=1e-5)
    assert v[100, 50] == pytest.approx(pr.x0, abs=1e-5)


def test_nested_alpha_declares_r72_policy():
    d = PP.nested_alpha(strict=True)
    assert d["policy"] == "strict_inner"
    assert d["r72_actual"] == "outer_train_cv"
    assert d["r72_needs_rerun"] is True
