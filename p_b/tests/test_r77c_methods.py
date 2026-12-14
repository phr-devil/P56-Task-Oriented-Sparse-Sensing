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
import r77c_common as CM           # noqa: E402
import r77c_fast as FT             # noqa: E402
import r77c_pert as PT             # noqa: E402
import r77c_stats as CS            # noqa: E402

# 注意：本文件**不**导入 r77_train（它 import torch）。
# 门禁在 CI 上不安装 torch，因此这里只依赖 numpy 级模块；
# 需要 torch 的断言请写在 test_r77_semantics.py 并用 pytest.importorskip("torch")。


# ------------------------------------------------------------------ 快速内核
def test_gram_kernel_matches_masked_ridge():
    """列子集 Gram 解必须与 masked Ridge 逐位等价（1e-6 内）。

    参照实现 `r77_train.Ridge` 依赖 torch；CI 门禁不安装 torch，故此处跳过
    （本地全量环境下该断言必跑，是 Gram 内核精确性的唯一硬校验）。
    """
    pytest.importorskip("torch")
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
def _require_slp():
    """SLP 缓存按许可不入库（CI 上不存在）⇒ 数据依赖的断言在此环境跳过。"""
    import os
    root = os.path.join(os.path.dirname(__file__), "..", "..")
    if not os.path.exists(os.path.join(root, "_data_staging", "R55", "slp_cache.npz")):
        pytest.skip("SLP 缓存未就位（许可限制，不入库）；本断言需本地数据")


def _require_bedpress():
    import os
    root = os.path.join(os.path.dirname(__file__), "..", "..")
    if not os.path.exists(os.path.join(root, "_data_staging", "R55", "bedpress_cfg.npz")):
        pytest.skip("BedPress 配置未就位（不入库）；本断言需本地数据")


def test_design_split_never_leaks_test_subjects():
    _require_slp()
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


# ------------------------------------------------------------------ R77-D §2.1 约束
class _StubRisk:
    """最小 Risk 替身：只实现 tri/cost/r，用于检验搜索是否真的执行约束。"""

    B = 12
    opt = ("h",)

    def __init__(self, ref):
        self.ref = ref
        self.calls = 0
        self._cache = {}

    def cost(self, gran):
        return len(gran)

    def r(self, layout, gran):
        key = (tuple(int(x) for x in layout), tuple(gran))
        if key in self._cache:
            return self._cache[key]
        self.calls += 1
        s = key[0]
        if not s:
            self._cache[key] = None
            return None
        n_hi = len([x for x in s if x >= 50])       # 高风险区：压 worst 但抬 nom
        n_mid = len([x for x in s if 20 <= x < 50])  # 中风险区：小幅压 worst
        nom = 10.0 + 0.45 * n_hi + 0.05 * n_mid
        worst = 40.0 - 6.0 * n_hi - 3.0 * n_mid
        per = {"normal": nom, "h": worst}
        self._cache[key] = per
        return per

    tri = __import__("r77c_iacs").Risk.tri


def test_risk_tri_puts_violation_before_worst():
    R = _StubRisk(ref=10.0)
    feasible = R.tri([0, 20], ["region_mean"] * 2, R.ref)     # nom 10.05, worst 37
    violating = R.tri([0, 50], ["region_mean"] * 2, R.ref)    # nom 10.45, worst 34
    assert feasible[0] == 0.0 and violating[0] > 0.0
    assert violating[1] < feasible[1]          # 违反者 worst 更好
    assert feasible < violating                # 但字典序上更差 ⇒ 违反者被判更劣


def test_robust_ls_enforces_nominal_constraint():
    import r77c_iacs as IACS
    start = ([0, 1], ["region_mean", "region_mean"])
    Rc = _StubRisk(ref=10.0)
    lay_c, _ = IACS.m_robust_ls(Rc, None, 12, start, Rc.ref, seed=0,
                                max_calls=400, constrained=True)
    Ru = _StubRisk(ref=10.0)
    lay_u, _ = IACS.m_robust_ls(Ru, None, 12, start, Ru.ref, seed=0,
                                max_calls=400, constrained=False)
    nom_c = Rc.tri(lay_c, ["region_mean"] * len(lay_c), Rc.ref)[2]
    nom_u = Ru.tri(lay_u, ["region_mean"] * len(lay_u), Ru.ref)[2]
    assert nom_c <= Rc.ref + IACS.EPS + 1e-9        # 约束内解确实可行
    assert nom_u > Ru.ref + IACS.EPS                # 无约束对照确实越界


def test_random_search_uses_full_budget():
    import r77c_iacs as IACS
    R = _StubRisk(ref=10.0)
    lay, gran = IACS.m_random(R, None, 12, R.ref, seed=0, max_calls=8)
    assert len(lay) == 12 and len(gran) == 12


# ------------------------------------------------------------------ R77-D §2.3 统计
def test_claim_never_reports_detectable_when_both_tests_fail():
    txt = CS._claim(False, False, False, 0.9, 0.30)
    assert "证据不足" in txt
    assert "可检出差异" not in txt.replace("未检出差异", "")


def test_claim_allows_equivalence_and_nonzero_difference():
    txt = CS._claim(True, True, True, 0.12, 0.30)
    assert "等效" in txt and "显著" in txt


def test_claim_distinguishes_single_and_family_equivalence():
    a = CS._claim(True, True, False, 0.0, 0.30)
    b = CS._claim(True, False, False, 0.0, 0.30)
    assert "族内同时等效" in a
    assert "族内同时等效未通过" in b


def test_variance_split_uses_paired_difference_not_level():
    cells = []
    for fold, (a, b) in enumerate(((11.0, 10.0), (21.0, 20.0))):
        for var, val in (("A", a), ("B", b)):
            cells.append({"variant": var, "fold": fold, "seed": 0, "k": 4,
                          "layout_name": "energy",
                          "by_subject": {"1": val, "2": val}})
    v = CS.variance_split(cells, ("A", "B"), 4, "energy")
    # 配对差恒为 1 ⇒ 折间离散必须是 0；旧公式（两个模型水平混合）会给出 ~7.07
    assert v["sd_fold_of_paired_diff"] == 0.0
    assert abs(v["mean_paired_px"] - 1.0) < 1e-9
    assert v["retrain_var_available"] is False     # 单种子 ⇒ 不能估重训方差


# ------------------------------------------------------------------ R77-D §2.2 BedPress
def test_bedpress_audit_is_consistent():
    _require_bedpress()
    import r77c_bedpress as BP
    a = BP.audit()
    assert a["n_config"] == 325 and a["n_subject"] == 13
    assert a["n_duplicate_key"] == 0 and a["n_nan_C"] == 0
    assert all(v == 25 for v in a["per_subject_n"].values())


def test_ridge_raw_prediction_is_target_scale_invariant():
    """B1 的结论：单一 α 的岭，原始单位预测对目标标准化尺度是精确不变的。"""
    import r77c_bedpress as BP
    rng = np.random.RandomState(0)
    X = rng.normal(size=(120, 6))
    Y = rng.normal(size=(120, 2))
    scale_a = np.array([1.0, 1.0])
    scale_b = np.array([13.0, 3.4])
    outs = []
    for s in (scale_a, scale_b):
        f = BP.Fit(1.0).fit(X, Y / s)
        outs.append(f.predict(X) * s)
    assert np.abs(outs[0] - outs[1]).max() < 1e-9
