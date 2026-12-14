# -*- coding: utf-8 -*-
"""R77-Final-Patch 不变量测试：派生统计口径。

覆盖六项修正中**可由机器判定**的部分（N02 / N05 / N07 / N08 / N13）：
只断言"口径是否被正确分离"，不断言新的数值结论；数值锚点由
`_evidence/r77c_derive.py --check` 与 CI 同时复核。

这些测试只读冻结证据 JSON，不需要 torch、不需要原始数据。
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "_evidence"))

import r77c_derive as DV          # noqa: E402

BED = DV._load(DV.BED)
IAC = DV._load(DV.IACS)


def _need(d, name):
    if d is None:
        pytest.skip("缺少冻结证据 %s（只读派生，不重跑实验）" % name)
    return d


# ------------------------------------------------------------------ N02
def test_bedpress_folds_are_unequal_so_fold_equal_is_not_subject_equal():
    """不等大的折 ⇒ 折等权与主体等权必须不同（旧版把两者写成同一个字段）。"""
    bed = _need(BED, DV.BED)
    sizes = [len(c["test_subjects"]) for c in bed["cells"]]
    assert sorted(sizes) == [2, 2, 3, 3, 3], sizes
    agg = DV.bedpress_agg(bed)
    for m, v in agg.items():
        assert v["n_subject"] == 13, (m, v["n_subject"])
        assert abs(v["subj_equal"] - v["fold_equal"]) > 1e-6, m


def test_bedpress_subject_equal_matches_independent_pooling():
    """主体等权必须等于"跨折池化 13 个 per_subject 再平均"。"""
    bed = _need(BED, DV.BED)
    agg = DV.bedpress_agg(bed)
    for m, v in agg.items():
        ps = {}
        for c in bed["cells"]:
            ps.update(c["rows"][m]["per_subject"])
        assert len(ps) == 13
        assert v["subj_equal"] == pytest.approx(sum(ps.values()) / 13.0, abs=1e-12)


def test_bedpress_paired_mean_equals_subject_equal_difference():
    """配对差均值 = 两方法主体等权均值之差（同源恒等式）。"""
    bed = _need(BED, DV.BED)
    agg = DV.bedpress_agg(bed)
    for p in DV.bedpress_paired(bed, agg):
        assert p["matches"], p
        assert p["n_subject"] == 13


def test_bedpress_ranking_unchanged_by_aggregation_fix():
    """本次修正只改统计层级，不改变方法排序。"""
    bed = _need(BED, DV.BED)
    agg = DV.bedpress_agg(bed)
    g = agg["greedy_fixed"]["subj_equal"]
    for b in ("energy", "uniform", "random"):
        assert g < agg[b]["subj_equal"], b


# ------------------------------------------------------------------ N05 / N08
def test_two_improvement_rates_have_different_denominators():
    """I_abs 与 I_damage 的分母不同 ⇒ 同一方法的两个百分数不得相等。"""
    iac = _need(IAC, DV.IACS)
    r = DV.robust_rates(iac)
    for m in ("robust_ls", "robust_greedy", "iacs"):
        h = r[m]["h_opt"]
        assert abs(h["I_abs_pct"] - h["I_damage_pct"]) > 1.0, m
        # 绝对误差降低率必须由 (W_ref - W)/W_ref 得到
        w_ref = r["_ref"]["h_opt_worst_abs_px"]
        assert h["I_abs_pct"] == pytest.approx(100 * (1 - h["worst_abs_px"] / w_ref),
                                               abs=1e-9)


def test_h_test_is_much_smaller_than_h_opt():
    """未优化扰动集合上的改善远小于已优化集合（不得互为泛化率）。"""
    iac = _need(IAC, DV.IACS)
    r = DV.robust_rates(iac)
    h, t = r["robust_ls"]["h_opt"], r["robust_ls"]["h_test"]
    assert t["I_damage_pct"] < 0.75 * h["I_damage_pct"]
    assert t["worst_abs_px"] < h["worst_abs_px"]


def test_perturbation_sets_are_disjoint_and_leave_two_out():
    """H_OPT 与 H_TEST 互斥；12 个条件中有 2 个既不优化也不检验（已知子集档）。"""
    iac = _need(IAC, DV.IACS)
    a, b = set(iac["H_opt"]), set(iac["H_test"])
    assert not (a & b)
    assert (len(a), len(b)) == (5, 4)
    assert "normal" not in a and "normal" not in b
    left = {"normal", "shift_common_known", "shift_common_unknown",
            "shift_zeromean_known", "shift_zeromean_unknown",
            "loss_known", "loss_unknown", "noise_s", "noise_l",
            "drift", "stuck", "multi_fail"} - a - b
    assert left == {"normal", "shift_zeromean_known", "loss_known"}, left


# ------------------------------------------------------------------ N07
def test_declared_cap_was_not_enforced_for_nominal_opt():
    """记录到的越界必须如实保留：nominal_opt 的声明上限从未生效。"""
    iac = _need(IAC, DV.IACS)
    bud = DV.budget_audit(iac)["methods"]
    n = bud["nominal_opt"]
    assert n["declared_cap"] == 200
    assert n["used_max"] > n["declared_cap"]
    assert n["cap_enforced"] is False
    assert bud["robust_ls"]["used_per_fold"] == [300] * 5


def test_budget_audit_reports_only_recoverable_counts():
    """无法从记录恢复的量必须标 None / 不出现，不得反推。"""
    iac = _need(IAC, DV.IACS)
    bud = DV.budget_audit(iac)
    assert "候选请求次数" in bud["_note"]
    for m, v in bud["methods"].items():
        assert set(v["used_per_fold"]) <= set(
            c["calls"][m]["used"] for c in iac["cells"])


# ------------------------------------------------------------------ N13
def test_robust_layouts_stay_at_region_mean():
    """6 个鲁棒方法的 5 折最终布局粒度全部是 region_mean。"""
    iac = _need(IAC, DV.IACS)
    g = DV.gran_attribution(iac)
    assert g["robust_ls"]["distinct_granularities"] == ["region_mean"]
    for m, v in g.items():
        assert v["all_region_mean"], m
        assert len(v["layout_per_fold"]) == 5
        assert all(len(lay) == 12 for lay in v["layout_per_fold"]), m


# ------------------------------------------------------------------ 派生入口
def test_derive_checks_pass():
    """`r77c_derive.checks()` 的全部恒等式必须通过。"""
    ok, msgs = DV.checks()
    assert ok, [m for m in msgs if m.startswith("FAIL")]
