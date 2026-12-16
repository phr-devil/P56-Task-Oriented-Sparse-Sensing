# -*- coding: utf-8 -*-
"""投稿前定向审核不变量测试：固定布局复算 / 主体级条件 CI / 有限敏感性 / 覆盖。

只读冻结证据 JSON 与交付图数据，不需要 torch、不需要原始数据。
"""
import csv
import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "_evidence"))

import r77c_derive as DV          # noqa: E402

CONF = DV._load(DV.CONFIRM)
COV = DV._load(DV.COVERAGE)


def _need(d, name):
    if d is None:
        pytest.skip("缺少产物 %s（只读不变量测试）" % name)
    return d


def test_fixed_layout_recompute_matches_frozen_bitwise():
    c = _need(CONF, DV.CONFIRM)
    assert c["version"] == "r77c-confirm-v1"
    assert len(c["recompute_consistency"]) == 5
    for r in c["recompute_consistency"]:
        assert r["max_abs_diff_vs_frozen_by_cond"] == 0.0, r
        assert r["matches"] is True
    assert c["anchors"] and all(a["ok"] for a in c["anchors"].values())
    for f in c["folds"].values():
        assert set(f["nominal_slack_px"]) == {"nominal_opt", "robust_ls"}
        for m in ("nominal_opt", "robust_ls"):
            assert f["nominal_slack_px"][m]["outer"] > 0.0
            assert f["nominal_slack_px"][m]["design"] > 0.0


def test_bootstrap_conditional_ci_signs_and_separation():
    c = _need(CONF, DV.CONFIRM)
    b = c["bootstrap"]
    assert b["n_boot"] == 10000
    m = b["metrics"]
    nd = m["nominal_diff"]["ci95"]
    assert nd["lo"] > 0.0, nd          # 名义代价显著非零
    assert abs(m["nominal_diff"]["point"] - 0.146805) < 1e-5
    for key in ("h_opt_worst_abs", "h_opt_worst_damage"):
        base, rob = m[key]["base"]["ci95"], m[key]["robust"]["ci95"]
        assert rob["hi"] < base["lo"], (key, base, rob)
        assert m[key]["diff"]["ci95"]["hi"] < 0.0
    for key in ("h_test_worst_abs", "h_test_worst_damage"):
        assert m[key]["diff"]["ci95"]["hi"] < 0.0, key
    # 两个改善率分母不同，不得相等
    assert abs(m["h_opt_worst_abs"]["rate"]["point"]
               - m["h_opt_worst_damage"]["rate"]["point"]) > 5.0
    assert (m["h_test_worst_abs"]["rate"]["ci95"]["hi"]
            < m["h_opt_worst_abs"]["rate"]["ci95"]["lo"])


def test_sensitivity_groups_and_failure_directions():
    c = _need(CONF, DV.CONFIRM)
    g = DV.sensitivity_groups(c)
    amps = {x["id"]: x for x in g["stuck_amplitudes"]}
    assert set(amps) == {"stuck_0.0", "stuck_0.8", "stuck_1.6", "stuck_2.4"}
    assert amps["stuck_0.0"]["folds_robust_better"] == 3
    for k in ("stuck_0.8", "stuck_1.6", "stuck_2.4"):
        assert amps[k]["folds_robust_better"] == 5, k
        assert amps[k]["diff_px"] < 0
    assert abs(amps["stuck_1.6"]["diff_px"] + 15.268052) < 1e-5
    # 新增 25 个随机实例，两类噪声全改善，缺测/复合共 12 个方向反转
    rg = g["random_groups"]
    assert set(rg) == {"noise_s", "noise_l", "loss_known", "loss_unknown", "multi_fail"}
    assert sum(v["n"] for v in rg.values()) == 25
    for k in ("noise_s", "noise_l"):
        assert rg[k]["n"] == 5 and rg[k]["n_improve"] == 5 and rg[k]["n_degrade"] == 0
    for k in ("loss_known", "loss_unknown", "multi_fail"):
        assert rg[k]["n"] == 5 and rg[k]["n_degrade"] == 4, k
    assert len(g["failure_conditions"]) == 12
    assert all(x.split(":")[0] in ("loss_known", "loss_unknown", "multi_fail")
               for x in g["failure_conditions"])


def test_coverage_and_subject_isolation():
    c = _need(COV, DV.COVERAGE)
    assert c["version"] == "r77c-coverage-v1"
    s = c["slp_dataset"]
    assert s["n_subjects"] == 102 and s["n_frames"] == 13770
    assert s["unique_record_keys_sid_cov_frm"] == 13770 and s["duplicate_record_keys"] == 0
    assert s["scenes_site_unique"] == [0]
    oc = c["outer_test_subject_coverage"]
    assert oc["n_unique_test_subjects_across_folds"] == 102
    assert oc["every_subject_tested_exactly_once"] is True
    assert len(c["design_split"]) == 5
    for d in c["design_split"]:
        assert d["overlap_test_design_train"] == 0
        assert d["overlap_test_design_val"] == 0
        assert d["overlap_design_train_val"] == 0
    for name, e in c["experiments"].items():
        if name.startswith("R77C"):
            assert e["uses_2000_frame_cap"] is False, name
    assert c["experiments"]["historical_R69_R75"]["uses_2000_frame_cap"] is True


def test_figdata_and_tables_sync():
    p = os.path.join(ROOT, "_release", "FIGDATA.json")
    if not os.path.exists(p):
        pytest.skip("缺少 _release/FIGDATA.json")
    d = json.load(open(p, encoding="utf-8"))
    assert d["version"] == "figdata-final-3"
    b4 = d["r77"]["B4_robust"]
    assert "confirm" in b4["data"] and "sensitivity" in b4["data"]
    eb = b4["meta"]["error_bar"]
    assert "95% CI" in eb and "bootstrap" in eb and "主体" in eb
    c = _need(CONF, DV.CONFIRM)
    m0 = c["bootstrap"]["metrics"]["h_opt_worst_abs"]["robust"]["ci95"]
    m1 = b4["data"]["confirm"]["bootstrap"]["metrics"]["h_opt_worst_abs"]["robust"]["ci95"]
    assert set(m0) == {"lo", "hi"} and set(m1) == {"lo", "hi"}
    assert all(abs(m0[k] - m1[k]) < 1e-9 for k in ("lo", "hi"))

    td = os.path.join(ROOT, "_release", "figures", "tables")
    if not os.path.isdir(td):
        pytest.skip("缺少交付表明细目录")
    with open(os.path.join(td, "T5_robust_design.csv"), encoding="utf-8") as f:
        hdr5 = next(csv.reader(f))
    for col in ("h_opt_I_abs_ci95_lo_pct", "h_opt_I_damage_ci95_hi_pct",
                "nominal_diff_ci95_lo_px", "h_test_I_damage_ci95_hi_pct"):
        assert col in hdr5, col
    for name, ncol, nrow in (("T10_robust_sensitivity.csv", 24, 29),
                             ("T11_robust_confirm_ci.csv", 6, 17)):
        with open(os.path.join(td, name), encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert len(rows[0]) == ncol, (name, len(rows[0]))
        assert len(rows) - 1 == nrow, (name, len(rows) - 1)
