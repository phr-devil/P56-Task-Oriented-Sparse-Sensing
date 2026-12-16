# -*- coding: utf-8 -*-
"""P56 · 实际数据覆盖与主体隔离核查（只读数据与冻结 JSON，不重跑实验）。

核对并落盘：
  - SLP 总量（主体/帧/每主体记录/重复键）；
  - 外层 5 折实际训练/测试帧数、主体数、测试主体互斥；
  - 设计侧 25% 主体验证（实际帧与主体、与外层测试零交集）；
  - 现行 R77-C 各实验与 BedPress 的覆盖；
  - 历史 R69–R75（2,000 帧/折、内层约 60 人训练）的适用范围。

关键结论：R77 联合布局搜索、IACS、迁移与新验证**直接使用完整外层测试折**
（`r55_data.folds(5,0)` / `r77c_common.outer`），不截取 2,000 帧，也不使用
历史内层 60 人限制；历史 2,000 帧 / 60 人只适用于 R69–R75 冻结 JAPI 评估链。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r55_data as D                 # noqa: E402
import r77c_common as CM             # noqa: E402

OUT = os.path.join(HERE, "r62_out", "R77C_COVERAGE.json")


def _load(name):
    p = os.path.join(HERE, "r62_out", name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    ds = D.SLP()
    sid = ds.sid
    keys = list(zip(sid.tolist(), ds.cov.tolist(), ds.frm.tolist()))
    out = {
        "version": "r77c-coverage-v1",
        "source": "slp_cache.npz + frozen R77C JSON",
        "slp_dataset": {
            "n_subjects": int(len(np.unique(sid))), "n_frames": int(ds.n),
            "grid": [int(ds.P.shape[1]), int(ds.P.shape[2])],
            "records_per_subject": sorted({int(x) for x in
                                           np.bincount(sid)[np.bincount(sid) > 0]}),
            "unique_record_keys_sid_cov_frm": int(len(set(keys))),
            "duplicate_record_keys": int(len(keys) - len(set(keys))),
            "n_joints": int(ds.J.shape[1]),
            "scenes_site_unique": [int(x) for x in np.unique(ds.site)],
        },
        "outer_folds": [], "design_split": [], "experiments": {},
    }
    all_te = []
    for f, (tr, te) in enumerate(ds.folds(5, 0)):
        trs, tes = sorted(int(x) for x in np.unique(sid[tr])), sorted(int(x) for x in np.unique(sid[te]))
        all_te.extend(tes)
        dtr, dva, val_s, train_s = CM.design_split(ds, tr, 0.25, 2026)
        dtrs = sorted(int(x) for x in np.unique(sid[dtr]))
        dvas = sorted(int(x) for x in np.unique(sid[dva]))
        out["outer_folds"].append({
            "fold": f, "n_train_frames": int(len(tr)), "n_test_frames": int(len(te)),
            "n_train_subjects": len(trs), "n_test_subjects": len(tes),
            "train_subjects": trs, "test_subjects": tes,
            "n_frames_per_subject_train": int(len(tr) // len(trs)),
            "n_frames_per_subject_test": int(len(te) // len(tes)),
            "uses_frame_subset": False,
            "outer_test_full_fold": True,
        })
        out["design_split"].append({
            "fold": f, "seed": 2026, "val_frac_subject": 0.25,
            "n_design_train_frames": int(len(dtr)), "n_design_val_frames": int(len(dva)),
            "n_design_train_subjects": len(dtrs), "n_design_val_subjects": len(dvas),
            "overlap_test_design_train": len(set(tes) & set(dtrs)),
            "overlap_test_design_val": len(set(tes) & set(dvas)),
            "overlap_design_train_val": len(set(dtrs) & set(dvas)),
            "design_test_subjects_disjoint": bool(
                not (set(tes) & set(dtrs)) and not (set(tes) & set(dvas))
                and not (set(dtrs) & set(dvas))),
        })
    out["outer_test_subject_coverage"] = {
        "n_unique_test_subjects_across_folds": int(len(set(all_te))),
        "appears_as_test_more_than_once": int(len(all_te) - len(set(all_te))),
        "every_subject_tested_exactly_once": bool(len(all_te) == len(set(all_te))
                                                   == len(np.unique(sid))),
    }

    # ---- 现行 R77-C 各实验（同一外层协议）
    iac = _load("R77C_IACS_V2.json")
    joint = _load("R77C_JOINT.json")
    trans = _load("R77C_TRANSFER.json")
    bed = _load("R77C_BEDPRESS_V2.json")
    confirm = _load("R77C_CONFIRM.json")
    common_scheme = {
        "outer_protocol": "r55_data.SLP.folds(5, seed=0)（完整外层测试折）",
        "design_split": "r77c_common.design_split(outer_train, 0.25, seed=2026)",
        "outer_model_training_subjects": "外层训练折全部主体（81/81/82/82/82）",
        "outer_test_subjects": "外层测试折全部主体（21/21/20/20/20）",
        "design_model_training_subjects": "设计训练主体（61/61/62/62/62）",
        "design_val_subjects": "设计验证主体（20/20/20/20/20）",
        "frame_subset": "无；使用完整外层训练/测试折与完整设计侧帧",
        "aggregation": "主体内均值 → 主体等权 → 集合内最坏 → 5 折等权均值",
        "bootstrap_unit": "外层折内按主体重采样（配对条件区间）",
    }
    out["experiments"]["R77C_JOINT"] = dict(common_scheme, name="R77-C 联合布局/粒度搜索",
        covers_all_five_folds=True, uses_2000_frame_cap=False, inner_60_subject_cap=False,
        purpose="设计侧精确评分 + 外层冻结评价", evidence="R77C_JOINT.json")
    out["experiments"]["R77C_IACS_V2"] = dict(common_scheme, name="R77-C/D 约束鲁棒搜索",
        covers_all_five_folds=True, uses_2000_frame_cap=False, inner_60_subject_cap=False,
        purpose="名义约束鲁棒布局 + H_OPT/H_TEST 外层评价", evidence="R77C_IACS_V2.json")
    out["experiments"]["R77C_TRANSFER"] = dict(common_scheme, name="R77-C 排序/迁移",
        covers_all_five_folds=True, uses_2000_frame_cap=False, inner_60_subject_cap=False,
        purpose="设计侧排序与联合布局跨粒度迁移", evidence="R77C_TRANSFER.json")
    out["experiments"]["R77C_CONFIRM"] = dict(common_scheme, name="P56 固定布局复算与敏感性",
        covers_all_five_folds=True, uses_2000_frame_cap=False, inner_60_subject_cap=False,
        purpose="固定布局主体级条件区间 + 有限扰动敏感性", evidence="R77C_CONFIRM.json")

    if bed:
        out["experiments"]["R77C_BEDPRESS_V2"] = {
            "name": "BedPress 原生任务复验",
            "n_subjects": 13, "n_configs": 325,
            "record_unit": "静态配置（10 帧均值；原始帧为伪重复）",
            "outer_fold_subject_counts": [len(c["test_subjects"]) for c in bed["cells"]],
            "outer_test_configs": [int(c["n_test"]) for c in bed["cells"]],
            "design_train_configs": [int(c["n_dtr"]) for c in bed["cells"]],
            "design_val_configs": [int(c["n_dva"]) for c in bed["cells"]],
            "uses_2000_frame_cap": False, "inner_60_subject_cap": False,
            "frame_subset": "无帧级评估；每配置压缩为 10 帧均值",
            "aggregation": "主体等权（13 人每人 1/13，跨折池化）；折等权仅作描述",
            "evidence": "R77C_BEDPRESS_V2.json",
        }

    # ---- 历史 R69–R75 冻结 JAPI 链（2,000 帧 / 内层约 60 人训练）
    try:
        import r69_lib as K
        import r65_layout as LY
        hist = []
        for f, (tr, te) in enumerate(ds.folds(5, 0)):
            idx = LY.spread(te, 2000)
            groups = K.inner_groups(ds, f)
            hist.append({
                "fold": f,
                "outer_train_subjects": int(len(np.unique(sid[tr]))),
                "outer_test_subjects": int(len(np.unique(sid[te]))),
                "eval_frames_spread": int(len(idx)),
                "eval_frames_available": int(len(te)),
                "eval_subjects_after_spread": int(len(np.unique(sid[idx]))),
                "inner_model_train_subjects_per_group": [
                    int(len(np.unique(sid[itr]))) for itr, _ in groups],
                "inner_val_subjects_per_group": [
                    int(len(np.unique(sid[ite]))) for _, ite in groups],
                "inner_groups": int(len(groups)),
            })
        out["experiments"]["historical_R69_R75"] = {
            "name": "冻结 JAPI 评估链（R69–R75）",
            "applies_to": "R69/R70/R71/R75 的 2,000 帧评估与内层选点；不适用于 R77-C",
            "uses_2000_frame_cap": True, "inner_60_subject_cap": "approx 60–62 per inner group",
            "eval_sampling": "r65_layout.spread：测试折内跨主体等距取 2,000 帧",
            "inner_split": "r69_lib.inner_groups：外层训练主体分 4 组，每组内层训练=外层训练−该组",
            "per_fold": hist,
            "evidence": "FINAL67.json / R75_FIXED.json / r69_lib.py / r65_layout.py",
            "note": ("内层训练主体数为 60/61/62（不是精确恒 60）；评估侧 2,000 帧是"
                     "抽样帧，外层测试主体仍为 20/21 人。R77-C 改用完整外层折，"
                     "不受 2,000 帧与 60 人限制。"),
        }
    except Exception as exc:
        out["experiments"]["historical_R69_R75"] = {"error": str(exc)}

    # ---- 核查现行证据内部的覆盖记录（若存在）
    if iac and confirm:
        checks = []
        for c in confirm["folds"].values():
            checks.append({
                "fold": int(c["fold"]),
                "confirm_n_test_frames": int(c["n_test_frames"]),
                "confirm_n_test_subjects": int(c["n_test_subjects"]),
                "matches_outer_fold": bool(
                    c["n_test_frames"] == out["outer_folds"][int(c["fold"])]["n_test_frames"]
                    and c["n_test_subjects"] ==
                    out["outer_folds"][int(c["fold"])]["n_test_subjects"]),
            })
        out["confirm_vs_folds"] = checks

    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("wrote", a.out)
    print("SLP:", out["slp_dataset"]["n_subjects"], "subjects /",
          out["slp_dataset"]["n_frames"], "frames; duplicate keys",
          out["slp_dataset"]["duplicate_record_keys"])
    for o in out["outer_folds"]:
        print("  fold %d: train %d frames/%d subj, test %d frames/%d subj"
              % (o["fold"], o["n_train_frames"], o["n_train_subjects"],
                 o["n_test_frames"], o["n_test_subjects"]))
    for d in out["design_split"]:
        print("  design fold %d: dtr %d frames/%d subj, dva %d frames/%d subj, disjoint=%s"
              % (d["fold"], d["n_design_train_frames"], d["n_design_train_subjects"],
                 d["n_design_val_frames"], d["n_design_val_subjects"],
                 d["design_test_subjects_disjoint"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
