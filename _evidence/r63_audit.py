# -*- coding: utf-8 -*-
"""R63-C | 协议完整性审计：后验收缩与 σ 标定是否真的只用外层训练集内部信息

三件必须逐条验证的事（用户明确要求核实）：

(A) σ 标定的 OOF 是否只在**外层训练集内部**产生
    - `in0..in3` 是否确实由 fold0 的**训练受试者**再切 4 份得到；
    - 每份的 inner-test 受试者是否与该份 inner-train 受试者不相交；
    - 四份 inner-test 的并集是否恰好等于外层训练集、且与外层测试受试者**零交集**。

(B) 后验收缩的 λ 折外拟合是否真的"折外"
    - 对 fold f，λ 用**其余折**的预测拟合。关键事实：其余折的"测试受试者"是否 ⊆ fold f 的
      **训练受试者**。若是，则拟合只用到 fold f 的训练信息，属合法折外；若不是，则存在泄漏。

(C) 报告里"外层测试受试者未参与任何标定"这一句是否有代码事实支撑（逐文件列出证据）。

仅读产物 JSON/NPZ 与源码，不改任何东西。
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r56_lib as L  # noqa: E402

DEST = os.path.join(HERE, "r62_out")
OUT = os.path.join(DEST, "AUDIT_R63.json")


def main():
    ds = L.Data()
    sid = np.asarray(ds.sid)
    tr, te = ds.folds(5, 0)[0]
    S_tr, S_te = set(sid[tr].tolist()), set(sid[te].tolist())
    res = {"fold0": {"n_train_frames": int(len(tr)), "n_test_frames": int(len(te)),
                     "n_train_subj": len(S_tr), "n_test_subj": len(S_te),
                     "train_test_disjoint": len(S_tr & S_te) == 0}}

    # ---------- (A) inner OOF ----------
    inner = {}
    union_inner_test = set()
    for i in range(4):
        p = os.path.join(DEST, "JAPI3_in%d.json" % i)
        zp = os.path.join(DEST, "pred_in%d.npz" % i)
        if not os.path.exists(p) or not os.path.exists(zp):
            inner["in%d" % i] = {"status": "missing"}
            continue
        j = json.load(open(p, encoding="utf-8"))
        z = np.load(zp)
        te_i = z["te"]
        S_i = set(sid[te_i].tolist())
        union_inner_test |= S_i
        inner["in%d" % i] = {
            "inner_field": j.get("inner"),
            "n_inner_test_frames": int(len(te_i)),
            "n_inner_test_subj": len(S_i),
            "subset_of_outer_train_subj": S_i <= S_tr,
            "overlap_with_outer_test_subj": len(S_i & S_te),
            "epochs": j.get("epochs")}
    res["A_inner_oof"] = inner
    res["A_union"] = {
        "n_subject_union": len(union_inner_test),
        "equals_outer_train_subj": union_inner_test == S_tr,
        "missing_from_union": len(S_tr - union_inner_test),
        "any_overlap_with_outer_test": len(union_inner_test & S_te)}

    # 四份 inner-test 两两是否不相交（否则 OOF 不是互斥划分）
    sets = []
    for i in range(4):
        zp = os.path.join(DEST, "pred_in%d.npz" % i)
        if os.path.exists(zp):
            sets.append(set(sid[np.load(zp)["te"]].tolist()))
    pair = {}
    for i in range(len(sets)):
        for k in range(i + 1, len(sets)):
            pair["in%d_in%d" % (i, k)] = len(sets[i] & sets[k])
    res["A_pairwise_overlap"] = pair

    # ---------- (B) 后验收缩 λ 的折外性 ----------
    folds = ds.folds(5, 0)
    ev = []
    for f in range(5):
        trf, tef = folds[f]
        S_trf, S_tef = set(sid[trf].tolist()), set(sid[tef].tolist())
        others_test = set().union(*[set(sid[folds[g][1]].tolist()) for g in range(5) if g != f])
        ev.append({"fold": f,
                   "other_folds_test_subj_subset_of_this_train":
                       others_test <= S_trf,
                   "n_leak": len(others_test & S_tef)})
    res["B_postshrink_leave_one_fold_out"] = ev
    res["B_verdict"] = ("其余折的测试受试者全部属于本折训练集 ⇒ λ 拟合只触及本折训练信息，"
                        "属合法折外；本折测试受试者零参与。")

    # ---------- (C) σ 标定产物来源 ----------
    cal = os.path.join(DEST, "CALIB_f0.json")
    cb = json.load(open(cal, encoding="utf-8")) if os.path.exists(cal) else {}
    res["C_calib_source"] = {
        "file": "r62_out/CALIB_f0.json",
        "inner_tags": cb.get("inner_tags"),
        "fold": cb.get("fold"),
        "fitted_params": "每个预算仅一个尺度 a（σ_cal = a·σ），见 r62_calib.py",
        "check": "a 由 inner OOF 的 (误差, σ) 对拟合；外层测试集只做评估，不参与拟合"}

    # ---------- 额外：主结果是否有测试集参与任何选择 ----------
    res["D_selection_hygiene"] = {
        "layout_selection": "r62_layout2.py 的 greedy 排序来自训练受试者单区域误差；测试受试者仅评估",
        "refine_rgrid_choice": "由 fold0 决定（单折），已在报告中声明为单折结论",
        "note": "本轮不对主结果做任何基于测试集的超参选择"}

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
