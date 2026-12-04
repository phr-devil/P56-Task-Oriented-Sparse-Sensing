# -*- coding: utf-8 -*-
r"""R66-A · OOF 价值估计的训练来源溯源审计（纯索引分析，不训练）。

问题（R66 明确要求）：R65 的 OOF 价值估计"复用其它折模型 × 其未见受试者"，
宣称"模型没见过被估的受试者"。这一层是真的吗？有没有第二条通路？

两条通路必须分开看：

  P1（帧/受试者级）  估计用的**帧**是否属于被估模型见过的受试者？
                      R65 构造：keep = te_f ∩ tr_F，且 M_f 训练于 tr_f，te_f ∩ tr_f = ∅
                      ⇒ P1 干净。本脚本用集合运算逐折验证，不靠文字。

  P2（参数级）        估计用的**模型参数**是否见过外层测试受试者 te_F？
                      M_f (f≠F) 训练于 tr_f = 全集 \ te_f。而 te_F ⊆ tr_f（F≠f）
                      ⇒ **M_f 见过 te_F 的全部 81 人，占其训练受试者的 25%**。
                      P2 有泄漏：价值是在"已被 te_F 塑造过的函数"上测的。

P2 是否**实质**影响结论，不能用论证代替测量 ⇒ 由 r66_oof2.py + r66_cmp.py
用严格嵌套模型（训练时 te_F 完全不在场）在同一批帧上重测，配对比较。

本脚本输出：r62_out/AUDIT_R66.json（可引用的溯源表）
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r56_lib as L                # noqa: E402

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out")
FOLDS = 5


def main():
    ds = L.Data()
    folds = ds.folds(FOLDS, 0)
    subs_all = np.unique(ds.sid)
    sid = ds.sid
    out = {"protocol": {"folds": FOLDS, "fold_seed": 0, "n_frames": int(len(sid)),
                        "n_subjects": int(len(subs_all))}, "per_fold": {}}

    for F in range(FOLDS):
        tr_F, te_F = folds[F]
        s_tr = set(sid[tr_F].tolist())
        s_te = set(sid[te_F].tolist())
        row = {"n_tr_frames": int(len(tr_F)), "n_te_frames": int(len(te_F)),
               "n_tr_subj": len(s_tr), "n_te_subj": len(s_te),
               "te_subj_ids": sorted(int(x) for x in s_te), "probe": {}}
        used_subj = set()
        for f in range(FOLDS):
            if f == F:
                continue
            tr_f, te_f = folds[f]
            keep_mask = np.array([sid[i] in s_tr for i in te_f])
            keep = te_f[keep_mask]
            s_keep = set(sid[keep].tolist())
            # ---- P1 检查：被估帧是否被 M_f 见过 ----
            p1_overlap = s_keep & set(sid[tr_f].tolist())
            # ---- P2 检查：M_f 的训练集是否含 te_F ----
            p2_overlap = set(sid[tr_f].tolist()) & s_te
            row["probe"]["f%d" % f] = {
                "n_frames": int(len(keep)), "n_subj": len(s_keep),
                "frames_in_Mf_train": int(np.isin(keep, tr_f).sum()),
                "subj_overlap_with_Mf_train": len(p1_overlap),
                "Mf_train_subj": int(len(np.unique(sid[tr_f]))),
                "teF_subj_inside_Mf_train": len(p2_overlap),
                "teF_frac_of_Mf_train": len(p2_overlap) / float(len(np.unique(sid[tr_f]))),
                "keep_subj_also_in_teF": len(s_keep & s_te)}
            used_subj |= s_keep
        used_frames = np.concatenate([np.array([], int)] + [
            folds[f][1][np.array([sid[i] in s_tr for i in folds[f][1]])]
            for f in range(FOLDS) if f != F])
        row["estimate_frames"] = int(len(used_frames))
        row["estimate_frames_inside_teF"] = int(np.isin(used_frames, te_F).sum())
        row["estimate_subj"] = len(used_subj)
        row["estimate_subj_inside_teF"] = len(used_subj & s_te)
        row["estimate_subj_frac_of_trF"] = len(used_subj) / float(len(s_tr))
        row["P1_frame_level_clean"] = bool(np.isin(used_frames, te_F).sum() == 0)
        row["P2_param_level_exposed"] = all(
            row["probe"]["f%d" % f]["teF_subj_inside_Mf_train"] == len(s_te)
            for f in range(FOLDS) if f != F)
        row["P2_exposure_frac"] = float(np.mean([
            row["probe"]["f%d" % f]["teF_frac_of_Mf_train"]
            for f in range(FOLDS) if f != F]))
        out["per_fold"]["f%d" % F] = row

    out["verdict"] = {
        "P1": "clean — 被估帧全部属于 M_f 未见的受试者（逐折集合运算验证）",
        "P2": "LEAK — 每个被调用的 M_f 都在训练中见过 te_F 的全部受试者",
        "P2_note": "泄漏是参数级的间接泄漏：te_F 占 M_f 训练受试者的比例见 P2_exposure_frac",
        "action": "R66 用严格嵌套模型（--inner）在同一批帧上重测，配对比较后才决定是否撤回 R65 结论"}
    with open(os.path.join(DEST, "AUDIT_R66.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)

    print("%-4s %8s %8s %8s %8s %8s" % ("fold", "est_fr", "in_teF", "subj", "in_teF", "P2frac"))
    for F in range(FOLDS):
        r = out["per_fold"]["f%d" % F]
        print("f%-3d %8d %8d %8d %8d %7.3f  P1=%s P2=%s"
              % (F, r["estimate_subjects"] if "estimate_subjects" in r else r["estimate_subj"],
                 r["estimate_frames_inside_teF"], r["estimate_subj"],
                 r["estimate_subj_inside_teF"], r["P2_exposure_frac"],
                 r["P1_frame_level_clean"], r["P2_param_level_exposed"]))
    print("saved AUDIT_R66.json")


if __name__ == "__main__":
    main()
