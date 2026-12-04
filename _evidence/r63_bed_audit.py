# -*- coding: utf-8 -*-
"""R63-C | BedPress 13k 资产核验（只读）：标签语义 + 独立统计单位 + 有效样本量

要回答三个问题（用户要求"核实 13k 资产的标签语义和独立统计单位，再决定是否充分训练"）：

1) 标签是什么？13k 的 J 是由 SMPL 参数经 FK 导出（`r62_bed3d.py --stage fk`），
   并与 311 参考帧逐关节一致（误差 1e-7 量级）。因此**标签是 SMPL 拟合结果，不是直接测量**，
   存在"拟合误差地板"，不能把 JAPI 的低误差全部归因于泛化。
2) 独立统计单位是什么？压力帧按 (受试者, 床垫) 分组，同一格内的连续帧高度自相关；
   若按帧做配对统计会夸大显著性。需要报告 frames/subject、frames/cell 与近重复帧比例。
3) 311 与 13k 是什么关系？311 是否为 13k 的子集？受试者是否重叠？
   若 311 ⊆ 13k，则"用 311 做基准、用 13k 训练"会构成训练—测试泄漏，必须显式排除。

产物 r62_out/BED_AUDIT.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEST = os.path.join(HERE, "r62_out")
STG = os.path.join(ROOT, "_DATA_STAGING")


def main():
    out = {}
    z13 = np.load(os.path.join(DEST, "BED3D_cache.npz"), allow_pickle=True)
    P, J, sid = z13["P"], z13["J"], z13["sid"].astype(np.int32)
    keys = list(z13.files)
    out["files_13k"] = keys
    m = np.isfinite(J).all(axis=(1, 2))
    P, J, sid = P[m], J[m], sid[m]
    matt = z13["matt"].astype(np.int32) if "matt" in z13.files else None
    frm = z13["frm"].astype(np.int32) if "frm" in z13.files else None
    out["n_frames"] = int(len(J))
    out["n_subject"] = int(len(np.unique(sid)))
    out["n_mattress"] = int(len(np.unique(matt))) if matt is not None else None

    per_sub = np.array([(sid == s).sum() for s in np.unique(sid)])
    out["frames_per_subject"] = {"min": int(per_sub.min()), "median": float(np.median(per_sub)),
                                 "max": int(per_sub.max()), "mean": float(per_sub.mean())}
    if matt is not None:
        cells = {}
        for s, mm in zip(sid, matt):
            cells[(int(s), int(mm))] = cells.get((int(s), int(mm)), 0) + 1
        cnt = np.array(list(cells.values()))
        out["n_cells_subject_x_mattress"] = int(len(cells))
        out["frames_per_cell"] = {"min": int(cnt.min()), "median": float(np.median(cnt)),
                                  "max": int(cnt.max())}

    # ---- 时间自相关：同受试者连续帧的姿态变化 vs 随机帧对 ----
    rr = []
    for s in np.unique(sid)[:60]:
        idx = np.where(sid == s)[0]
        if len(idx) < 5:
            continue
        d = np.linalg.norm(np.diff(J[idx], axis=0), axis=-1).mean()
        perm = np.random.RandomState(0).permutation(len(idx))
        d2 = np.linalg.norm(J[idx] - J[idx][perm], axis=-1).mean()
        rr.append((d, d2))
    rr = np.array(rr)
    out["temporal_autocorr"] = {
        "consecutive_frame_joint_shift_m": float(rr[:, 0].mean()),
        "random_pair_joint_shift_m": float(rr[:, 1].mean()),
        "ratio": float(rr[:, 0].mean() / max(rr[:, 1].mean(), 1e-9)),
        "note": "比例远小于 1 表示连续帧高度相关；按帧统计会高估有效样本量"}

    # ---- 近重复帧比例（同一受试者内，姿态差 < 5 mm）----
    nd, tot = 0, 0
    for s in np.unique(sid)[:60]:
        idx = np.where(sid == s)[0]
        if len(idx) < 3:
            continue
        A = J[idx]
        for i in range(0, min(len(A) - 1, 40)):
            d = np.linalg.norm(A[i + 1:] - A[i], axis=-1).mean(1)
            nd += int((d < 0.005).sum())
            tot += int(len(d))
    out["near_duplicate_rate_lt5mm"] = float(nd / max(tot, 1))

    # ---- 311 与 13k 的关系 ----
    z311 = np.load(os.path.join(STG, "R58", "bedpress_j3d.npz"), allow_pickle=True)
    sid311 = z311["sid"].astype(np.int32)
    J311 = z311["J"].astype(np.float32)
    mm311 = np.isfinite(J311).all(axis=(1, 2))
    sid311, J311 = sid311[mm311], J311[mm311]
    S311, S13 = set(np.unique(sid311).tolist()), set(np.unique(sid).tolist())
    out["overlap_311_13k"] = {
        "n_frames_311": int(len(J311)), "n_subject_311": len(S311),
        "subject_overlap": len(S311 & S13),
        "subject_311_only": len(S311 - S13),
        "subject_13k_only": len(S13 - S311)}

    # 帧级匹配：按 (sid, J 的哈希) 找 311 帧是否出现在 13k 中
    def key(Jarr):
        return [hash((int(s), tuple(np.round(j.reshape(-1), 6)))) for s, j in zip(sid311, J311)]
    k311 = set(key(J311))
    k13 = set(hash((int(s), tuple(np.round(j.reshape(-1), 6)))) for s, j in zip(sid, J))
    out["frame_level_containment_311_in_13k"] = {
        "matched": int(len(k311 & k13)), "of": int(len(k311)),
        "frac": float(len(k311 & k13) / max(len(k311), 1))}

    # ---- 标签来源证据 ----
    out["label_provenance"] = {
        "generator": "r62_bed3d.py --stage fk：SMPL 男性模型，24 关节，aa/tr/betas -> J",
        "validation": "与 R58/bedpress_j3d.npz 的 311 参考帧逐关节一致，最大绝对误差 2.98e-07 m（R62 记录）",
        "implication": "标签是 SMPL 拟合结果；误差包含拟合误差地板，不能全部归因于跨受试者泛化"}

    with open(os.path.join(DEST, "BED_AUDIT.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
