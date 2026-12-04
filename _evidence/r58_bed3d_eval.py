# -*- coding: utf-8 -*-
"""R58 | BedPress 三维姿态基准（SMPL 关节，毫米级）

任务: 压力场 (26x64) → 24 关节三维位置（根相对，去除全局平移这一 nuisance）
划分: LOSO（留一受试者）、LOMO（留一床垫）、JOINT（留一(受试者,床垫)对）
指标: MPJPE (mm)、PA-MPJPE（Procrustes 对齐后）、逐关节误差；基线=训练集平均姿态
模型: 岭回归（压力 log1p + 标准化），嵌套选 alpha，无深度学习（311 样本不足以训练 CNN）

输出 r56_out/BED3D.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r58_smpl as S  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "_DATA_STAGING", "R58", "bedpress_j3d.npz")
OUTR = os.path.join(ROOT, "_evidence", "r56_out")
ALPHAS = [0.1, 1, 10, 100, 1000, 1e4]


def ridge_fit(X, Y, alpha):
    """线性核等价形式（n << d）：解 n×n 而非 d×d。"""
    Xm, Ym = X.mean(0), Y.mean(0)
    Xc = X - Xm
    K = Xc @ Xc.T
    A = np.linalg.solve(K + alpha * np.eye(len(X)), Y - Ym)
    return Xm, Ym, Xc, A


def ridge_pred(m, X):
    Xm, Ym, Xc, A = m
    return (X - Xm) @ Xc.T @ A + Ym


def pmpjpe(P, G):
    """逐样本 Procrustes（尺度不变）对齐后的 MPJPE"""
    out = []
    for p, g in zip(P, G):
        pc, gc = p - p.mean(0), g - g.mean(0)
        # 最优旋转（含缩放）
        U, s, Vt = np.linalg.svd(pc.T @ gc)
        Rm = U @ Vt
        sc = s.sum() / max((pc ** 2).sum(), 1e-9)
        pa = sc * (pc @ Rm)
        out.append(np.linalg.norm(pa - gc, axis=-1).mean())
    return np.array(out)


def main():
    z = np.load(SRC)
    J = z["J"].astype(np.float64)          # (n,24,3)
    P = z["P"].astype(np.float64)
    sid, matt = z["sid"], z["matt"]
    n = len(J)
    # 根相对
    Y = (J - J[:, :1]).reshape(n, -1)[:, 3:]        # 排除 pelvis 自身 -> 69 维
    X = P.reshape(n, -1)
    X = np.log1p(np.maximum(X, 0))
    X = X / (np.percentile(X, 99.5) + 1e-9)
    X = np.concatenate([X, np.ones((n, 1))], 1)

    groups = {"loso": sid, "lomo": matt,
              "joint": sid.astype(np.int64) * 100 + matt.astype(np.int64)}
    res = {}
    for name, g in groups.items():
        errs, perr, cst, per_fold = [], [], [], []
        for h in np.unique(g):
            te = np.where(g == h)[0]
            tr = np.where(g != h)[0]
            if len(te) < 2 or len(tr) < 20:
                continue
            # 嵌套选 alpha（在 tr 内部按序号 3 折）
            best = None
            idx = np.arange(len(tr))
            for al in ALPHAS:
                e = []
                for f in range(3):
                    ho = idx % 3 == f
                    m = ridge_fit(X[tr][~ho], Y[tr][~ho], al)
                    pr = ridge_pred(m, X[tr][ho]).reshape(-1, 23, 3)
                    gt = Y[tr][ho].reshape(-1, 23, 3)
                    e.append(np.linalg.norm(pr - gt, axis=-1).mean())
                s = float(np.mean(e))
                if best is None or s < best[0]:
                    best = (s, al)
            m = ridge_fit(X[tr], Y[tr], best[1])
            pr = ridge_pred(m, X[te]).reshape(-1, 23, 3)
            gt = Y[te].reshape(-1, 23, 3)
            perr.append(np.linalg.norm(pr - gt, axis=-1).mean(-1) * 1000)
            errs.append(np.linalg.norm(pr - gt, axis=-1).mean() * 1000)
            cm = np.repeat(Y[tr].mean(0, keepdims=True), len(te), 0).reshape(-1, 23, 3)
            cst.append(np.linalg.norm(cm - gt, axis=-1).mean() * 1000)
            per_fold.append({"hold": int(h), "mpjpe_mm": round(float(errs[-1]), 2),
                             "alpha": best[1], "n_te": int(len(te))})
        # PA-MPJPE（整体）
        te_all = np.arange(n)
        m = ridge_fit(X, Y, 100.0)
        pr = ridge_pred(m, X).reshape(-1, 23, 3)
        pa = pmpjpe(pr, Y.reshape(-1, 23, 3)) * 1000
        res[name] = {"mpjpe_mm": round(float(np.mean(errs)), 2),
                     "mpjpe_sd": round(float(np.std(errs)), 2),
                     "const_mm": round(float(np.mean(cst)), 2),
                     "rel_vs_const": round(float(np.mean(errs) / np.mean(cst) - 1) * 100, 1),
                     "pa_mpjpe_mm_in_sample": round(float(pa.mean()), 2),
                     "n_folds": len(errs), "per_fold": per_fold}
        print("%-6s MPJPE %.2f +- %.2f mm   const %.2f  rel %+.1f%%  folds %d" % (
            name, res[name]["mpjpe_mm"], res[name]["mpjpe_sd"], res[name]["const_mm"],
            res[name]["rel_vs_const"], len(errs)), flush=True)
    res["meta"] = {"n": int(n), "n_subjects": int(len(np.unique(sid))),
                   "n_mattress": int(len(np.unique(matt))),
                   "target": "24 SMPL joints, root-relative (69 dims), mm",
                   "model": "ridge on log1p pressure (1665 dims), nested alpha"}
    with open(os.path.join(OUTR, "BED3D.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res["meta"], ensure_ascii=False))


if __name__ == "__main__":
    main()
