# -*- coding: utf-8 -*-
"""R60-T3 | SLP 上的线性参照：给定读出预算，线性模型能到多少（纯 CPU）

为什么需要它：R55C/R56 的所有数字都来自卷积网络，缺一个**方法族之外的参照**。
若线性模型在 5% 读出也已接近 0.096，则"深度模型 + 后验采样"的净贡献就被高估；
若线性明显更差，则深度模型的贡献有独立价值。

严格口径：
  * 只用**被读区域**的压力（其余置 0），预算与 center 策略与主实验一致；
  * leave-subjects-out（与 r55_data.folds 相同）；
  * 输入在训练折内 PCA 到 300 维后用 primal 岭回归（d=300 可直接求逆，快）；
  * alpha 在训练折内 3 折选。
输出 _evidence/r60_out/SLP_RIDGE.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
import r60_core as K  # noqa: E402
from r55_data import NJ, joint_err  # noqa: E402

OUTD = os.path.join(HERE, "r60_out")
os.makedirs(OUTD, exist_ok=True)
ALPHAS = [1e-2, 1e-1, 1, 10, 100]
PCAD = 300


def ridge_primal(Xtr, Ytr, al):
    Xm, Ym = Xtr.mean(0), Ytr.mean(0)
    Xc = Xtr - Xm
    A = np.linalg.solve(Xc.T @ Xc + al * np.eye(Xc.shape[1]), Xc.T @ (Ytr - Ym))
    return Xm, Ym, A


def ridge_pr(m, X):
    Xm, Ym, A = m
    return (X - Xm) @ A + Ym


def main():
    ds = L.Data()
    tr, te = ds.folds(5, 0)[0]
    # 训练集按 (sid,frm) 去重，避免近似重复帧把样本量虚增
    seen, tru = set(), []
    for i in tr:
        k = (int(ds.sid[i]), int(ds.frm[i]))
        if k in seen:
            continue
        seen.add(k)
        tru.append(i)
    tru = np.array(tru)
    print("[slp-ridge] train %d -> unique %d, test %d" % (len(tr), len(tru), len(te)),
          flush=True)
    meanE = SP.region_energy(ds.P[tr]).mean(0)

    res = {"protocol": {"split": "leave-subjects-out fold0", "dedup": "(sid,frm)",
                        "pca": PCAD, "alphas": ALPHAS},
           "mean_pose": {}, "budget": {}}
    # 平均姿态基线
    mj = np.zeros((NJ, 2), np.float32)
    for j in range(NJ):
        ok = ds.V[tru, j] > 0
        mj[j] = ds.J[tru][ok, j].mean(0) if ok.any() else ds.J[tru][:, j].mean(0)
    e = joint_err(np.broadcast_to(mj, (len(te), NJ, 2)).copy(), ds.J[te], ds.V[te])
    res["mean_pose"]["norm"] = round(float(np.nanmean(e)), 5)
    print("  mean pose %.5f" % np.nanmean(e), flush=True)

    for b in L.BUDGETS:
        k = L.kof(b)
        keep = None if b >= 1.0 else SP.mask_from_regions(
            np.tile(SP.sel_center(k, meanE), (len(tru), 1)))
        def prep(idx):
            x = ds.P[idx].astype(np.float32).reshape(len(idx), -1)
            if keep is not None:
                m = SP.mask_from_regions(np.tile(SP.sel_center(k, meanE), (len(idx), 1)))
                x = x * m.reshape(len(idx), -1)
            x = np.log1p(x)
            return x / (np.percentile(x, 99.5) + 1e-9)
        Xtr, Xte = prep(tru), prep(te)
        mu = Xtr.mean(0)
        U, S, Vt = np.linalg.svd(Xtr - mu, full_matrices=False)
        V = Vt[:PCAD].T
        A, Bq = (Xtr - mu) @ V, (Xte - mu) @ V
        Ytr = ds.J[tru].reshape(len(tru), -1)
        # 内层选 alpha
        idx = np.arange(len(A))
        best = (1e18, ALPHAS[0])
        for al in ALPHAS:
            ee = []
            for f in range(3):
                ho = idx % 3 == f
                mm = ridge_primal(A[~ho], Ytr[~ho], al)
                ee.append(joint_err(ridge_pr(mm, A[ho]).reshape(-1, NJ, 2),
                                    Ytr[ho].reshape(-1, NJ, 2),
                                    ds.V[tru][ho]).mean())
            if np.mean(ee) < best[0]:
                best = (float(np.mean(ee)), al)
        m = ridge_primal(A, Ytr, best[1])
        pr = ridge_pr(m, Bq).reshape(-1, NJ, 2)
        err = joint_err(pr, ds.J[te], ds.V[te])
        res["budget"]["%.2f" % b] = {"normerr": round(float(np.nanmean(err)), 5),
                                     "alpha": best[1], "k_regions": int(k)}
        print("  b=%.2f  k=%2d  linear %.5f  (alpha %g)"
              % (b, k, np.nanmean(err), best[1]), flush=True)
    K.atomic_json(res, os.path.join(OUTD, "SLP_RIDGE.json"))
    print("saved SLP_RIDGE.json")


if __name__ == "__main__":
    main()
