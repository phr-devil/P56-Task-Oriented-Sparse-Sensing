# -*- coding: utf-8 -*-
"""R60-T4 | SLP 上的核回归：非深度非线性能到多少（纯 CPU）

A 节要求"完整比较直接预测 / 普通潜空间生成 / 压力场生成 / 新机制"的独立贡献。
但此前缺一个**非深度非线性**参照：线性模型（0.0994~0.1296）比零信息基线还差，
无法说明深度的贡献是不是"只要非线性就够了"。

协议与主实验一致：leave-subjects-out、只用被读区域（其余置 0）、
训练集去重到唯一帧、gamma/alpha 在训练折内 3 折选。
核矩阵一次特征分解复用所有 alpha。
输出 _evidence/r60_out/SLP_KR.json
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
PCAD = 200
GAMMAS = [0.5, 1.0, 2.0]
ALPHAS = [0.03, 0.3, 3.0]


def rbf(A, B, g, sc):
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-g * np.maximum(d, 0) / sc)


def fit(Km, Y, al):
    Ym = Y.mean(0)
    s, U = np.linalg.eigh(Km)
    co = U @ ((U.T @ (Y - Ym)) / (s + al)[:, None])
    return Ym, co


def main():
    ds = L.Data()
    tr, te = ds.folds(5, 0)[0]
    seen, tru = set(), []
    for i in tr:
        key = (int(ds.sid[i]), int(ds.frm[i]))
        if key in seen:
            continue
        seen.add(key)
        tru.append(i)
    tru = np.array(tru)
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    print("[slp-kr] train %d -> unique %d, test %d" % (len(tr), len(tru), len(te)),
          flush=True)
    res = {"protocol": {"split": "leave-subjects-out fold0", "dedup": "(sid,frm)",
                        "pca": PCAD, "gammas": GAMMAS, "alphas": ALPHAS}, "budget": {}}
    Ytr = ds.J[tru].reshape(len(tru), -1)
    idx = np.arange(len(tru))
    inner = [(idx % 3 == f) for f in range(3)]

    for b in L.BUDGETS:
        sel = np.arange(SP.NRG) if b >= 1.0 else SP.sel_center(L.kof(b), meanE)
        m = np.zeros((SP.R, SP.C), bool)
        for s0 in sel:
            m |= SP.RMASK[s0]
        flat = m.reshape(-1)

        def prep(ix):
            x = ds.P[ix].astype(np.float32).reshape(len(ix), -1) * flat
            x = np.log1p(x)
            return x / (np.percentile(x, 99.5) + 1e-9)

        Xtr, Xte = prep(tru), prep(te)
        mu = Xtr.mean(0)
        _, _, Vt_ = np.linalg.svd(Xtr - mu, full_matrices=False)
        V = Vt_[:PCAD].T
        A, Bq = (Xtr - mu) @ V, (Xte - mu) @ V
        sc = float((A ** 2).sum(1).mean()) + 1e-9

        best = (1e18, None)
        for g in GAMMAS:
            # 内层：每个 ho 折都要重构核，gamma 变则核变
            pre = []
            for ho in inner:
                Ai, Ah = A[~ho], A[ho]
                Ki = rbf(Ai, Ai, g, sc)
                pre.append((Ki, Ai, Ah, Ytr[~ho], Ytr[ho]))
            for al in ALPHAS:
                e = []
                for Ki, Ai, Ah, Yi, Yh in pre:
                    Ym, co = fit(Ki, Yi, al)
                    pr = rbf(Ah, Ai, g, sc) @ co + Ym
                    e.append(np.linalg.norm(pr - Yh, axis=-1).mean())
                if np.mean(e) < best[0]:
                    best = (float(np.mean(e)), (g, al))
        g, al = best[1]
        Ym, co = fit(rbf(A, A, g, sc), Ytr, al)
        pr = rbf(Bq, A, g, sc) @ co + Ym
        err = joint_err(pr.reshape(-1, NJ, 2), ds.J[te], ds.V[te])
        res["budget"]["%.2f" % b] = {"normerr": round(float(np.nanmean(err)), 5),
                                     "gamma": g, "alpha": al,
                                     "k_regions": int(len(sel)), "n_train": int(len(tru))}
        print("  b=%.2f  k=%2d  krr %.5f  (g=%.1f a=%g)"
              % (b, len(sel), np.nanmean(err), g, al), flush=True)
    K.atomic_json(res, os.path.join(OUTD, "SLP_KR.json"))
    print("saved SLP_KR.json")


if __name__ == "__main__":
    main()
