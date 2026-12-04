# -*- coding: utf-8 -*-
"""R60 · 任务相关子空间：误差中有多少落在「压力可预测方向」之外

问题：即便换更强的生成模型，最多还能降多少？
做法（不依赖任何生成模型，只用数据）：
  1. 把姿态差（相对先验）做 PCA，得到 28 个正交方向 v_i；
  2. 对每个方向，用**该预算下可读区域的压力特征**做岭回归，交叉验证得 R²_i；
     R²_i 衡量「这个方向上的姿态变化能否由压力解释」；
  3. 把生成模型的实际误差按方向分解：e_i² = E[(⟨m - y, v_i⟩)²]；
  4. 可优化误差 = Σ_{R²_i 高} e_i²；不可优化 = Σ_{R²_i ≈ 0} e_i²。

口径声明（必须保留）：R²_i 是**线性可及**的可预测性；非线性方法可能超出。
因此「不可优化」应读作「在给定特征与线性读出下不可及」，不是绝对下界。

产物：r60_out/SUBSPACE.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
from r55_data import R, C, NJ, joint_err  # noqa: E402

DIAG = float(np.hypot(R, C))
HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r60_out")
BUDGETS = [0.05, 0.14, 0.28, 0.50]
NTR, NTC = 12, 6


def region_feats(P, keep):
    """(n,192,84) 压力 + 可读掩码 -> (n,72) 区域均值。"""
    mk = keep.reshape(R, C).astype(np.float32)
    Pf = (P * mk[None]).reshape(len(P), NTR, R // NTR, NTC, C // NTC)
    return Pf.mean((2, 4)).reshape(len(P), NTR * NTC)


def ridge_cv(Xtr, ytr, Xte, yte, alphas):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    Aa = np.concatenate([A, np.ones((len(A), 1))], 1)
    Bb = np.concatenate([B, np.ones((len(B), 1))], 1)
    best = (1e18, None)
    for al in alphas:
        w = np.linalg.solve(Aa.T @ Aa + al * np.eye(Aa.shape[1]), Aa.T @ ytr)
        e = float(np.mean((Bb @ w - yte) ** 2))
        if e < best[0]:
            best = (e, w)
    return best[1], Bb


def main():
    ds = L.Data()
    J, V, P = ds.J, ds.V, ds.P
    tr_idx, te_idx = ds.folds(5, 0)[0]
    # 先验
    seen, uniq = set(), []
    for i in tr_idx:
        k = (int(ds.sid[i]), int(ds.frm[i]))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(i)
    uniq = np.array(uniq)
    prior = np.zeros((NJ, 2), np.float32)
    for j in range(NJ):
        ok = V[uniq, j] > 0
        prior[j] = J[uniq][ok, j].mean(0) if ok.any() else J[uniq][:, j].mean(0)

    out = {"budget": {}, "alphas": [0.01, 0.1, 1.0, 10.0, 100.0]}
    for b in BUDGETS:
        k = L.kof(b)
        E = SP.region_energy(P[tr_idx]).mean(0)
        sel = SP.sel_center(k, E)
        keep = np.zeros(R * C, np.float32)
        for s in sel:
            r0, c0 = (s // NTC) * (R // NTR), (s % NTC) * (C // NTC)
            keep.reshape(R, C)[r0:r0 + R // NTR, c0:c0 + C // NTC] = 1.0
        Xtr = region_feats(P[tr_idx], keep)
        Xte = region_feats(P[te_idx], keep)

        # 姿态方向：在训练折上做 PCA（相对先验）
        Ytr = (J[tr_idx] - prior[None]).reshape(len(tr_idx), 2 * NJ) / DIAG
        muY = Ytr.mean(0)
        U, S, Vt = np.linalg.svd(Ytr - muY, full_matrices=False)
        Vd = Vt.T                                              # (28,28)
        lam = (S ** 2) / max(len(Ytr) - 1, 1)

        # 逐方向 R²（训练/测试都在同一方向系数上）
        Ctr = (Ytr - muY) @ Vd
        Yte = (J[te_idx] - prior[None]).reshape(len(te_idx), 2 * NJ) / DIAG
        Cte = (Yte - muY) @ Vd
        r2 = np.zeros(Vd.shape[1])
        for i in range(Vd.shape[1]):
            w, Bb = ridge_cv(Xtr, Ctr[:, i], Xte, Cte[:, i], out["alphas"])
            pred = Bb @ w
            v = float(np.var(Cte[:, i]))
            r2[i] = 1.0 - float(np.mean((pred - Cte[:, i]) ** 2)) / max(v, 1e-12)

        # 生成模型的误差按方向分解
        z = np.load(os.path.join(HERE, "r59_out", "KCURVE_f0_b%g.npz" % b), allow_pickle=True)
        PA = z["PA"].astype(np.float32)
        te2 = z["te"]
        assert np.array_equal(te2, te_idx), "样本帧序必须与划分一致"
        m = PA.mean(0)
        vis = (V[te_idx] > 0)
        mask2 = np.repeat(vis, 2, axis=1)
        Ec = ((m - J[te_idx]).reshape(len(te_idx), 2 * NJ) / DIAG) - 0  # 绝对误差（不需减均值）
        proj = (Ec * mask2) @ Vd                              # (n,28)
        e2_dir = (proj ** 2).mean(0)

        # 分档：按 R² 把方向分组
        groups = {"r2>=0.5": r2 >= 0.5, "0.2<=r2<0.5": (r2 >= 0.2) & (r2 < 0.5),
                  "0.05<=r2<0.2": (r2 >= 0.05) & (r2 < 0.2), "r2<0.05": r2 < 0.05}
        frac = {g: float(e2_dir[msk].sum() / e2_dir.sum()) for g, msk in groups.items()}
        var_frac = {g: float(lam[msk].sum() / lam.sum()) for g, msk in groups.items()}
        out["budget"]["%.2f" % b] = {
            "k_regions": int(k), "sel": [int(s) for s in sel],
            "r2": r2.tolist(), "latent_var": lam.tolist(),
            "e2_per_dir": e2_dir.tolist(),
            "err_frac_by_r2": frac, "var_frac_by_r2": var_frac,
            "err_total_norm": float(np.sqrt(e2_dir.sum() / NJ)),
            "share_low_r2": frac["r2<0.05"] + frac["0.05<=r2<0.2"],
        }
        print("b=%.2f  (%d 区域)  R²分布: >=0.5 有 %d 个方向, <0.05 有 %d 个"
              % (b, k, int((r2 >= 0.5).sum()), int((r2 < 0.05).sum())))
        print("        误差占比: " + "  ".join("%s %.1f%%" % (g, v * 100)
                                            for g, v in frac.items()))
        print("        方差占比: " + "  ".join("%s %.1f%%" % (g, v * 100)
                                            for g, v in var_frac.items()), flush=True)

    os.makedirs(DEST, exist_ok=True)
    json.dump(out, open(os.path.join(DEST, "SUBSPACE.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved r60_out/SUBSPACE.json")


if __name__ == "__main__":
    main()
