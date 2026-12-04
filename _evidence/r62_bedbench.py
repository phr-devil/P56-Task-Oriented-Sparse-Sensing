# -*- coding: utf-8 -*-
"""R62-D | BedPress 311 帧上的**统一协议**三维基准

问题：R62 的 r62_bed3d 用 24 关节 MPJPE（含骨盆，误差≈0.1mm），
      而 R60 的 159.92 mm 用 23 关节 MPJPE（骨盆为原点，不参与统计）。
      两者不可直接相减。本脚本把所有方法统一到 23 关节 + 骨盆相对坐标口径，
      并使用与 r62_bed3d 完全相同的 LOSO 划分。

对照方法（全部在训练折内部做超参选择，无选择偏差）：
  rbf   : RBF 核岭回归 + PCA 降维，(pca_dim, gamma, alpha) 内层 3 折选（复现 R60 的 159.92）
  lin   : 线性岭回归，alpha 内层 3 折选
  prior : 训练集均值姿态（零信息基线）
  japi  : R62 JAPI3D（从 BED3Dpred_*.npz 读，同一折同一帧）

统计：以"受试者"为单位配对自助 2000 次（同一受试者的帧一起重采样）。
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r60_bedkr as B  # noqa: E402

OUTD = os.path.join(HERE, "r62_out")


def pca_fit(X, k):
    mu = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, Vt[:k].T


def pf23(pr23, gt23):
    """(n,23,3) -> 每帧 23 关节平均欧氏误差（mm）"""
    return np.linalg.norm(pr23 - gt23, axis=-1).mean(-1) * 1000


def inner_select_rbf(X, Y, pca_dims, gammas, alphas, nf=3):
    idx = np.arange(len(X))
    best = (1e18, None)
    for kd in pca_dims:
        for g in gammas:
            for al in alphas:
                e = []
                for f in range(nf):
                    ho = idx % nf == f
                    if ho.sum() < 5 or (~ho).sum() < 15:
                        continue
                    mu, V = pca_fit(X[~ho], kd)
                    A, Bq = (X[~ho] - mu) @ V, (X[ho] - mu) @ V
                    sc = float((A ** 2).sum(1).mean()) + 1e-9
                    m = B.krr_fit(B.rbf(A, A, g, sc), Y[~ho], al)
                    pr = B.krr_pred(B.rbf(Bq, A, g, sc), m)
                    e.append(np.linalg.norm(pr - Y[ho], axis=-1).mean())
                if e and np.mean(e) < best[0]:
                    best = (float(np.mean(e)), (kd, g, al))
    return best[1]


def inner_select_lin(X, Y, alphas, nf=3):
    idx = np.arange(len(X))
    best = (1e18, None)
    for al in alphas:
        e = []
        for f in range(nf):
            ho = idx % nf == f
            if ho.sum() < 5 or (~ho).sum() < 15:
                continue
            A = X[~ho]
            G = A.T @ A + al * np.eye(A.shape[1])
            W = np.linalg.solve(G, A.T @ Y[~ho])
            e.append(np.linalg.norm(X[ho] @ W - Y[ho], axis=-1).mean())
        if e and np.mean(e) < best[0]:
            best = (float(np.mean(e)), al)
    return best[1]


def boot_pair(sub, ea, eb, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    us = np.unique(sub)
    out = []
    for _ in range(n):
        pick = rng.choice(us, len(us), replace=True)
        idx = np.concatenate([np.where(sub == u)[0] for u in pick])
        out.append((np.mean(ea[idx]) / np.mean(eb[idx]) - 1) * 100)
    o = np.array(out)
    return [float(o.mean()), float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--japi-pred", default="BED3Dpred_loso311.npz")
    ap.add_argument("--out", default="BEDBENCH.json")
    a = ap.parse_args()

    X, Y, J, sid, n = B.load()
    pca_dims = [30, 60, 120]
    gammas = [0.5, 1.0, 2.0]
    alphas = [0.01, 0.1, 1.0]
    lin_alphas = [1e0, 1e1, 1e2, 1e3, 1e4]

    subs = np.unique(sid)
    E_RBF = np.full(n, np.nan)
    E_LIN = np.full(n, np.nan)
    E_PRI = np.full(n, np.nan)
    rows = []
    for h in subs:
        te = np.where(sid == h)[0]
        tr = np.where(sid != h)[0]
        kd, g, al = inner_select_rbf(X[tr], Y[tr], pca_dims, gammas, alphas)
        mu, V = pca_fit(X[tr], kd)
        A = (X[tr] - mu) @ V
        Bq = (X[te] - mu) @ V
        s = float((A ** 2).sum(1).mean()) + 1e-9
        m = B.krr_fit(B.rbf(A, A, g, s), Y[tr], al)
        pr_r = B.krr_pred(B.rbf(Bq, A, g, s), m).reshape(-1, 23, 3)
        al_l = inner_select_lin(X[tr], Y[tr], lin_alphas)
        G = X[tr].T @ X[tr] + al_l * np.eye(X[tr].shape[1])
        W = np.linalg.solve(G, X[tr].T @ Y[tr])
        pr_l = (X[te] @ W).reshape(-1, 23, 3)
        pri = np.broadcast_to(Y[tr].mean(0).reshape(23, 3), (len(te), 23, 3))
        gt23 = (J[te] - J[te][:, :1])[:, 1:].reshape(-1, 23, 3)
        E_RBF[te] = pf23(pr_r, gt23)
        E_LIN[te] = pf23(pr_l, gt23)
        E_PRI[te] = pf23(pri, gt23)
        rows.append({"sub": int(h), "n": int(len(te)),
                     "rbf": float(E_RBF[te].mean()), "lin": float(E_LIN[te].mean()),
                     "prior": float(E_PRI[te].mean()),
                     "pca": int(kd), "gamma": float(g), "alpha_rbf": float(al),
                     "alpha_lin": float(al_l)})
        print("  sub %2d  rbf %7.2f  lin %7.2f  prior %7.2f  (k=%d g=%.1f a=%.2f)"
              % (h, E_RBF[te].mean(), E_LIN[te].mean(), E_PRI[te].mean(), kd, g, al), flush=True)

    m_rbf = np.array([r["rbf"] for r in rows])
    m_lin = np.array([r["lin"] for r in rows])
    m_pri = np.array([r["prior"] for r in rows])
    res = {"n": int(n), "metric": "MPJPE over 23 non-pelvis joints, pelvis-relative, mm",
           "rbf": {"mean": float(m_rbf.mean()), "sd": float(m_rbf.std(ddof=1))},
           "lin": {"mean": float(m_lin.mean()), "sd": float(m_lin.std(ddof=1))},
           "prior": {"mean": float(m_pri.mean()), "sd": float(m_pri.std(ddof=1))},
           "per_fold": rows, "r60_ref_rbf": 159.92, "r60_ref_lin": 174.15}
    print("\n== 基线（23 关节，%d 帧）RBF %.2f ± %.2f | 线性 %.2f | 均值姿态 %.2f"
          % (n, m_rbf.mean(), m_rbf.std(ddof=1), m_lin.mean(), m_pri.mean()))

    f = os.path.join(OUTD, a.japi_pred)
    if os.path.exists(f):
        z = np.load(f)
        te_all = z["te"].astype(np.int64)
        # r62_bed3d 的 pred/gt 都是 Jr = J - J[:,:1]，已是骨盆相对 24 关节
        J24 = z["pred"].reshape(-1, 24, 3)
        G24 = z["gt"].reshape(-1, 24, 3)
        e_j = pf23(J24[:, 1:], G24[:, 1:])
        sub_j = sid[te_all]
        e_r = E_RBF[te_all]
        e_l = E_LIN[te_all]
        assert not np.isnan(e_r).any(), "存在未覆盖的帧"
        res["japi3d"] = {"mean": float(e_j.mean()),
                         "sd": float(np.array([e_j[sub_j == u].mean()
                                               for u in np.unique(sub_j)]).std(ddof=1))}
        res["paired"] = {
            "japi_vs_rbf_pct": float((e_j.mean() / e_r.mean() - 1) * 100),
            "japi_vs_rbf_boot": boot_pair(sub_j, e_j, e_r),
            "japi_vs_lin_pct": float((e_j.mean() / e_l.mean() - 1) * 100),
            "japi_vs_lin_boot": boot_pair(sub_j, e_j, e_l),
            "win_frames_vs_rbf": float(np.mean(e_j < e_r)),
            "win_subjects_vs_rbf": int(sum(e_j[sub_j == u].mean() < e_r[sub_j == u].mean()
                                           for u in np.unique(sub_j))),
            "n_subjects": int(len(np.unique(sub_j))), "n_frames": int(len(e_j))}
        p = res["paired"]
        print("\n== 统一 23 关节口径（%d 帧 / %d 受试者）" % (p["n_frames"], p["n_subjects"]))
        print("  RBF 核岭(嵌套) %7.2f mm" % e_r.mean())
        print("  线性岭(嵌套)   %7.2f mm" % e_l.mean())
        print("  JAPI3D         %7.2f mm  vs RBF %+.2f%% [%+.2f, %+.2f]"
              % (e_j.mean(), p["japi_vs_rbf_pct"], p["japi_vs_rbf_boot"][1],
                 p["japi_vs_rbf_boot"][2]))
        print("                             vs 线性 %+.2f%% [%+.2f, %+.2f]"
              % (p["japi_vs_lin_pct"], p["japi_vs_lin_boot"][1], p["japi_vs_lin_boot"][2]))
        print("  帧级胜率 vs RBF %.3f ；受试者 %d/%d"
              % (p["win_frames_vs_rbf"], p["win_subjects_vs_rbf"], p["n_subjects"]))
    else:
        print("(no japi pred file %s; 只输出基线)" % f)

    with open(os.path.join(OUTD, a.out), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()
