# -*- coding: utf-8 -*-
"""R60 · 误差结构分解 v2：可见维受限 + 按真实任务损失求最优决策

相对 v1 的三处修正：
  1. tr 只在「可见关节维」上求（v1 把不可见关节的后验发散也算进去，tr/err² 假高到 1.29）；
  2. α 用**真实任务损失**（逐关节平均 L2 距离，与评测指标一致）网格搜索，
     而不是 28 维平方和——v1 的 α* 在 14%~50% 反而使误差变大的原因就在这里；
  3. 增加逐特征方向的 bias/var 分解与帧内禀难度的方差分量估计。

产物：r60_out/ERRDEC2.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r56_lib as L  # noqa: E402
from r55_data import R, C, NJ, joint_err  # noqa: E402

DIAG = float(np.hypot(R, C))
HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r60_out")
BUDGETS = [0.05, 0.14, 0.28, 0.50]
NAMES = ["ankL", "knL", "hipL", "hipR", "knR", "ankR",
         "wrL", "elL", "shL", "shR", "elR", "wrR", "neck", "head"]


def load(b):
    z = np.load(os.path.join(HERE, "r59_out", "KCURVE_f0_b%g.npz" % b), allow_pickle=True)
    return z["PA"].astype(np.float32), z["te"]


def task_err(pred, gt, vis):
    """与评测一致：逐关节欧氏距离（归一化），对可见关节求均值。"""
    return np.nanmean(joint_err(pred, gt, vis), axis=1)


def main():
    ds = L.Data()
    J, V = ds.J, ds.V
    tr_idx, te_idx = ds.folds(5, 0)[0]

    # 先验 = 训练折上「每受试者每姿态只取一帧」的平均（与零信息基线完全一致）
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

    out = {"budget": {}, "alpha_grid": [round(float(a), 2) for a in np.arange(0, 1.55, 0.05)]}
    eg = []
    for b in BUDGETS:
        PA, te = load(b)
        K, n = PA.shape[0], PA.shape[1]
        gt, vis = J[te], (V[te] > 0)
        m = PA.mean(0)
        err_id = task_err(m, gt, vis)                       # 恒等（现状）
        err_null_f = task_err(np.broadcast_to(prior, (n, NJ, 2)).copy(), gt, vis)
        eg.append(err_id)

        # ---- 1. 可见维受限的 tr ----
        dev = (PA - m[None]).reshape(K, n, NJ, 2) / DIAG    # (K,n,14,2)
        var_j = (dev ** 2).mean(0)                          # (n,14,2)
        vm = vis[..., None].astype(np.float32)
        tr_vis = (var_j.sum(-1) * vis).sum(1) / np.maximum(vis.sum(1), 1)  # (n,) 每关节平均
        err_sq = (err_id ** 2)

        # ---- 2. 逐特征方向的 bias/var ----
        df = dev.transpose(1, 0, 2, 3).reshape(n, K, 2 * NJ)          # (n,K,28)
        Ef = ((m - gt).reshape(n, 2 * NJ) / DIAG)
        mask2 = np.repeat(vis, 2, axis=1)
        pool = df.reshape(-1, 2 * NJ)
        S = (pool.T @ pool) / len(pool)
        w, U = np.linalg.eigh(S)
        order = np.argsort(-w)
        w, U = w[order], U[:, order]
        projE = (Ef * mask2) @ U                                      # (n,28)
        var_d = w                                                 # 每方向池化方差
        err_d = (projE ** 2).mean(0)                                  # 每方向均方误差
        bias_d = np.maximum(err_d - var_d, 0)
        dirs = [{"d": int(i), "var": float(var_d[i]), "err2": float(err_d[i]),
                 "bias_frac": float(bias_d[i] / max(err_d[i], 1e-12))} for i in range(6)]
        cum_var = np.cumsum(w) / w.sum()
        cum_err = np.cumsum(err_d) / err_d.sum()

        # ---- 3. 按真实任务损失的最优收缩 α ----
        grid = np.arange(0, 1.55, 0.05)
        curve = []
        for a in grid:
            pa = prior[None] + a * (m - prior[None])
            curve.append(float(np.mean(task_err(pa, gt, vis))))
        curve = np.array(curve)
        a_star = float(grid[int(np.argmin(curve))])
        # 留出半折：一半选 α，另一半评估
        half = np.arange(n) % 2 == 0
        c0 = np.array([np.mean(task_err(prior[None] + a * (m[half] - prior[None]),
                                       gt[half], vis[half])) for a in grid])
        a0 = float(grid[int(np.argmin(c0))])
        pa_h = prior[None] + a0 * (m[~half] - prior[None])
        e_h = float(np.mean(task_err(pa_h, gt[~half], vis[~half])))
        e_i = float(np.mean(task_err(m[~half], gt[~half], vis[~half])))
        # 反方向：α 选在另一半，评估这一半（双向交叉）
        c1 = np.array([np.mean(task_err(prior[None] + a * (m[~half] - prior[None]),
                                       gt[~half], vis[~half])) for a in grid])
        a1 = float(grid[int(np.argmin(c1))])
        e_h2 = float(np.mean(task_err(prior[None] + a1 * (m[half] - prior[None]),
                                     gt[half], vis[half])))
        e_i2 = float(np.mean(task_err(m[half], gt[half], vis[half])))

        # ---- 4. 逐关节 ----
        per_j = np.nanmean(joint_err(m, gt, vis), axis=0)
        per_j_null = np.nanmean(joint_err(np.broadcast_to(prior, (n, NJ, 2)).copy(), gt, vis), axis=0)
        per_j_a = np.nanmean(joint_err(prior[None] + a_star * (m - prior[None]), gt, vis), axis=0)

        out["budget"]["%.2f" % b] = {
            "n": int(n), "K": int(K),
            "err": float(np.mean(err_id)),
            "err_null": float(np.mean(err_null_f)),
            "err_vs_null_pct": float((np.mean(err_id) / np.mean(err_null_f) - 1) * 100),
            "tr_visible_mean": float(np.mean(tr_vis)),
            "var_share_of_err2": float(np.mean(tr_vis) / max(np.mean(err_sq), 1e-12)),
            "var_share_of_meansq": float(np.mean(tr_vis) / max(np.mean(err_id) ** 2, 1e-12)),
            "dirs_top6": dirs,
            "cum": {str(r): [float(cum_var[r - 1]), float(cum_err[r - 1])]
                    for r in (1, 2, 4, 8, 16)},
            "alpha_star": a_star,
            "err_alpha_star": float(curve[int(np.argmin(curve))]),
            "gain_alpha_pct": float((curve[int(np.argmin(curve))] / np.mean(err_id) - 1) * 100),
            "alpha_curve": [round(float(v), 5) for v in curve],
            "cv": {"a0": a0, "e_shrunk": e_h, "e_identity": e_i,
                   "gain_pct": float((e_h / e_i - 1) * 100),
                   "a1": a1, "e_shrunk2": e_h2, "e_identity2": e_i2,
                   "gain_pct2": float((e_h2 / e_i2 - 1) * 100)},
            "per_joint": per_j.tolist(), "per_joint_null": per_j_null.tolist(),
            "per_joint_shrunk": per_j_a.tolist(),
        }
        print("b=%.2f err %.5f (null %.5f, %+.1f%%)  tr_vis %.5f  var/err2 %.3f  "
              "α*=%.2f gain %+.2f%%  CV %+.2f%% / %+.2f%%"
              % (b, np.mean(err_id), np.mean(err_null_f),
                 (np.mean(err_id) / np.mean(err_null_f) - 1) * 100,
                 np.mean(tr_vis), np.mean(tr_vis) / max(np.mean(err_sq), 1e-12),
                 a_star, (curve[int(np.argmin(curve))] / np.mean(err_id) - 1) * 100,
                 (e_h / e_i - 1) * 100, (e_h2 / e_i2 - 1) * 100), flush=True)

    # ---- 5. 帧内禀难度：方差分量 ----
    E = np.stack(eg, 1)                                    # (n,4)
    # 双向随机效应近似：去掉预算均值后，行均值方差 vs 残差方差
    Rm = E - E.mean(0, keepdims=True)
    row = Rm.mean(1)
    resid = Rm - row[:, None]
    out["frame_effect"] = {
        "var_row": float(row.var()), "var_resid": float(resid.var()),
        "icc": float(row.var() / (row.var() + resid.var())),
        "corr_5_vs_50": float(np.corrcoef(E[:, 0], E[:, 3])[0, 1]),
        "corr_matrix": np.corrcoef(E.T).tolist(),
    }
    q = np.quantile(E[:, 3], 0.9)
    hard = E[:, 3] >= q
    out["frame_effect"]["hard10pct_ratio"] = {
        "%.2f" % b: float(E[hard, i].mean() / E[~hard, i].mean())
        for i, b in enumerate(BUDGETS)}

    os.makedirs(DEST, exist_ok=True)
    json.dump(out, open(os.path.join(DEST, "ERRDEC2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n帧内禀难度: var_row %.5f var_resid %.5f ICC %.3f  corr(5%%,50%%) %.3f"
          % (out["frame_effect"]["var_row"], out["frame_effect"]["var_resid"],
             out["frame_effect"]["icc"], out["frame_effect"]["corr_5_vs_50"]))
    print("50%% 最难 10%% 帧的误差放大倍数:", out["frame_effect"]["hard10pct_ratio"])
    print("\n逐关节（50%% 预算）: 现状 / 零信息 / 收缩后")
    d = out["budget"]["0.50"]
    for j in range(NJ):
        print("  %-5s %.4f  %.4f  %.4f" % (NAMES[j], d["per_joint"][j],
                                           d["per_joint_null"][j], d["per_joint_shrunk"][j]))
    print("\nsaved r60_out/ERRDEC2.json")


if __name__ == "__main__":
    main()
