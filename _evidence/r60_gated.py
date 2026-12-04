# -*- coding: utf-8 -*-
"""R60 · 后验决策：按真实任务损失、用测试时可得的量做逐帧/逐关节收缩

动机（来自 ERRDEC2）：全局最优收缩 α* 在 5% 预算只有 0.55，gain −1.63%；
在 14%~50% 上 α*≈1 且无收益。说明「该信多少模型」随预算变，但**逐帧**可能更不均匀
（ICC=0.818 说明难度是帧层面的）。

本脚本只允许用测试时真正拿得到的量作为门控信号：
    spread_i   = K 个样本到其均值的平均距离（后验分散度，无需真值）
    agree_i    = 样本间逐关节中位距离 / 均值距离（分歧形状）
    ent        = 预算 b（已知）
**不使用 best_err / 真值 / 任何离线 oracle 量。**

评测协议：折 0 测试集按帧奇偶二分，一半拟合门控参数、另一半评估，双向各做一次。

产物：r60_out/GATED.json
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


def prior_of(ds, tr_idx):
    J, V = ds.J, ds.V
    seen, uniq = set(), []
    for i in tr_idx:
        k = (int(ds.sid[i]), int(ds.frm[i]))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(i)
    uniq = np.array(uniq)
    p = np.zeros((NJ, 2), np.float32)
    for j in range(NJ):
        ok = V[uniq, j] > 0
        p[j] = J[uniq][ok, j].mean(0) if ok.any() else J[uniq][:, j].mean(0)
    return p, uniq


def metric(pred, gt, vis):
    """项目统一口径：逐帧对可见关节取均值，再对帧取均值。"""
    return float(np.mean(np.nanmean(joint_err(pred, gt, vis), axis=1)))


def signals(PA, vis):
    """只用样本自身构造门控信号。PA (K,n,14,2) 像素。"""
    K, n = PA.shape[0], PA.shape[1]
    m = PA.mean(0)
    dev = np.linalg.norm(PA - m[None], axis=-1)                 # (K,n,14) 像素
    spread_j = np.sqrt((dev ** 2).mean(0)) / DIAG              # (n,14)
    spread = (spread_j * vis).sum(1) / np.maximum(vis.sum(1), 1)   # (n,)
    # 分歧：样本两两距离的离散度相对值（形状而非尺度）
    d_pair = np.linalg.norm(PA[:, None] - PA[None, :], axis=-1)  # (K,K,n,14)
    iu = np.triu_indices(K, 1)
    pd = d_pair[iu].transpose(1, 0, 2)                          # (n, K(K-1)/2, 14)
    pdm = (pd * vis[:, None, :]).sum(2) / np.maximum(vis.sum(1), 1)[:, None]  # (n,P,)
    rel = pdm.std(1) / np.maximum(pdm.mean(1), 1e-9)                          # (n,)
    return spread, spread_j, rel


def shrink_fit_eval(m, prior, gt, vis, sig, half_fit, grid):
    """按 sig 的分位分箱，每箱在 fit 半折上选 α，在另一折评估。"""
    edges = np.quantile(sig[half_fit], np.linspace(0, 1, 5))
    edges[0], edges[-1] = -np.inf, np.inf
    bin_id = np.digitize(sig, edges[1:-1])
    alphas = np.ones(4)
    for k in range(4):
        sel = half_fit & (bin_id == k)
        if sel.sum() < 30:
            continue
        errs = []
        for a in grid:
            p = prior[None] + a * (m[sel] - prior[None])
            errs.append(metric(p, gt[sel], vis[sel]))
        alphas[k] = grid[int(np.argmin(errs))]
    out = np.empty_like(m)
    for k in range(4):
        sel = bin_id == k
        out[sel] = prior[None] + alphas[k] * (m[sel] - prior[None])
    return out, alphas


def main():
    ds = L.Data()
    J, V = ds.J, ds.V
    tr_idx, te_idx = ds.folds(5, 0)[0]
    prior, _ = prior_of(ds, tr_idx)
    grid = np.arange(0, 1.55, 0.05)
    res = {"budget": {}, "protocol": "fold0 test 按帧奇偶二分，双向交叉"}
    for b in BUDGETS:
        z = np.load(os.path.join(HERE, "r59_out", "KCURVE_f0_b%g.npz" % b), allow_pickle=True)
        PA = z["PA"].astype(np.float32)
        te = z["te"]
        n = PA.shape[1]
        gt, vis = J[te], (V[te] > 0)
        m = PA.mean(0)
        spread, spread_j, shape = signals(PA, vis)
        err_id = metric(m, gt, vis)
        err_null = metric(np.broadcast_to(prior, (n, NJ, 2)).copy(), gt, vis)

        rows = {}
        for nm, sig in (("spread", spread), ("shape", shape)):
            acc = []
            alphas_all = []
            for flip in (0, 1):
                hf = (np.arange(n) % 2 == flip)
                pr, al = shrink_fit_eval(m, prior, gt, vis, sig, hf, grid)
                ho = ~hf
                acc.append(metric(pr[ho], gt[ho], vis[ho]))
                alphas_all.append(al)
            base = err_id
            rows[nm] = {"err_bidir": float(np.mean(acc)),
                        "gain_pct": float((np.mean(acc) / base - 1) * 100),
                        "alphas": [a.tolist() for a in alphas_all]}

        # 全局 α（对照）
        gacc = []
        for flip in (0, 1):
            hf = (np.arange(n) % 2 == flip)
            errs = [metric(prior[None] + a * (m[hf] - prior[None]),
                           gt[hf], vis[hf]) for a in grid]
            a0 = grid[int(np.argmin(errs))]
            ho = ~hf
            gacc.append(metric(prior[None] + a0 * (m[ho] - prior[None]),
                               gt[ho], vis[ho]))
        rows["global"] = {"err_bidir": float(np.mean(gacc)),
                          "gain_pct": float((np.mean(gacc) / err_id - 1) * 100)}

        # 逐关节收缩（每关节一个 α，双向）
        pacc = []
        for flip in (0, 1):
            hf = (np.arange(n) % 2 == flip)
            ho = ~hf
            pred = np.empty_like(m)
            for j in range(NJ):
                best = (1e18, 1.0)
                for a in grid:
                    p = prior[j] + a * (m[hf, j] - prior[j])
                    e = np.abs(p - gt[hf, j]).sum(-1)
                    v = vis[hf, j]
                    e = float((e * v).sum() / max(v.sum(), 1))
                    if e < best[0]:
                        best = (e, a)
                pred[:, j] = prior[j] + best[1] * (m[:, j] - prior[j])
            pacc.append(metric(pred[ho], gt[ho], vis[ho]))
        rows["per_joint"] = {"err_bidir": float(np.mean(pacc)),
                             "gain_pct": float((np.mean(pacc) / err_id - 1) * 100)}

        res["budget"]["%.2f" % b] = {"err_identity": err_id, "err_null": err_null, **rows}
        print("b=%.2f  identity %.5f  null %.5f | " % (b, err_id, err_null) +
              "  ".join("%s %+.2f%%" % (k, v["gain_pct"]) for k, v in rows.items()),
              flush=True)
        if b == 0.05:
            print("    spread 分箱 α（两向）:", [[round(x, 2) for x in a] for a in rows["spread"]["alphas"]])

    os.makedirs(DEST, exist_ok=True)
    json.dump(res, open(os.path.join(DEST, "GATED.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved r60_out/GATED.json")


if __name__ == "__main__":
    main()
