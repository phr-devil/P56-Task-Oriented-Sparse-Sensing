# -*- coding: utf-8 -*-
"""R58 | 后验聚合算子对比：朴素均值 vs 模式一致聚合（MCPA）

动机（R55C 证据）：best-of-K 相对后验均值恒为 -48%，说明补全后验是多峰的；
朴素均值把不同模式的样本平均成一个**任何真实姿势都不对应**的中间解。
本脚本在同一批 K 个样本上比较聚合算子，隔离"采样"与"聚合"两个环节。

算子:
  mean        朴素均值（R55C 基线）
  medoid      选与其他样本平均距离最小的单个样本
  mode_mean   以 medoid 为中心，取距离 <= q 分位的样本求均值（模式内平均）
  trim_mean   去掉距 medoid 最远的 50% 后平均
  w_mean      以 exp(-d/tau) 加权平均
  best_of_K   用真值选最优样本（上界，仅诊断用）
  oracle_mean 用真值选最优模式后平均（上界）

输出 r56_out/PAGG_f{fold}.json + 每帧 npz（供理论分析）
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
from r55_data import R, C, decode, joint_err  # noqa: E402
import r56_gen as G  # noqa: E402

OUTD = L.OUTD
DIAG = float(np.hypot(R, C))


def load_gen(fold, mode="flow", seed=0):
    net = L.make_unet(base=16).cuda()
    p = os.path.join(OUTD, "gen_gen_%s_f%d_s%d.pt" % (mode, fold, seed))
    net.load_state_dict(torch.load(p, map_location="cpu"))
    return net.eval()


def pairwise(D):
    """D (K,n) -> (K,K,n) 距离"""
    return np.abs(D[:, None, :] - D[None, :, :])


def estimators(PA, gt, q=0.5, tau=0.05):
    """PA (K,n,14,2) 像素坐标, gt (n,14,2). 返回 {name: (n,14,2)}"""
    K, n = PA.shape[0], PA.shape[1]
    # 逐帧逐样本到真值的误差（仅用于 best_of_K 诊断）
    e = np.linalg.norm(PA - gt[None], axis=-1).mean(-1) / DIAG       # (K,n)
    out = {"mean": PA.mean(0)}
    # 逐帧两两距离（像素，归一化）
    flat = PA.reshape(K, n, -1)
    d = np.linalg.norm(flat[:, None] - flat[None], axis=-1) / DIAG    # (K,K,n)
    dsum = d.sum(0)                                                   # (K,n)
    med = np.argmin(dsum, 0)                                          # (n,)
    out["medoid"] = PA[med, np.arange(n)]
    dm = np.linalg.norm(flat - flat[med, np.arange(n)][None], axis=-1) / DIAG   # (K,n) 到 medoid
    thr = np.quantile(dm, q, axis=0)                                  # (n,)
    sel = dm <= thr[None]                                             # (K,n)
    w = sel.astype(np.float32)
    out["mode_mean"] = (PA * w[:, :, None, None]).sum(0) / np.maximum(w.sum(0), 1)[:, None, None]
    # trim：去掉最远 50%
    order = np.argsort(dm, axis=0)
    keep = np.zeros_like(dm, dtype=bool)
    for i in range(n):
        keep[order[: max(1, K // 2), i], i] = True
    w2 = keep.astype(np.float32)
    out["trim_mean"] = (PA * w2[:, :, None, None]).sum(0) / np.maximum(w2.sum(0), 1)[:, None, None]
    # 加权
    ww = np.exp(-dm / tau)
    out["w_mean"] = (PA * ww[:, :, None, None]).sum(0) / np.maximum(ww.sum(0), 1e-9)[:, None, None]
    # best-of-K
    bi = np.argmin(e, 0)
    out["best_of_K"] = PA[bi, np.arange(n)]
    # oracle mode：在"误差最小样本"附近取 50% 最近样本平均
    dg = np.linalg.norm(flat - flat[bi, np.arange(n)][None], axis=-1) / DIAG
    thr2 = np.quantile(dg, q, axis=0)
    sel2 = (dg <= thr2[None]).astype(np.float32)
    out["oracle_mode"] = (PA * sel2[:, :, None, None]).sum(0) / np.maximum(sel2.sum(0), 1)[:, None, None]
    stats = {"medoid_dist": dm.mean(0), "spread": d.sum(0).mean(0) / (K * (K - 1)),
             "best_err": e.min(0), "mean_err": e.mean(0)}
    return out, stats


def run_fold(fold, budgets, policy="center", K=16, nsteps=8, bs=64, seed=0):
    ds = L.Data()
    xn, J, V = ds.xn, ds.J, ds.V
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, te = ds.folds(5, 0)[fold]
    net = load_gen(fold)
    tea = L.load_pose("plain_f%d_s0" % fold)
    res = {}
    store = {}
    t0 = time.time()
    for b in budgets:
        k = L.kof(b)
        E = SP.region_energy(ds.P[te])
        if policy == "center":
            sel = np.tile(SP.sel_center(k, SP.region_energy(ds.P[tr]).mean(0)), (len(te), 1))
        else:
            sel = SP.sel_oracle(k, E)
        keep = SP.mask_from_regions(sel)
        acc = {}
        stats_acc = {}
        for i in range(0, len(te), bs):
            sl = slice(i, i + bs)
            c = torch.from_numpy(G.cond_of(xn[te[sl]], keep[sl], x0)).cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                smp = G.sample(net, c, "flow", K, nsteps)
                flat = smp.reshape(K * len(xn[te[sl]]), 1, R, C)
                tin = torch.cat([flat, torch.ones_like(flat)], 1)
                hm = tea(tin.float())
            pr = decode(hm.float().cpu().numpy()).reshape(K, len(xn[te[sl]]), 14, 2)
            gt = J[te[sl]]
            est, st = estimators(pr.astype(np.float64), gt.astype(np.float64))
            for nm, p in est.items():
                e = joint_err(p, gt, V[te[sl]])
                acc.setdefault(nm, []).append(e)
            for nm, v in st.items():
                stats_acc.setdefault(nm, []).append(v)
        row = {}
        for nm, lst in acc.items():
            e = np.concatenate(lst)
            row[nm] = {"normerr": round(float(np.nanmean(e)), 5),
                       "cell": round(float(np.nanmean(e) * DIAG), 2)}
        res[str(b)] = row
        store[str(b)] = {nm: np.concatenate(v) for nm, v in stats_acc.items()}
        print(" fold %d b=%.2f  " % (fold, b) + "  ".join(
            "%s %.5f" % (nm, v["normerr"]) for nm, v in row.items()) + "  %.0fs" % (time.time() - t0), flush=True)
    res["meta"] = {"fold": fold, "K": K, "nsteps": nsteps, "policy": policy,
                   "n_test": int(len(te)), "sec": round(time.time() - t0, 1)}
    with open(os.path.join(OUTD, "PAGG_f%d.json" % fold), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.join(OUTD, "PAGG_stats_f%d.npz" % fold),
                        **{("b%s_%s" % (b, nm)): v for b, dd in store.items() for nm, v in dd.items()})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0")
    ap.add_argument("--budgets", default="0.05,0.14,0.28,0.50")
    ap.add_argument("--policy", default="center")
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--nsteps", type=int, default=8)
    a = ap.parse_args()
    budgets = [float(x) for x in a.budgets.split(",")]
    for f in [int(x) for x in a.folds.split(",")]:
        run_fold(f, budgets, a.policy, a.K, a.nsteps)


if __name__ == "__main__":
    main()
