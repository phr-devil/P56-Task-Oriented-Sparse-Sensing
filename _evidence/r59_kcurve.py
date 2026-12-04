# -*- coding: utf-8 -*-
"""R59 · 1/K 边缘化律复核（R58 §8 的数值缺原始产物，本脚本重跑并落盘）

流程（与 r58_pagg.py 完全同一管线，保证可比）：
  字段流 gen_gen_flow_f{fold}_s0 -> K 个补全场 -> teacher(plain_f{fold}_s0) 解码热图
  -> decode 得 14 关键点 -> joint_err 归一化误差

产物：
  r59_out/KCURVE_f{fold}_b{b}.npz   逐帧逐 K 误差曲线 + 解码姿态样本（便于离线复用）
  r59_out/THEORY_K.json             bias²/tr 解算与 K=6 预测检验

内存控制：按帧分批（--bs），每批只保留 K 个样本，算完即弃；姿态样本 float16 落盘。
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
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r59_out")
os.makedirs(DEST, exist_ok=True)


def load_gen(fold, mode="flow", seed=0):
    net = L.make_unet(base=16).cuda()
    p = os.path.join(OUTD, "gen_gen_%s_f%d_s%d.pt" % (mode, fold, seed))
    net.load_state_dict(torch.load(p, map_location="cpu"))
    return net.eval()


def curve_from_samples(PA, gt, V, Ks, n_rep=8, seed=0):
    """PA (K,n,14,2) 解码姿态; gt (n,14,2); V (n,14,1) 可见性
    返回 {K: (n,) 平均误差} 与 {K: (n,n_rep) 各重复误差}"""
    K = PA.shape[0]
    n = PA.shape[1]
    rng = np.random.default_rng(seed)
    out = {}
    raw = {}
    for k in Ks:
        if k > K:
            continue
        acc = np.zeros((n, n_rep), np.float64)
        for r in range(n_rep):
            perm = rng.permutation(K)[:k]
            m = PA[perm].mean(0)                       # (n,14,2)
            e = np.nanmean(joint_err(m, gt, V), axis=1)  # (n,) 关节平均
            acc[:, r] = e
        raw[k] = acc
        out[k] = acc.mean(1)
    return out, raw


def run(fold, b, policy="center", K=16, nsteps=8, bs=16, seed=0, n_rep=8):
    ds = L.Data()
    xn, J, V = ds.xn, ds.J, ds.V
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, te = ds.folds(5, 0)[fold]
    net = load_gen(fold)
    tea = L.load_pose("plain_f%d_s0" % fold)

    k = L.kof(b)
    if policy == "center":
        sel = np.tile(SP.sel_center(k, SP.region_energy(ds.P[tr]).mean(0)), (len(te), 1))
    else:
        sel = SP.sel_oracle(k, SP.region_energy(ds.P[te]))
    keep = SP.mask_from_regions(sel)

    Ks = [1, 2, 4, 6, 8, 12, 16]
    acc = {kk: [] for kk in Ks if kk <= K}
    PAS = []
    t0 = time.time()
    for i in range(0, len(te), bs):
        sl = slice(i, i + bs)
        c = torch.from_numpy(G.cond_of(xn[te[sl]], keep[sl], x0)).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            smp = G.sample(net, c, "flow", K, nsteps)
            flat = smp.reshape(K * len(xn[te[sl]]), 1, R, C)
            hm = tea(torch.cat([flat, torch.ones_like(flat)], 1).float())
        pr = decode(hm.float().cpu().numpy()).reshape(K, len(xn[te[sl]]), 14, 2)
        gt = J[te[sl]]
        cur, _ = curve_from_samples(pr.astype(np.float64), gt.astype(np.float64),
                                    V[te[sl]], Ks, n_rep=n_rep, seed=seed + i)
        for kk in acc:
            acc[kk].append(cur[kk])
        PAS.append(pr.astype(np.float16))
    ser = {kk: np.concatenate(v) for kk, v in acc.items()}
    PA = np.concatenate(PAS, 1)

    np.savez_compressed(os.path.join(DEST, "KCURVE_f%d_b%s.npz" % (fold, b)),
                        PA=PA, err={("K%d" % kk): v for kk, v in ser.items()},
                        te=te)
    return ser, len(te), time.time() - t0


def fit_law(ser, K7=6):
    """用 K=1 与 K=16 解 bias², tr; 检验其余 K。

    量纲必须一致：1/K 律描述的是 **E[e²]**，因此观测侧要用 RMS=sqrt(mean(e²))，
    不能拿平均绝对误差 mean(e) 去比——两者之间隔着 Jensen 间隙
    （28 维下实测该间隙 1.6%~3.0%，会伪装成"律不成立"）。
    """
    if 1 not in ser or 16 not in ser:
        return None
    m1 = float(np.mean(ser[1] ** 2))
    m16 = float(np.mean(ser[16] ** 2))
    tr = (m1 - m16) / (1.0 - 1.0 / 16.0)
    bias2 = m1 - tr
    out = {"bias2": bias2, "bias": float(np.sqrt(max(bias2, 0))), "tr": float(tr),
           "obs_rms": {}, "pred_rms": {}, "rel": {},
           "obs_mean": {}, "jensen_gap": {}}
    for k, v in ser.items():
        o = float(np.sqrt(np.mean(v ** 2)))
        p = float(np.sqrt(max(bias2 + tr / k, 0)))
        out["obs_rms"][str(k)] = o
        out["pred_rms"][str(k)] = p
        out["rel"][str(k)] = float((p - o) / o)
        out["obs_mean"][str(k)] = float(np.mean(v))
        out["jensen_gap"][str(k)] = float((o - float(np.mean(v))) / float(np.mean(v)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--budgets", default="0.05,0.14,0.28,0.50")
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--nsteps", type=int, default=8)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--nrep", type=int, default=8)
    a = ap.parse_args()

    res = {"fold": a.fold, "K": a.K, "nsteps": a.nsteps, "nrep": a.nrep,
           "law": "err^2(K) = bias^2 + tr/K", "budgets": {}}
    for b in [float(x) for x in a.budgets.split(",")]:
        ser, n, sec = run(a.fold, b, K=a.K, nsteps=a.nsteps, bs=a.bs, n_rep=a.nrep)
        f = fit_law(ser)
        res["budgets"][str(b)] = {"n_test": n, "sec": round(sec, 1), "law": f}
        if f:
            print(" b=%.2f  n=%d  bias %.4f  tr %.5f" % (b, n, f["bias"], f["tr"]), flush=True)
            for k in sorted(int(x) for x in f["obs_rms"]):
                print("   K%-2d RMS obs %.4f pred %.4f (%+.2f%%)   mean %.4f  Jensen %+.2f%%"
                      % (k, f["obs_rms"][str(k)], f["pred_rms"][str(k)], f["rel"][str(k)] * 100,
                         f["obs_mean"][str(k)], f["jensen_gap"][str(k)] * 100), flush=True)
            print("   %.0fs" % sec, flush=True)
        json.dump(res, open(os.path.join(DEST, "THEORY_K.json"), "w"),
                  ensure_ascii=False, indent=1)
    print("-> " + os.path.join(DEST, "THEORY_K.json"))


if __name__ == "__main__":
    main()
