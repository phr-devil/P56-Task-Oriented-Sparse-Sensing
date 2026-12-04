# -*- coding: utf-8 -*-
"""R55C | 边缘化曲线的形状：平均在哪一步做，差别有多大

gen-flow 报的是"采 K 个补全 → 各解一次 → 平均姿态"。但还有另一种做法：
"采 K 个补全 → 先平均场 → 只解一次"（即 plug-in 后验均值，退化后就是 gen-pt 的行为）。
两者之差就是解码器非线性的 Jensen 间隙。本脚本用已训练的补全器（不重训）同时给出：

  err_decode_then_mean(k)  : k=1..K 的姿态平均误差（本文做法）
  err_mean_then_decode(k)  : 把前 k 个样本的场平均后再解码的误差（plug-in）
  err_posterior_spread(k)  : 逐关节样本离散度（不确定性）

并拟合 err(k) = a + b / sqrt(k)，把"可被平均掉的部分"与"平均不掉的部分"分开。
"""
import argparse
import json

import numpy as np
import torch

import r55_sparse as SP
import r56_gen as G
import r56_lib as L
from r55_data import R, C, decode, joint_err


def one(fold, budget, K, nsteps, bs, teacher, net):
    ds = L.Data()
    xn, J, V = ds.xn, ds.J, ds.V
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, te = ds.folds(5, 0)[fold]
    k = L.kof(budget)
    keep = SP.mask_from_regions(
        np.tile(SP.sel_center(k, SP.region_energy(ds.P[tr]).mean(0)), (len(te), 1)))
    acc_a, acc_b = [], []          # (K,n,14) 逐样本误差
    for i in range(0, len(te), bs):
        sl = slice(i, i + bs)
        c = torch.from_numpy(G.cond_of(xn[te[sl]], keep[sl], x0)).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            smp = G.sample(net, c, "flow", K, nsteps)                 # (K,n,1,R,C)
            kn, n_ = smp.shape[0], smp.shape[1]
            flat = smp.reshape(kn * n_, 1, R, C)
            tin = torch.cat([flat, torch.ones_like(flat)], 1)
            hm = teacher(tin.float())
        pr = decode(hm.float().cpu().numpy()).reshape(kn, n_, 14, 2)
        acc_a.append(pr)
        # plug-in：前 k 个场的均值再解码（一次前向）
        sm = smp.float()
        mf = sm.mean(0)                                                # (n,1,R,C)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            hm2 = teacher(torch.cat([mf, torch.ones_like(mf)], 1))
        pb = decode(hm2.float().cpu().numpy())                         # (n,14,2) 对应 k=K 的均值场
        acc_b.append(pb)
    PA = np.concatenate(acc_a, 1)                                      # (K,n,14,2)
    PB = np.concatenate(acc_b, 0)                                      # (n,14,2) 仅 K=K 的均值场
    Jte, Vte = J[te], V[te]
    curve = {}
    for kk in (1, 2, 3, 4, 6, 8, 12, 16):
        if kk > K:
            break
        e = joint_err(PA[:kk].mean(0), Jte, Vte)
        sp = PA[:kk].std(0).mean(-1)
        curve[kk] = {"err": round(float(np.nanmean(e)), 5),
                     "cell": round(float(np.nanmean(e) * np.hypot(R, C)), 2),
                     "spread": round(float(np.nanmean(sp) * np.hypot(R, C)), 2)}
    e_b = joint_err(PB, Jte, Vte)
    # 曲线拟合 a + b/sqrt(k)
    ks = np.array(sorted(curve))
    ys = np.array([curve[k]["err"] for k in ks])
    X = np.stack([np.ones_like(ks), 1.0 / np.sqrt(ks)], 1).astype(float)
    coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
    return {"budget": budget, "K": K, "curve": curve,
            "decode_then_mean": {"err": curve[K]["err"]},
            "mean_then_decode": {"err": round(float(np.nanmean(e_b)), 5),
                                 "cell": round(float(np.nanmean(e_b) * np.hypot(R, C)), 2)},
            "jensen_gap": round(float(np.nanmean(e_b) - curve[K]["err"]), 5),
            "fit_a": round(float(coef[0]), 5), "fit_b": round(float(coef[1]), 5)}


def main(a):
    out = {"note": "边缘化曲线形状：decode-then-mean vs mean-then-decode", "folds": {}}
    for f in [int(x) for x in a.folds.split(",")]:
        net = L.make_unet(base=16).cuda()
        net.load_state_dict(torch.load("%s/gen_gen_flow_f%d_s0.pt" % (L.OUTD, f),
                                       map_location="cpu"))
        net.eval()
        tea = L.load_pose("plain_f%d_s0" % f)
        out["folds"]["%d" % f] = {}
        for b in [float(x) for x in a.budgets.split(",")]:
            r = one(f, b, a.K, a.nsteps, a.bs, tea, net)
            out["folds"]["%d" % f]["%.2f" % b] = r
            print("[f%d b%.2f] " % (f, b) + "  ".join(
                "K%d %.5f" % (k, v["err"]) for k, v in r["curve"].items())
                + "  | mean->decode %.5f  jensen %+.5f  fit a=%.4f b=%.4f" % (
                    r["mean_then_decode"]["err"], r["jensen_gap"], r["fit_a"], r["fit_b"]),
                flush=True)
        del net, tea
        torch.cuda.empty_cache()
    L.jdump(out, "KSWEEP.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folds", default="0,1")
    p.add_argument("--budgets", default="0.05,0.14,0.50")
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--nsteps", type=int, default=8)
    p.add_argument("--bs", type=int, default=64)
    main(p.parse_args())
