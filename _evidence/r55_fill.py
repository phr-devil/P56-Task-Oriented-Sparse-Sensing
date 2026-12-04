# -*- coding: utf-8 -*-
"""R55 | 未读区的填补方式，而不是读哪里，是不是主要瓶颈？

同一鲁棒模型、同一分配策略，只换"未读感测单元填什么"：
  const  : 训练时的基线做法（填 x0 = 无接触）
  mean   : 填该帧已读单元均值
  near   : 填最近已读单元（欧氏距离变换）
  gauss  : 已读单元的归一化高斯核加权（压力扩散先验）
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter

import r55_sparse as SP
from r55_data import R, C, SLP, decode, joint_err
from r55_models import ConvNeXtPose

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(ROOT, "_evidence", "r55_out")


def fill(xn, keep, mode, x0):
    """xn (n,R,C) 归一化输入；keep (n,R,C) bool -> 填补后的 (n,R,C)"""
    if mode == "const":
        return np.where(keep, xn, x0).astype(np.float32)
    out = np.empty_like(xn)
    for i in range(len(xn)):
        k = keep[i]
        if not k.any():
            out[i] = x0
            continue
        if mode == "mean":
            out[i] = np.where(k, xn[i], xn[i][k].mean())
        elif mode == "near":
            _, (iy, ix) = distance_transform_edt(~k, return_indices=True)
            out[i] = xn[i][iy, ix]
        elif mode == "gauss":
            s = 6.0
            num = gaussian_filter(xn[i] * k, s, mode="nearest")
            den = gaussian_filter(k.astype(np.float32), s, mode="nearest")
            g = num / np.maximum(den, 1e-6)
            out[i] = np.where(k, xn[i], g)
        else:
            raise ValueError(mode)
    return out.astype(np.float32)


def main(a):
    ds = SLP()
    tr, te = ds.folds(5, a.foldseed)[a.fold]
    xn = ((ds.x - ds.mu) / ds.sd).astype(np.float32)
    x0 = float((0.0 - ds.mu) / ds.sd)
    Etr = SP.region_energy(ds.P[tr])
    scout = SP.Scout(Etr)
    meanE = Etr.mean(0)
    tag_in = a.tag or "cnx_f%d_s%d_randmask20" % (a.fold, a.seed)
    model = ConvNeXtPose()
    model.load_state_dict(torch.load(os.path.join(OUTD, "model_%s.pt" % tag_in), map_location="cpu"), strict=False)
    model = model.cuda().eval()
    k = SP.budget_k(a.budget)
    t0 = time.time()
    res = {}
    for pol in a.policies:
        if pol == "center":
            sel = np.tile(SP.sel_center(k, meanE), (len(te), 1))
        elif pol == "scout":
            sel = scout.select(k, SP.region_energy(ds.P[te]))
        elif pol == "oracle":
            sel = SP.sel_oracle(k, SP.region_energy(ds.P[te]))
        elif pol == "uniform":
            sel = np.tile(SP.sel_uniform(k), (len(te), 1))
        else:
            raise ValueError(pol)
        keep = SP.mask_from_regions(sel)
        for mode in a.fills:
            preds = []
            for i in range(0, len(te), 256):
                b = te[i:i + 256]
                xb = torch.from_numpy(fill(xn[b], keep[i:i + 256], mode, x0)).unsqueeze(1).cuda()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    hm = model(xb)
                preds.append(decode(hm.float().cpu().numpy()))
            p = np.concatenate(preds)
            e = joint_err(p, ds.J[te], ds.V[te])
            key = "%s|%s" % (pol, mode)
            res[key] = {"normerr": round(float(np.nanmean(e)), 5),
                        "cell": round(float(np.nanmean(e) * np.sqrt(R ** 2 + C ** 2)), 2)}
            print("%-18s normerr %.5f cell %6.2f" % (key, res[key]["normerr"], res[key]["cell"]), flush=True)
    rec = {"fold": a.fold, "seed": a.seed, "ckpt": tag_in, "budget": a.budget, "k": int(k),
           "n_frames": int(len(te)), "res": res, "sec": round(time.time() - t0, 1)}
    with open(os.path.join(OUTD, "fill_f%d_s%d_b%s.json" % (a.fold, a.seed, int(round(a.budget * 72)))), "w",
              encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    print("saved", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--foldseed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=float, default=0.2778)
    p.add_argument("--tag", default="")
    p.add_argument("--policies", nargs="+", default=["center", "scout", "oracle"])
    p.add_argument("--fills", nargs="+", default=["const", "mean", "near", "gauss"])
    main(p.parse_args())
