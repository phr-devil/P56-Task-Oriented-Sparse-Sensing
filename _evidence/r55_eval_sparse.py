# -*- coding: utf-8 -*-
"""R55 | 稀疏读出的零样本评测：同一解码器，只改"读到哪些区"

对每个 (policy, budget) 生成 keep 掩码，把未读区填成"无接触"对应的归一化值 x0，
再前向同一模型，报关节归一化误差。oracle 用真值场选点，仅作上界。
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import r55_sparse as SP
from r55_data import R, C, SLP, decode, joint_err
from r55_models import MAEViT, ConvNeXtPose

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(ROOT, "_evidence", "r55_out")


def load_model(model, path):
    m = ConvNeXtPose() if model == "cnx" else MAEViT()
    m.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
    return m.cuda().eval()


def eval_mask(model, x, x0, keep, idx, bs=256):
    preds = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            xb = torch.from_numpy(x[b]).unsqueeze(1).cuda()
            kb = torch.from_numpy(keep[i:i + bs]).cuda()
            xb = torch.where(kb.unsqueeze(1), xb, torch.tensor(x0, device=xb.device))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hm = model(xb)
            preds.append(decode(hm.float().cpu().numpy()))
    return np.concatenate(preds)


def main(a):
    ds = SLP()
    tr, te = ds.folds(5, a.foldseed)[a.fold]
    x = ((ds.x - ds.mu) / ds.sd).astype(np.float32)
    x0 = float((0.0 - ds.mu) / ds.sd)
    tag_in = a.tag or "%s_f%d_s%d" % (a.model, a.fold, a.seed)
    model = load_model(a.model, os.path.join(OUTD, "model_%s.pt" % tag_in))
    ctx = {"meanE": SP.region_energy(ds.P[tr]).mean(0)}
    t0 = time.time()
    if "fss" in a.policies:
        ctx["sens"] = SP.occlusion_sensitivity(model, x, tr)
        np.save(os.path.join(OUTD, "sens_%s_f%d.npy" % (a.model, a.fold)), ctx["sens"])
    if "dopt" in a.policies or "sal" in a.policies:
        import r55_alg as AL
        kk = SP.budget_k(max(a.budgets))
        sd, ss, Cm = AL.build(model, x, x0, tr, kk, nprobe=4)
        np.save(os.path.join(OUTD, "fisherC_%s_f%d.npy" % (a.model, a.fold)), Cm)
        ctx["dopt_all"], ctx["sal_all"] = sd, ss
    if "scout" in a.policies:
        ctx["scout"] = SP.Scout(SP.region_energy(ds.P[tr]))
    res = {}
    for pol in a.policies:
        for B in a.budgets:
            ctx["energy"] = SP.region_energy(ds.P[te])
            if pol in ("dopt", "sal"):
                ctx[pol] = ctx.get(pol + "_all", np.arange(SP.NRG))[: SP.budget_k(B)]
            sel = SP.build(pol, B, len(te), np.random.RandomState(1000 + int(B * 1000)), ctx)
            keep = SP.mask_from_regions(sel)
            p = eval_mask(model, x, x0, keep, te)
            e = joint_err(p, ds.J[te], ds.V[te])
            key = "%s@%.2f" % (pol, B)
            res[key] = {"normerr": round(float(np.nanmean(e)), 5),
                        "cell": round(float(np.nanmean(e) * np.sqrt(R ** 2 + C ** 2)), 3),
                        "k": int(SP.budget_k(B)),
                        "by_cov": [round(float(np.nanmean(e[ds.cov[te] == c])), 5) for c in (0, 1, 2)]}
            print("%-14s normerr %.5f cell %6.2f" % (key, res[key]["normerr"], res[key]["cell"]), flush=True)
    rec = {"model": a.model, "fold": a.fold, "seed": a.seed, "x0": round(x0, 4),
           "res": res, "sec": round(time.time() - t0, 1),
           "dopt_sel": [int(v) for v in ctx.get("dopt_all", [])][:40],
           "sal_sel": [int(v) for v in ctx.get("sal_all", [])][:40]}
    tag = "sparse_%s_f%d_s%d%s" % (a.model, a.fold, a.seed, "" if not a.tag else "_" + a.tag)
    with open(os.path.join(OUTD, tag + ".json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    print("saved", tag, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="cnx")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--foldseed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--policies", nargs="+", default=["uniform", "random", "center", "oracle", "fss", "scout"])
    p.add_argument("--budgets", nargs="+", type=float, default=[2 / 72, 5 / 72, 10 / 72, 20 / 72])
    p.add_argument("--tag", default="")
    main(p.parse_args())
