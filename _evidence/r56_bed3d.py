# -*- coding: utf-8 -*-
"""R55C | BedPress 三维姿态：压力(26x64) -> SMPL 24 关节旋转（6D 表示）

标签: 逐帧 SMPL body_pose(69) + global_orient(3) = 24 关节轴角
指标: 逐关节测地角误差（度）。不需要 SMPL 网格文件，因此不受其许可阻塞。
划分: loso（留一受试者）/ lomo（留一床垫）/ joint（床垫与受试者双留出）
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r56_out")
os.makedirs(OUT, exist_ok=True)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H, W = 26, 64
NJ = 24


def load_pairs(cache=None):
    z = np.load(cache or os.path.join(ROOT, "_data_staging", "R55", "bedpress_cache.npz"))
    P, sid, matt, frm = z["P"], z["sid"].astype(np.int32), z["matt"].astype(np.int32), z["frm"].astype(np.int32)
    s = np.load(os.path.join(ROOT, "_data_staging", "R55", "bedpress_smpl.npz"))
    key = {}
    for i, (a, b, c) in enumerate(zip(s["sid"], s["matt"], s["frm"])):
        key[(int(a), int(b), int(c))] = i
    idx = np.array([key.get((int(a), int(b), int(c)), -1) for a, b, c in zip(sid, matt, frm)])
    ok = idx >= 0
    P = P[ok]; sid = sid[ok]; matt = matt[ok]; frm = frm[ok]; idx = idx[ok]
    aa = np.concatenate([s["go"][idx][:, None, :], s["bp"][idx].reshape(-1, 23, 3)], 1).astype(np.float32)
    good = np.isfinite(aa).all(axis=(1, 2))
    P, sid, matt, frm, aa = P[good], sid[good], matt[good], frm[good], aa[good]
    x = (np.log1p(P.astype(np.float32)) / np.log1p(max(1.0, float(np.percentile(P, 99.5))))).astype(np.float32)
    return dict(x=x, aa=aa, sid=sid, matt=matt, frm=frm, n=len(P))


def aa2R(aa):
    th = np.linalg.norm(aa, axis=-1, keepdims=True) + 1e-9
    k = aa / th
    K = np.zeros(aa.shape[:-1] + (3, 3), np.float32)
    K[..., 0, 1] = -k[..., 2]; K[..., 0, 2] = k[..., 1]
    K[..., 1, 0] = k[..., 2]; K[..., 1, 2] = -k[..., 0]
    K[..., 2, 0] = -k[..., 1]; K[..., 2, 1] = k[..., 0]
    I = np.eye(3, dtype=np.float32)
    st = np.sin(th)[..., None]
    return I + st * K + (1 - np.cos(th))[..., None] * (K @ K)


def R2aa(R):
    tr = np.trace(R, axis1=-2, axis2=-1)
    c = np.clip((tr - 1) / 2, -1, 1)
    return np.degrees(np.arccos(c))


def six2R(v):
    a1, a2 = v[..., :3], v[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], -1)


def model(drop=0.1):
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            c = [32, 64, 96, 160]
            self.s = nn.Sequential(
                nn.Conv2d(1, c[0], 3, padding=1), nn.GroupNorm(4, c[0]), nn.SiLU(),
                nn.Conv2d(c[0], c[1], 3, stride=2, padding=1), nn.GroupNorm(4, c[1]), nn.SiLU(),
                nn.Conv2d(c[1], c[2], 3, stride=2, padding=1), nn.GroupNorm(4, c[2]), nn.SiLU(),
                nn.Conv2d(c[2], c[3], 3, stride=2, padding=1), nn.GroupNorm(4, c[3]), nn.SiLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(c[3], 256), nn.SiLU())
            self.h = nn.Linear(256, NJ * 6)
            nn.init.zeros_(self.h.weight)
            with torch.no_grad():
                b = torch.zeros(NJ * 6)
                b.view(NJ, 6)[:, 0] = 1.0
                b.view(NJ, 6)[:, 4] = 1.0
                self.h.bias.copy_(b)

        def forward(self, x):
            return self.h(self.s(x)).reshape(-1, NJ, 6)

    return M()


def split(d, kind, hold=None, seed=0):
    rng = np.random.RandomState(seed)
    subs = np.unique(d["sid"]); matts = np.unique(d["matt"])
    if kind == "loso":
        te = np.where(d["sid"] == hold)[0]; tr = np.where(d["sid"] != hold)[0]
    elif kind == "lomo":
        te = np.where(d["matt"] == hold)[0]; tr = np.where(d["matt"] != hold)[0]
    else:
        hs = rng.choice(subs, 3, replace=False)
        te = np.where((d["matt"] == hold) & np.isin(d["sid"], hs))[0]
        tr = np.where((d["matt"] != hold) & (~np.isin(d["sid"], hs)))[0]
    return tr, te


def fit(d, tr, te, epochs=20, bs=256, lr=2e-3, seed=0, verbose=False):
    torch.manual_seed(seed)
    m = model().cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    steps = max(1, len(tr) // bs) * epochs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.2)
    Rg = torch.from_numpy(aa2R(d["aa"])).cuda()
    rng = np.random.RandomState(seed)
    t0 = time.time()
    for ep in range(epochs):
        perm = rng.permutation(tr)
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i:i + bs]
            xb = torch.from_numpy(d["x"][b][:, None]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = m(xb)
            Rp = six2R(v.float())
            loss = F.mse_loss(Rp, Rg[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        if verbose and ep % 5 == 0:
            print("   ep %2d loss %.4f" % (ep, float(loss)), flush=True)
    errs = []
    for i in range(0, len(te), 1024):
        b = te[i:i + 1024]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            Rp = six2R(m(torch.from_numpy(d["x"][b][:, None]).cuda()).float())
        e = R2aa(Rp.float().cpu().numpy())
        errs.append(e)
    E = np.concatenate(errs)                     # (n,24) 度
    return {"geo_mean": round(float(E.mean()), 2), "geo_body": round(float(E[:, 1:].mean()), 2),
            "geo_root": round(float(E[:, 0].mean()), 2), "n_test": int(len(te)),
            "sec": round(time.time() - t0, 1)}


def main(a):
    d = load_pairs(a.cache)
    print("pairs n=%d subs=%d matts=%s" % (d["n"], len(np.unique(d["sid"])),
                                           sorted(np.unique(d["matt"]).tolist())), flush=True)
    out = {"task": "smpl_rotation", "n": int(d["n"]), "splits": {}, "kind": a.kind, "epochs": a.epochs}
    holds = np.unique(d["sid"]) if a.kind == "loso" else np.unique(d["matt"])
    for h in holds:
        tr, te = split(d, a.kind, h, a.seed)
        if len(tr) < 1000 or len(te) < 100:
            continue
        r = fit(d, tr, te, a.epochs, a.bs, a.lr, a.seed)
        out["splits"]["%s%d" % (a.kind[0], h)] = r
        print("  %s holdout %s: geo %.2f deg (body %.2f) n_te=%d %.0fs"
              % (a.kind, h, r["geo_mean"], r["geo_body"], r["n_test"], r["sec"]), flush=True)
    v = np.array([s["geo_mean"] for s in out["splits"].values()])
    out["mean"] = round(float(v.mean()), 2); out["sd"] = round(float(v.std(ddof=1)), 2) if len(v) > 1 else 0.0
    with open(os.path.join(OUT, "B3D_%s.json" % a.kind), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("B3D %s mean %.2f +- %.2f deg" % (a.kind, out["mean"], out["sd"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", default="loso", choices=["loso", "lomo", "joint"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", default="")
    main(p.parse_args())
