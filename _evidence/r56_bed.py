# -*- coding: utf-8 -*-
"""R55C | BedPress 跨床垫/跨受试者泛化（13 人 x 5 床垫，连续帧）

数据: _data_staging/R55/bedpress_cache.npz  P(n,26,64) uint8, C(n,11,2) 质心, sid, matt, frm
任务: 压力场 -> 11 个身体接触质心（像素坐标，归一化到栅格对角线）
划分:
  loso : 留一受试者（13 折），训练/测试同床垫分布
  lomo : 留一床垫（5 折），13 人全参与训练 -> 测未见床垫
  joint: 留一床垫且留 2 名受试者（5x 折），人与床垫双重未见
"""
import argparse
import json
import os
import time

import numpy as np

OUTD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r56_out")
os.makedirs(OUTD, exist_ok=True)
NPZ = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "_data_staging", "R55", "bedpress_cache.npz")
NJ = 11
H, W = 26, 64
DIAG = float(np.hypot(H, W))


def load():
    z = np.load(NPZ)
    P = z["P"].astype(np.float32)
    Cc = z["C"].astype(np.float32)
    sid = z["sid"].astype(np.int32); matt = z["matt"].astype(np.int32); frm = z["frm"].astype(np.int32)
    x = np.log1p(P) / np.log1p(max(1.0, float(np.percentile(P, 99.5))))
    return dict(x=x.astype(np.float32), C=Cc, sid=sid, matt=matt, frm=frm,
                n=len(P), mu=float(x.mean()), sd=float(x.std()))


def model(dp=0.05):
    import torch.nn as nn
    import torch.nn.functional as F

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            c = [32, 64, 96, 128]
            self.s = nn.Sequential(nn.Conv2d(1, c[0], 3, padding=1), nn.GroupNorm(4, c[0]), nn.SiLU(),
                                   nn.Conv2d(c[0], c[1], 3, stride=2, padding=1), nn.GroupNorm(4, c[1]), nn.SiLU(),
                                   nn.Conv2d(c[1], c[2], 3, stride=2, padding=1), nn.GroupNorm(4, c[2]), nn.SiLU(),
                                   nn.Conv2d(c[2], c[3], 3, stride=2, padding=1), nn.GroupNorm(4, c[3]), nn.SiLU())
            self.u = nn.Sequential(nn.ConvTranspose2d(c[3], c[2], 4, stride=2, padding=1), nn.SiLU(),
                                   nn.ConvTranspose2d(c[2], c[1], 4, stride=2, padding=1), nn.SiLU(),
                                   nn.ConvTranspose2d(c[1], c[0], 4, stride=2, padding=1), nn.SiLU(),
                                   nn.Conv2d(c[0], NJ, 1))

        def forward(self, x):
            h = self.s(x)
            h = self.u(h)
            return F.interpolate(h, size=(H, W), mode="bilinear", align_corners=False)

    return M()


def heat(Cc, sigma=2.0):
    import torch
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32),
                            indexing="ij")
    xx = xx.cuda(); yy = yy.cuda()
    cx = Cc[..., 0].cuda()[:, :, None, None]; cy = Cc[..., 1].cuda()[:, :, None, None]
    return torch.exp(-((xx[None, None] - cx) ** 2 + (yy[None, None] - cy) ** 2) / (2 * sigma ** 2))


def decode(h, win=5, thr=0.25):
    return __import__("r55_data").decode(h, win, thr)


def err(pred, gt):
    d = np.linalg.norm(pred - gt, axis=-1) / DIAG
    return float(np.nanmean(d)), float(np.nanmean(d) * DIAG)


def fit(d, tr, te, epochs=12, bs=256, lr=2e-3, seed=0, tag=""):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    m = model().cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    nstep = max(1, len(tr) // bs) * epochs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=nstep, pct_start=0.2)
    rng = np.random.RandomState(seed)
    t0 = time.time()
    for ep in range(epochs):
        perm = rng.permutation(tr)
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i:i + bs]
            xb = torch.from_numpy(d["x"][b][:, None]).cuda()
            hm = heat(torch.from_numpy(d["C"][b]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = m(xb)
                loss = F.mse_loss(out.float(), hm)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    preds = []
    for i in range(0, len(te), 512):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = m(torch.from_numpy(d["x"][te[i:i + 512]][:, None]).cuda())
        preds.append(decode(h.float().cpu().numpy()))
    p = np.concatenate(preds)
    e, cell = err(p, d["C"][te])
    return e, cell, round(time.time() - t0, 1)


def main(a):
    d = load()
    print("n=%d subs=%d matts=%s frames/session med %.0f" % (
        d["n"], len(np.unique(d["sid"])), sorted(np.unique(d["matt"]).tolist()),
        np.median([np.sum((d["sid"] == s) & (d["matt"] == m)) for s in np.unique(d["sid"])
                   for m in np.unique(d["matt"])])), flush=True)
    out = {"n": int(d["n"]), "subjects": int(len(np.unique(d["sid"]))), "splits": {}}
    rng = np.random.RandomState(a.seed)
    subs = np.unique(d["sid"]); matts = np.unique(d["matt"])

    if a.split == "loso":
        for s in subs[: a.limit or len(subs)]:
            te = np.where(d["sid"] == s)[0]
            tr = np.where(d["sid"] != s)[0]
            if a.cap:
                tr = rng.choice(tr, min(len(tr), a.cap), replace=False)
            e, cell, sec = fit(d, tr, te, a.epochs)
            out["splits"]["s%d" % s] = {"normerr": round(e, 5), "cell": round(cell, 3),
                                        "n_test": int(len(te)), "sec": sec}
            print("  holdout subject %d: %.5f (%.2f px)  n_te=%d %.0fs"
                  % (s, e, cell, len(te), sec), flush=True)
    else:
        for m in matts:
            te = np.where(d["matt"] == m)[0]
            if a.split == "lomo":
                tr = np.where(d["matt"] != m)[0]
            else:  # joint: 与测试床垫上的人也不重叠
                hs = rng.choice(subs, a.holdsub, replace=False)
                tr = np.where((d["matt"] != m) & (~np.isin(d["sid"], hs)))[0]
                te = np.where((d["matt"] == m) & (np.isin(d["sid"], hs)))[0]
            if a.cap and len(tr) > a.cap:
                tr = rng.choice(tr, a.cap, replace=False)
            e, cell, sec = fit(d, tr, te, a.epochs)
            out["splits"]["m%d_%s" % (m, a.split)] = {"normerr": round(e, 5), "cell": round(cell, 3),
                                                      "n_test": int(len(te)), "n_train": int(len(tr)), "sec": sec}
            print("  holdout mattress %d (%s): %.5f (%.2f px) n_tr=%d n_te=%d %.0fs"
                  % (m, a.split, e, cell, len(tr), len(te), sec), flush=True)
    vals = np.array([v["normerr"] for v in out["splits"].values()])
    out["mean"] = round(float(vals.mean()), 5)
    out["sd"] = round(float(vals.std(ddof=1)), 5) if len(vals) > 1 else 0.0
    out["best"] = round(float(vals.min()), 5); out["worst"] = round(float(vals.max()), 5)
    out["split"] = a.split; out["epochs"] = a.epochs
    with open(os.path.join(OUTD, "B_%s.json" % a.split), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("MEAN %.5f +- %.5f  (best %.5f worst %.5f)" % (out["mean"], out["sd"], out["best"], out["worst"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="loso", choices=["loso", "lomo", "joint"])
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cap", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--holdsub", type=int, default=2)
    main(p.parse_args())
