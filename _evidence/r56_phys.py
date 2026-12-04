# -*- coding: utf-8 -*-
"""R55C | 观测区接触一致性（物理约束）：姿态 -> 压力 的可微渲染器 + 只读区一致性损失

与 PressureNet 的 PMR 的区别: PMR 在**全图**上做重建一致性；这里只在**实际读到的区域**
上做一致性（未读区不假设），因此不会把"幻觉压力"当成监督信号。
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import r55_sparse as SP
import r56_lib as L
from r55_data import R, C, NJ, decode, joint_err

OUTD = L.OUTD


class Renderer(nn.Module):
    """14 个高斯斑 -> 压力场（26x... 192x84）。"""

    def __init__(self, hid=32):
        super().__init__()
        self.sig = nn.Parameter(torch.ones(NJ) * 4.0)
        self.amp = nn.Parameter(torch.ones(NJ))
        self.net = nn.Sequential(
            nn.Conv2d(NJ, hid, 5, padding=2), nn.GroupNorm(4, hid), nn.SiLU(),
            nn.Conv2d(hid, hid, 3, padding=1), nn.GroupNorm(4, hid), nn.SiLU(),
            nn.Conv2d(hid, 1, 1))

    def splat(self, xy):
        yy, xx = torch.meshgrid(torch.arange(R, dtype=torch.float32, device=xy.device),
                                torch.arange(C, dtype=torch.float32, device=xy.device),
                                indexing="ij")
        d2 = (xx[None, None] - xy[..., 0, None, None]) ** 2 + (yy[None, None] - xy[..., 1, None, None]) ** 2
        g = self.amp[None, :, None, None] * torch.exp(-d2 / (2 * self.sig[None, :, None, None] ** 2))
        return g

    def forward(self, xy):
        return self.net(self.splat(xy))


def soft_xy(hm, temp=8.0):
    """heatmap -> 可微坐标 (n,14,2)。"""
    n, J, H, W = hm.shape
    p = (hm * temp).reshape(n, J, -1)
    p = torch.softmax(p, -1)
    idx = torch.arange(H * W, device=hm.device, dtype=torch.float32)
    cx = (p * (idx % W)).sum(-1)
    cy = (p * (idx // W)).sum(-1)
    return torch.stack([cx, cy], -1)


def train_renderer(fold=0, steps=1200, bs=96, lr=2e-3, seed=0):
    ds = L.Data()
    xn, J = ds.xn, ds.J
    tr, te = ds.folds(5, 0)[fold]
    net = Renderer().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.RandomState(seed)
    for it in range(steps):
        b = tr[rng.randint(0, len(tr), bs)]
        xy = torch.from_numpy(J[b]).cuda()
        y = torch.from_numpy(xn[b][:, None]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net(xy.float())
        loss = F.l1_loss(p.float(), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if it % 400 == 0:
            print("  rend %4d l1 %.5f" % (it, float(loss)), flush=True)
    # 测试区渲染质量
    with torch.no_grad():
        b = te[:512]
        p = net(torch.from_numpy(J[b]).cuda().float()).float().cpu().numpy()[:, 0]
        gt = xn[b]
        rr = float(np.corrcoef(p.ravel(), gt.ravel())[0, 1])
    return net.eval(), rr


def train_phys(fold=0, epochs=24, bs=128, lr=5e-4, seed=0, lam=0.3, steps_r=1200):
    torch.manual_seed(seed); np.random.seed(seed)
    ds = L.Data()
    xn, J, V = ds.xn, ds.J, ds.V
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, te = ds.folds(5, 0)[fold]
    rend, rr = train_renderer(fold, steps_r, seed=seed)
    for p in rend.parameters():
        p.requires_grad_(False)
    model = L.make_pose().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = max(1, len(tr) // bs) * epochs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    ks = [L.kof(b) for b in L.BUDGETS[:-1]]
    rng = np.random.RandomState(seed + 7)
    t0 = time.time(); it = 0
    for ep in range(epochs):
        perm = rng.permutation(tr); tot = 0.0; tc = 0.0
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i:i + bs]
            k = ks[rng.randint(len(ks))]
            keep = SP.mask_from_regions(SP.sel_random(k, len(b), rng))
            inp = L.apply_keep(xn[b], keep, x0)
            xb = torch.from_numpy(inp).cuda()
            hm_true = L.heat_target(torch.from_numpy(J[b]), torch.from_numpy(V[b]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hm = model(xb)
            loss = F.mse_loss(hm.float(), hm_true)
            xy = soft_xy(hm.float())
            pr = rend(xy)
            msk = torch.from_numpy(keep.astype(np.float32)[:, None]).cuda()
            obs = torch.from_numpy(xn[b][:, None]).cuda()
            cons = (((pr - obs) ** 2) * msk).sum() / (msk.sum() + 1e-6)
            loss = loss + lam * cons
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sch.step()
            tot += float(loss); tc += float(cons); it += 1
        if ep % 5 == 0 or ep == epochs - 1:
            print("  ep %2d loss %.5f cons %.5f %.0fs" % (ep, tot / it, tc / it, time.time() - t0), flush=True)
    tg = "phys_f%d_s%d" % (fold, seed)
    torch.save(model.state_dict(), os.path.join(OUTD, "pose_%s.pt" % tg))
    return model, tg, rr, time.time() - t0


def main(a):
    m, tg, rr, sec = train_phys(a.fold, a.epochs, a.bs, a.lr, a.seed, a.lam, a.steps)
    out = {"arch": "phys", "fold": a.fold, "tag": tg, "sec": round(sec, 1), "lam": a.lam,
           "renderer_corr": round(rr, 4), "budget": {}}
    e, c, n = L.eval_budget(m, a.fold, 1.0)
    out["full_input"] = {"normerr": round(e, 5), "cell": round(c, 2)}
    for b in L.BUDGETS[:-1]:
        e, c, n = L.eval_budget(m, a.fold, b, "center")
        out["budget"]["%.2f" % b] = {"normerr": round(e, 5), "cell": round(c, 2)}
    L.jdump(out, "T_phys_f%d.json" % a.fold)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lam", type=float, default=0.3)
    p.add_argument("--steps", type=int, default=1200)
    main(p.parse_args())
