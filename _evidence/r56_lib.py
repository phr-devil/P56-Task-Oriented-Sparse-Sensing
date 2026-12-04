# -*- coding: utf-8 -*-
"""R55C-R57 | 统一实验库：多预算掩码不变训练、密集教师-稀疏学生、条件生成补全

数据: SLP 压力子集（4,590 唯一帧 x 3 近似重复遮盖 = 13,770 记录）
关键设计:
  * 模型输入 2 通道 (被掩压力, 掩码) —— 显式告知"读没读"，避免用 0 冒充无接触
  * 区域网格 12x6 = 72 区，预算 b -> k = round(b*72)
  * 三种参照分离: R_full_indep（独立全读出）/ R_full_mask（掩码训练的全读出）/ R_oracle(k)
"""
import argparse
import json
import os
import time

import numpy as np

import r55_sparse as SP
from r55_data import C, NJ, R, decode, joint_err

OUTD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r56_out")
os.makedirs(OUTD, exist_ok=True)

BUDGETS = [0.05, 0.14, 0.28, 0.50, 1.00]


def kof(b):
    return max(1, int(round(b * SP.NRG)))


# ---------------------------------------------------------------- 数据/掩码
class Data:
    """延迟加载，避免各脚本重复构造。"""

    _inst = None

    def __new__(cls):
        if cls._inst is None:
            from r55_data import SLP
            d = SLP()
            x = ((d.x - d.mu) / d.sd).astype(np.float32)
            d.xn = x
            cls._inst = d
        return cls._inst


def region_masks(ks, n, seed=0, policy="random", meanE=None):
    """返回 list of (n,72) int 选择 + (n,R,C) bool。"""
    rng = np.random.RandomState(seed)
    out = []
    for k in ks:
        if policy == "random":
            sel = SP.sel_random(k, n, rng)
        elif policy == "center":
            sel = np.tile(SP.sel_center(k, meanE), (n, 1))
        else:
            raise ValueError(policy)
        out.append((k, sel, SP.mask_from_regions(sel)))
    return out


def apply_keep(xn, keep, x0):
    """xn (n,R,C) -> 2 通道输入。"""
    m = keep.astype(np.float32)
    v = xn * m + x0 * (1.0 - m)
    return np.stack([v, m], 1)


# ---------------------------------------------------------------- 模型
def make_pose(nch=2, nj=NJ, arch="cnx", w=1.0, dep=1.0):
    """w=宽度倍数，dep=深度倍数（每 stage block 数），用于容量标定。"""
    import torch.nn as nn
    import torch.nn.functional as F
    from r55_models import ConvNeXtPose

    dims = tuple(max(8, int(round(d * w / 8)) * 8) for d in (64, 128, 256, 384))
    depths = tuple(max(1, int(round(d * dep))) for d in (3, 3, 9, 3))

    class Pose(nn.Module):
        def __init__(self):
            super().__init__()
            m = ConvNeXtPose(dims=dims, depths=depths, dp=0.1)
            m.stem = nn.Sequential(nn.Conv2d(nch, dims[0], 4, stride=4),
                                   nn.GroupNorm(1, dims[0]))
            self.m = m

        def forward(self, x, return_feat=False):
            return self.m(x, return_feat=return_feat)

    return Pose()


def make_unet(base=32, nch_out=1, nch_in=2):
    """条件 rectified-flow 速度场网络（192x84 -> 24x11 三级）。"""
    import torch.nn as nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                             nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())

    class U(nn.Module):
        def __init__(self):
            super().__init__()
            self.t = nn.Sequential(nn.Linear(1, base), nn.SiLU(), nn.Linear(base, base))
            self.e1 = blk(nch_in + nch_out + base, base)
            self.e2 = blk(base, base * 2)
            self.e3 = blk(base * 2, base * 4)
            self.d2 = blk(base * 4 + base * 2, base * 2)
            self.d1 = blk(base * 2 + base, base)
            self.o = nn.Conv2d(base, nch_out, 1)
            self.p = nn.MaxPool2d(2)

        def forward(self, xt, cond, t):
            import torch
            import torch.nn.functional as F
            h = torch.cat([xt, cond], 1)
            tb = self.t(t[:, None])[:, :, None, None].expand(-1, -1, h.shape[2], h.shape[3])
            h = torch.cat([h, tb], 1)
            a = self.e1(h)
            b = self.e2(self.p(a))
            c = self.e3(self.p(b))
            u = F.interpolate(c, size=b.shape[2:], mode="nearest")
            b2 = self.d2(torch.cat([u, b], 1))
            u = F.interpolate(b2, size=a.shape[2:], mode="nearest")
            a2 = self.d1(torch.cat([u, a], 1))
            return self.o(a2)

    return U()


# ---------------------------------------------------------------- 训练
def heat_target(J, V, sigma=3.0):
    import torch
    yy, xx = torch.meshgrid(torch.arange(R, dtype=torch.float32),
                            torch.arange(C, dtype=torch.float32), indexing="ij")
    xx = xx.cuda(); yy = yy.cuda()
    cx = J[..., 0].cuda()[:, :, None, None]
    cy = J[..., 1].cuda()[:, :, None, None]
    d2 = (xx[None, None] - cx) ** 2 + (yy[None, None] - cy) ** 2
    hm = torch.exp(-d2 / (2 * sigma ** 2)) * (V.cuda()[:, :, None, None] > 0).float()
    return hm.float()


def train_pose(fold=0, arch="mask", epochs=20, bs=128, lr=5e-4, seed=0, teacher=None,
               lam=0.5, tag=None, verbose=True, w=1.0, dep=1.0, init=None):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed); np.random.seed(seed)
    ds = Data()
    xn, J, V = ds.xn, ds.J, ds.V
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, te = ds.folds(5, 0)[fold]
    Etr = SP.region_energy(ds.P[tr]); meanE = Etr.mean(0)
    ks = [kof(b) for b in BUDGETS if b < 1.0]
    model = make_pose(w=w, dep=dep).cuda()
    if init is not None:
        missing = model.load_state_dict(init, strict=False)
        if verbose:
            print("  init from pretrained (missing=%d, unexpected=%d)"
                  % (len(missing.missing_keys), len(missing.unexpected_keys)), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    nstep = max(1, len(tr) // bs) * epochs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=nstep, pct_start=0.15)
    tea = None
    if teacher is not None:
        tea = teacher.cuda().eval()
        for p in tea.parameters():
            p.requires_grad_(False)
    rng = np.random.RandomState(seed + 7)
    it = 0; t0 = time.time()
    for ep in range(epochs):
        perm = rng.permutation(tr); tot = 0.0
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i:i + bs]
            if arch == "plain":
                inp = np.stack([xn[b], np.ones_like(xn[b])], 1)
            elif arch == "mix" and rng.rand() < 0.4:
                inp = np.stack([xn[b], np.ones_like(xn[b])], 1)
            else:
                k = ks[rng.randint(len(ks))]
                sel = SP.sel_random(k, len(b), rng)
                inp = apply_keep(xn[b], SP.mask_from_regions(sel), x0)
            xb = torch.from_numpy(inp).cuda()
            hm = heat_target(torch.from_numpy(J[b]), torch.from_numpy(V[b]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb)
                loss = F.mse_loss(out.float(), hm)
            if tea is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    _, ft = tea(xb, return_feat=True)
                _, fs = model(xb, return_feat=True)
                loss = loss + lam * F.mse_loss(fs.float(), ft.float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sch.step()
            tot += float(loss.item()); it += 1
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print("  ep %2d loss %.5f  %.0fs" % (ep, tot / max(1, it), time.time() - t0), flush=True)
    tg = tag or ("%s_f%d_s%d%s" % (arch, fold, seed,
                                   "" if (w == 1.0 and dep == 1.0) else "_w%g_d%g" % (w, dep)))
    torch.save(model.state_dict(), os.path.join(OUTD, "pose_%s.pt" % tg))
    return model, tg, time.time() - t0


def load_pose(tg, nch=2):
    import torch
    fp = os.path.join(OUTD, "pose_%s.pt" % tg)
    if not os.path.exists(fp):
        return None
    m = make_pose(nch=nch).cuda()
    m.load_state_dict(torch.load(fp, map_location="cpu"), strict=False)
    return m.eval()


# ---------------------------------------------------------------- 评测
def eval_budget(model, fold=0, budget=0.28, policy="center", seed=0, sub=None, bs=256,
                pool=None, mask_only=False):
    """policy: center|random|oracle|scout|tprev|full。返回 (normerr, cell, n)。

    mask_only=True: 把压力通道全部置为 x0（等价于"一处都没读到"），只保留二值掩码，
    用于量化"掩码本身泄漏了多少姿态信息"（神谕泄漏诊断）。
    """
    import torch
    ds = Data()
    xn, J, V = ds.xn, ds.J, ds.V
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, te = ds.folds(5, 0)[fold]
    idx = te if sub is None else sub
    if policy == "full" or budget >= 1.0:
        inp = np.stack([xn[idx], np.ones_like(xn[idx])], 1)
        if mask_only:
            inp[:, 0] = x0
        preds = []
        for i in range(0, len(idx), bs):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                h = model(torch.from_numpy(inp[i:i + bs]).cuda())
            preds.append(decode(h.float().cpu().numpy()))
        p = np.concatenate(preds)
        e = joint_err(p, J[idx], V[idx])
        return float(np.nanmean(e)), float(np.nanmean(e) * np.hypot(R, C)), int(len(idx))
    k = kof(budget)
    E = SP.region_energy(ds.P[idx])
    if policy == "none":
        sel = np.zeros((len(idx), 0), int)
    elif policy == "center":
        sel = np.tile(SP.sel_center(k, SP.region_energy(ds.P[tr]).mean(0)), (len(idx), 1))
    elif policy == "random":
        sel = SP.sel_random(k, len(idx), np.random.RandomState(seed))
    elif policy == "oracle":
        sel = SP.sel_oracle(k, E)
    elif policy == "scout":
        sc = SP.Scout(SP.region_energy(ds.P[tr]))
        sel = sc.select(k, E)
    elif policy == "tprev":
        sel = np.tile(SP.sel_center(k, SP.region_energy(ds.P[tr]).mean(0)), (len(idx), 1))
        # 同 (sid,cov) 的上一帧真值能量（半 oracle，需时序）
        key = {}
        for i, (s, c, f) in enumerate(zip(ds.sid, ds.cov, ds.frm)):
            key[(int(s), int(c), int(f))] = i
        for a, i in enumerate(idx):
            ii = key.get((int(ds.sid[i]), int(ds.cov[i]), int(ds.frm[i]) - 1))
            if ii is not None:
                sel[a] = np.argsort(-SP.region_energy(ds.P[ii:ii + 1])[0])[:k]
    else:
        raise ValueError(policy)
    keep = SP.mask_from_regions(sel)
    preds = []
    for i in range(0, len(idx), bs):
        inp = apply_keep(xn[idx[i:i + bs]], keep[i:i + bs], x0)
        if mask_only:
            inp[:, 0] = x0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(torch.from_numpy(inp).cuda())
        preds.append(decode(h.float().cpu().numpy()))
    p = np.concatenate(preds)
    e = joint_err(p, J[idx], V[idx])
    return float(np.nanmean(e)), float(np.nanmean(e) * np.hypot(R, C)), int(len(idx))


def jdump(obj, name):
    with open(os.path.join(OUTD, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=lambda o: (
            float(o) if isinstance(o, (np.floating,)) else int(o) if isinstance(o, np.integer)
            else list(o) if isinstance(o, np.ndarray) else str(o)))
