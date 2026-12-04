# -*- coding: utf-8 -*-
"""R55C | 条件概率姿态模型（pose-space RealNVP）+ 信息曲线

p(pose | 稀疏压力读数) 用条件归一化流精确建模（28 维，精确 log-likelihood）。
输出:
  * 各预算下的测试 NLL（nat）——可跨预算/跨库比较的信息量曲线
  * 后验均值/中位数姿态的 L2 误差（贝叶斯决策）
  * 校准：预测后验 sd 与真实误差的相关性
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
from r55_data import R, C, NJ, joint_err

OUTD = L.OUTD
D = 2 * NJ


class Ctx(nn.Module):
    def __init__(self, nch=2, dim=128):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(nch, 24, 4, stride=4), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GroupNorm(4, 48), nn.SiLU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1), nn.GroupNorm(4, 96), nn.SiLU(),
            nn.Conv2d(96, 128, 3, stride=2, padding=1), nn.GroupNorm(4, 128), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, dim), nn.SiLU())

    def forward(self, x):
        return self.f(x)


class Coupling(nn.Module):
    def __init__(self, dim, cond, hid=192, flip=False):
        super().__init__()
        self.flip = flip
        self.s = nn.Sequential(nn.Linear(dim // 2 + cond, hid), nn.SiLU(),
                               nn.Linear(hid, hid), nn.SiLU())
        self.st = nn.Linear(hid, dim // 2)
        self.tr = nn.Linear(hid, dim // 2)
        nn.init.zeros_(self.st.weight); nn.init.zeros_(self.st.bias)

    def forward(self, x, c):
        x1, x2 = (x[:, :D // 2], x[:, D // 2:]) if not self.flip else (x[:, D // 2:], x[:, :D // 2])
        h = self.s(torch.cat([x1, c], 1))
        s, t = self.st(h), self.tr(h)
        s = 0.5 * torch.tanh(s) * 1.5
        y2 = x2 * torch.exp(s) + t
        y = torch.cat([x1, y2], 1) if not self.flip else torch.cat([y2, x1], 1)
        return y, s.sum(1)

    def inverse(self, y, c):
        y1, y2 = (y[:, :D // 2], y[:, D // 2:]) if not self.flip else (y[:, D // 2:], y[:, :D // 2])
        # 注意 flip 时 y1 是被保留的那半
        x1 = y1
        h = self.s(torch.cat([x1, c], 1))
        s, t = self.st(h), self.tr(h)
        s = 0.5 * torch.tanh(s) * 1.5
        x2 = (y2 - t) * torch.exp(-s)
        return torch.cat([x1, x2], 1) if not self.flip else torch.cat([x2, x1], 1)


class PoseFlow(nn.Module):
    def __init__(self, nlayers=6, cond=128):
        super().__init__()
        self.ctx = Ctx(dim=cond)
        self.layers = nn.ModuleList([Coupling(D, cond, flip=(i % 2 == 1)) for i in range(nlayers)])

    def forward(self, x, c):
        ldj = 0.0
        for l in self.layers:
            x, d = l(x, c)
            ldj = ldj + d
        return x, ldj

    def nll(self, x, c):
        z, ldj = self.forward(x, c)
        logp = -0.5 * (z ** 2).sum(1) - 0.5 * D * np.log(2 * np.pi) + ldj
        return -logp

    def sample(self, c, K=8):
        n = c.shape[0]
        z = torch.randn(K * n, D, device=c.device)
        cc = c.repeat(K, 1)
        y = z
        for l in reversed(self.layers):
            y = l.inverse(y, cc)
        return y.reshape(K, n, D)


def prep(fold, budget, policy, seed=0):
    ds = L.Data()
    tr, te = ds.folds(5, 0)[fold]
    k = L.kof(budget)
    E = SP.region_energy(ds.P[te])
    if policy == "center":
        sel = np.tile(SP.sel_center(k, SP.region_energy(ds.P[tr]).mean(0)), (len(te), 1))
    elif policy == "oracle":
        sel = SP.sel_oracle(k, E)
    elif policy == "random":
        sel = SP.sel_random(k, len(te), np.random.RandomState(seed))
    elif policy == "full":
        sel = None
    keep = None if sel is None else SP.mask_from_regions(sel)
    return tr, te, keep


def inputs(xn, keep, x0):
    if keep is None:
        return np.stack([xn, np.ones_like(xn)], 1)
    m = keep.astype(np.float32)
    return np.stack([xn * m + x0 * (1 - m), m], 1)


def pose_norm(J):
    return np.stack([(J[..., 0] - C / 2) / (C / 2), (J[..., 1] - R / 2) / (R / 2)], -1).reshape(-1, D)


def main(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    ds = L.Data(); xn = ds.xn; J = ds.J; V = ds.V
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, te, _ = prep(a.fold, 1.0, "full")
    Jtr = J[tr].copy()
    mean_j = np.stack([Jtr[(V[tr] > 0)[:, j], j].mean(0) if (V[tr] > 0)[:, j].any()
                       else Jtr[:, j].mean(0) for j in range(NJ)])
    keep_ok = (V > 0)
    Jimp = J.copy()
    for j in range(NJ):
        bad = ~keep_ok[:, j]
        Jimp[bad, j] = mean_j[j]
    # 训练：随机预算
    ks = [L.kof(b) for b in L.BUDGETS[:-1]] + [SP.NRG]
    net = PoseFlow().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = a.steps
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    rng = np.random.RandomState(a.seed + 3)
    pn = pose_norm(Jimp).astype(np.float32)
    t0 = time.time()
    for it in range(steps):
        b = tr[rng.randint(0, len(tr), a.bs)]
        k = ks[rng.randint(len(ks))]
        keep = None if k >= SP.NRG else SP.mask_from_regions(SP.sel_random(k, len(b), rng))
        inp = inputs(xn[b], keep, x0)
        xb = torch.from_numpy(inp).cuda()
        yb = torch.from_numpy(pn[b]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            c = net.ctx(xb)
        nll = net.nll(yb, c.float())
        loss = nll.mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step(); sch.step()
        if it % 400 == 0:
            print("  step %4d nll %.4f  %.0fs" % (it, float(loss), time.time() - t0), flush=True)
    torch.save(net.state_dict(), os.path.join(OUTD, "pflow_f%d_s%d.pt" % (a.fold, a.seed)))
    # 评测
    out = {"fold": a.fold, "steps": steps, "train_sec": round(time.time() - t0, 1), "budget": {}}
    allv = (V[te] > 0).all(1)
    for b in L.BUDGETS:
        key = "%.2f" % b
        row = {}
        for pol in (["full"] if b >= 1.0 else ["center", "oracle", "random"]):
            _, te2, keep = prep(a.fold, b, pol)
            inp = inputs(xn[te], keep, x0)
            nlls, preds, sds, bestk = [], [], [], []
            for i in range(0, len(te), 512):
                sl = slice(i, i + 512)
                xb = torch.from_numpy(inp[sl]).cuda()
                yb = torch.from_numpy(pn[te[sl]]).cuda()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    c = net.ctx(xb)
                    n = net.nll(yb, c.float())
                    s = net.sample(c.float(), a.K)
                nlls.append(n.float().cpu().numpy())
                s = s.float().cpu().numpy()                      # (K,n,D)
                px = s[..., 0::2] * (C / 2) + C / 2
                py = s[..., 1::2] * (R / 2) + R / 2
                pp = np.stack([px, py], -1)                      # (K,n,14,2)
                preds.append(pp.mean(0)); sds.append(pp.std(0).mean(-1))
                ek = np.stack([joint_err(pp[k], J[te][sl], V[te][sl])
                               for k in range(pp.shape[0])], 0)
                bestk.append(np.nanmin(ek, 0))
            nll = np.concatenate(nlls)
            P = np.concatenate(preds); S = np.concatenate(sds)
            e = joint_err(P, J[te], V[te])
            best = float(np.nanmean(np.concatenate(bestk)))
            row[pol] = {"nll_all": round(float(nll.mean()), 4),
                        "nll_fullvis": round(float(nll[allv].mean()), 4),
                        "normerr": round(float(np.nanmean(e)), 5),
                        "cell": round(float(np.nanmean(e) * np.hypot(R, C)), 2),
                        "uncert_corr": round(float(np.corrcoef(S.ravel(), np.nan_to_num(
                            np.linalg.norm(P - J[te], axis=-1)).ravel())[0, 1]), 3),
                        "uncert_mean": round(float(S.mean()), 3),
                        "best_of_K": round(best, 5),
                        "best_of_K_gain": round(float(best / np.nanmean(e) - 1), 4)}
            print("  b=%.2f %-7s nll %.4f (fullvis %.4f) err %.5f corr %.3f"
                  % (b, pol, nll.mean(), nll[allv].mean(), np.nanmean(e), row[pol]["uncert_corr"]), flush=True)
        out["budget"][key] = row
    L.jdump(out, "PF_f%d.json" % a.fold)
    print(json.dumps(out["budget"], ensure_ascii=False)[:800])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--K", type=int, default=8)
    main(p.parse_args())
