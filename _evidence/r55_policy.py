# -*- coding: utf-8 -*-
"""R55 | 学习型因果分配器（LEAP: Learned Energy-and-pose Allocation Policy）

背骨干（randmask 训练的 ConvNeXt）冻结，只训练分配策略：
  s_t = f(上一帧读出能量 ê_{t-1}, 上一帧解码姿态 p_{t-1}, 上一帧动作 a_{t-1})
  a_t = top-k(s_t)
奖励 r_t = err_const - err_t（逐帧），REINFORCE + 滑动基线。
t=0 用训练集中心先验（无历史可用）。全流程因果：不接触 t 帧真值。
"""
import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

import r55_sparse as SP
from r55_data import R, C, SLP, decode, joint_err
from r55_models import ConvNeXtPose

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(ROOT, "_evidence", "r55_out")


class Policy(nn.Module):
    def __init__(self, hid=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * SP.NRG + 28 + 14, hid), nn.GELU(),
            nn.Linear(hid, hid), nn.GELU(),
            nn.Linear(hid, SP.NRG),
        )

    def forward(self, x):
        return self.net(x)


def seqs_of(ds, idx, cov=0):
    g = defaultdict(list)
    for i in idx:
        if ds.cov[i] == cov:
            g[int(ds.sid[i])].append((int(ds.frm[i]), i))
    return [(s, [i for _, i in sorted(v)]) for s, v in sorted(g.items())]


def encode(ema, pose, vis, a_prev):
    """ema (n,72) 归一化后的能量估计; pose (n,14,2)/(R,C); vis (n,14); a_prev (n,72) 0/1"""
    e = ema / (ema.max(1, keepdims=True) + 1e-9)
    p = pose / np.array([C, R], np.float32)
    return np.concatenate([e, a_prev, p.reshape(len(p), -1), vis], 1).astype(np.float32)


@torch.no_grad()
def eval_policy(pol, model, ds, x, x0, seqs, k, scout, meanE, const_err, stochastic=False):
    T = len(seqs[0][1])
    n = len(seqs)
    ema = np.tile(meanE, (n, 1)).astype(np.float32)
    pose = np.zeros((n, 14, 2), np.float32)
    vis = np.zeros((n, 14), np.float32)
    a_prev = np.zeros((n, SP.NRG), np.float32)
    errs = []
    kk = k - len(scout.sc)
    for t in range(T):
        rows = np.array([s[1][t] for s in seqs])
        if t == 0:
            sel = np.tile(scout.select(k, meanE[None])[0], (n, 1))
        else:
            feat = torch.from_numpy(encode(ema, pose, vis, a_prev)).cuda()
            logit = pol(feat)
            if stochastic:
                u = -torch.log(-torch.log(torch.rand_like(logit) + 1e-9) + 1e-9)
                sc = (logit + u).cpu().numpy()
            else:
                sc = logit.cpu().numpy()
            for s_ in scout.sc:
                sc[:, s_] = 1e18
            rest = np.argsort(-sc, 1)[:, :kk]
            sel = np.concatenate([np.tile(scout.sc, (n, 1)), rest], 1)
            a_prev = np.zeros((n, SP.NRG), np.float32)
            np.put_along_axis(a_prev, sel, 1.0, 1)
        keep = SP.mask_from_regions(sel)
        xb = torch.from_numpy(x[rows]).unsqueeze(1).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kb = torch.from_numpy(keep).cuda()
            xb2 = torch.where(kb.unsqueeze(1), xb, torch.tensor(x0, device=xb.device))
            hm = model(xb2)
        p = decode(hm.float().cpu().numpy())
        e = joint_err(p, ds.J[rows], ds.V[rows])
        errs.append(np.nanmean(e, 1))
        es = SP.region_energy(ds.P[rows])
        ep = scout.predict(es)                      # 只用 3 个侦察区（已读）
        ema = 0.5 * ema + 0.5 * ep.astype(np.float32)
        pose, vis = p, ds.V[rows]
    errs = np.stack(errs, 1)                        # (n,T)
    return errs


def main(a):
    ds = SLP()
    tr, te = ds.folds(5, a.foldseed)[a.fold]
    x = ((ds.x - ds.mu) / ds.sd).astype(np.float32)
    x0 = float((0.0 - ds.mu) / ds.sd)
    Etr = SP.region_energy(ds.P[tr])
    meanE = Etr.mean(0)
    scout = SP.Scout(Etr)
    tag_in = a.tag or "cnx_f%d_s%d_randmask20" % (a.fold, a.seed)
    model = ConvNeXtPose()
    model.load_state_dict(torch.load(os.path.join(OUTD, "model_%s.pt" % tag_in), map_location="cpu"))
    model = model.cuda().eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)

    k = SP.budget_k(a.budget)
    trs = seqs_of(ds, tr)
    tes = seqs_of(ds, te)
    print("fold %d | train seqs %d | test seqs %d | k=%d" % (a.fold, len(trs), len(tes), k), flush=True)

    # 常数先验误差（用于奖励基线）
    mu = np.stack([np.mean(ds.J[tr][ds.V[tr][:, j] > 0, j], 0) for j in range(14)])
    ce = np.nanmean(joint_err(np.tile(mu, (len(te), 1, 1)), ds.J[te], ds.V[te]))
    const = float(ce)
    print("const_normerr %.5f" % const, flush=True)

    pol = Policy().cuda()
    opt = torch.optim.Adam(pol.parameters(), lr=a.lr)
    T = len(trs[0][1])
    n = len(trs)
    ema = np.tile(meanE, (n, 1)).astype(np.float32)
    pose = np.zeros((n, 14, 2), np.float32)
    vis = np.zeros((n, 14), np.float32)
    a_prev = np.zeros((n, SP.NRG), np.float32)
    base = 0.0
    kk = k - len(scout.sc)
    hist = []
    t0 = time.time()
    for it in range(a.iters):
        rows = np.array([s[1][it % T] for s in trs])
        if (it % T) == 0:
            ema = np.tile(meanE, (n, 1)).astype(np.float32)
            pose = np.zeros((n, 14, 2), np.float32)
            vis = np.zeros((n, 14), np.float32)
            a_prev = np.zeros((n, SP.NRG), np.float32)
        if (it % T) == 0:
            sel = np.tile(scout.select(k, meanE[None])[0], (n, 1))
            logp = None
        else:
            feat = torch.from_numpy(encode(ema, pose, vis, a_prev)).cuda()
            logit = pol(feat)
            u = -torch.log(-torch.log(torch.rand_like(logit) + 1e-9) + 1e-9)
            sc = (logit + u).detach().cpu().numpy()
            for s_ in scout.sc:
                sc[:, s_] = 1e18
            rest = np.argsort(-sc, 1)[:, :kk]
            sel = np.concatenate([np.tile(scout.sc, (n, 1)), rest], 1)
            lp = torch.log_softmax(logit, -1)
            logp = lp.gather(1, torch.from_numpy(rest).cuda()).sum(1)
        keep = SP.mask_from_regions(sel)
        xb = torch.from_numpy(x[rows]).unsqueeze(1).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            kb = torch.from_numpy(keep).cuda()
            xb2 = torch.where(kb.unsqueeze(1), xb, torch.tensor(x0, device=xb.device))
            hm = model(xb2)
        p = decode(hm.float().cpu().numpy())
        e = joint_err(p, ds.J[rows], ds.V[rows])
        r = const - np.nanmean(e, 1)
        if logp is not None:
            adv = torch.from_numpy((r - base).astype(np.float32)).cuda()
            loss = -(logp * adv).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()
            base = 0.99 * base + 0.01 * float(np.mean(r))
        a_prev = np.zeros((n, SP.NRG), np.float32)
        np.put_along_axis(a_prev, sel, 1.0, 1)
        es = SP.region_energy(ds.P[rows])
        ema = 0.5 * ema + 0.5 * scout.predict(es).astype(np.float32)
        pose, vis = p, ds.V[rows]
        if (it + 1) % 100 == 0:
            hist.append({"it": it + 1, "reward": round(float(np.mean(r)), 5), "base": round(float(base), 5)})
            print("it %4d reward %.5f base %.5f (%.0fs)" % (it + 1, np.mean(r), base, time.time() - t0), flush=True)

    etr = eval_policy(pol, model, ds, x, x0, trs, k, scout, meanE, const)
    ete = eval_policy(pol, model, ds, x, x0, tes, k, scout, meanE, const)
    out = {"model": a.model, "fold": a.fold, "seed": a.seed, "ckpt": tag_in, "k": int(k),
           "budget": a.budget, "iters": a.iters, "lr": a.lr, "const": round(const, 5),
           "train_normerr": round(float(np.nanmean(etr)), 5),
           "test_normerr": round(float(np.nanmean(ete)), 5),
           "test_cell": round(float(np.nanmean(ete) * np.sqrt(R ** 2 + C ** 2)), 2),
           "n_test_frames": int(ete.size), "hist": hist,
           "sec": round(time.time() - t0, 1)}
    print("LEAP test %.5f cell %.2f (const %.5f)" % (out["test_normerr"], out["test_cell"], const), flush=True)
    with open(os.path.join(OUTD, "leap_f%d_s%d.json" % (a.fold, a.seed)), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    torch.save(pol.state_dict(), os.path.join(OUTD, "leap_pol_f%d_s%d.pt" % (a.fold, a.seed)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="cnx")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--foldseed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=float, default=0.2778)
    p.add_argument("--iters", type=int, default=900)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--tag", default="")
    main(p.parse_args())
