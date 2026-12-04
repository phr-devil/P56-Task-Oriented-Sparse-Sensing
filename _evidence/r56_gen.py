# -*- coding: utf-8 -*-
"""R55C | 条件生成式压力补全 + 贝叶斯边缘化

两种补全器:
  flow : 条件 rectified flow（x0=噪声 -> x1=压力场），可采样多个补全
  pt   : 同架构确定性回归（L2），作为"点估计补全"对照
两者都只看到被读区域与掩码，不看真值。

评测: 用**冻结的独立全读出教师**（plain_f{fold}）解码补全场；对 flow 采样 K 个补全
      分别解码后平均（边缘化），并记录样本离散度作为不确定性。
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import r55_sparse as SP
import r56_lib as L
from r55_data import R, C, decode, joint_err

OUTD = L.OUTD


def masks_for(n, k, rng):
    return SP.mask_from_regions(SP.sel_random(k, n, rng))


def cond_of(xn, keep, x0):
    m = keep.astype(np.float32)
    return np.stack([xn * m + x0 * (1 - m), m], 1)


def train_completion(fold=0, mode="flow", steps=3000, bs=64, lr=2e-3, seed=0, verbose=True):
    torch.manual_seed(seed); np.random.seed(seed)
    ds = L.Data()
    xn = ds.xn
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, te = ds.folds(5, 0)[fold]
    ks = [L.kof(b) for b in L.BUDGETS[:-1]]
    net = L.make_unet(base=16).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    rng = np.random.RandomState(seed + 11)
    t0 = time.time()
    for it in range(steps):
        b = tr[rng.randint(0, len(tr), bs)]
        k = ks[rng.randint(len(ks))]
        keep = masks_for(bs, k, rng)
        c = torch.from_numpy(cond_of(xn[b], keep, x0)).cuda()
        x1 = torch.from_numpy(xn[b][:, None]).cuda()
        if mode == "flow":
            x0t = torch.randn_like(x1)
            t = torch.rand(bs, 1, 1, 1, device=x1.device)
            xt = (1 - t) * x0t + t * x1
            tgt = x1 - x0t
        else:
            xt = torch.randn_like(x1) * 0.05
            t = torch.zeros(bs, 1, 1, 1, device=x1.device)
            tgt = x1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = net(xt, c, t.squeeze(-1).squeeze(-1).squeeze(-1) if t.dim() > 2 else t)
        v = v.float()
        if mode == "flow":
            loss = F.mse_loss(v, tgt)
        else:
            loss = (v - tgt).abs().mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step(); sch.step()
        if verbose and it % 500 == 0:
            print("  step %4d loss %.5f %.0fs" % (it, float(loss), time.time() - t0), flush=True)
    tg = "gen_%s_f%d_s%d" % (mode, fold, seed)
    torch.save(net.state_dict(), os.path.join(OUTD, "gen_%s.pt" % tg))
    return net, tg, time.time() - t0


def sample(net, c, mode="flow", K=1, nsteps=16):
    """返回 (K, n, 1, R, C) 补全场。所有 K 个样本一次积分，避免重复前向。"""
    n = c.shape[0]
    cc = c.repeat(K, 1, 1, 1)
    if mode == "flow":
        x = torch.randn(K * n, 1, R, C, device=c.device)
        dt = 1.0 / nsteps
        for s in range(nsteps):
            t = torch.full((K * n,), s * dt, device=c.device)
            x = x + dt * net(x, cc, t).float()
    else:
        x = torch.randn(K * n, 1, R, C, device=c.device) * 0.05
        x = net(x, cc, torch.zeros(K * n, device=c.device)).float()
    return x.reshape(K, n, 1, R, C)


def run(fold=0, mode="flow", budget=0.28, policy="center", K=6, nsteps=8, bs=64,
        teacher=None, net=None):
    ds = L.Data()
    xn, J, V = ds.xn, ds.J, ds.V
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, te = ds.folds(5, 0)[fold]
    k = L.kof(budget)
    E = SP.region_energy(ds.P[te])
    if policy == "center":
        sel = np.tile(SP.sel_center(k, SP.region_energy(ds.P[tr]).mean(0)), (len(te), 1))
    elif policy == "oracle":
        sel = SP.sel_oracle(k, E)
    elif policy == "random":
        sel = SP.sel_random(k, len(te), np.random.RandomState(0))
    else:
        raise ValueError(policy)
    keep = SP.mask_from_regions(sel)
    coords, coords_all, field_err, hidden_mse = [], [], [], []
    for i in range(0, len(te), bs):
        sl = slice(i, i + bs)
        c = torch.from_numpy(cond_of(xn[te[sl]], keep[sl], x0)).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            smp = sample(net, c, mode, K, nsteps)          # (K,n,1,R,C)
            K_, n_, _, _, _ = smp.shape
            flat = smp.reshape(K_ * n_, 1, R, C)
            tin = torch.cat([flat, torch.ones_like(flat)], 1)
            hm = teacher(tin.float())
        pr = decode(hm.float().cpu().numpy()).reshape(K_, n_, 14, 2)
        coords_all.append(pr)
        coords.append(pr.mean(0))
        gt = xn[te[sl]][:, None]
        sm = smp.float().cpu().numpy()
        msk = (~keep[sl]).astype(np.float32)[:, None]
        hidden_mse.append(float((((sm.mean(0) - gt) ** 2) * msk).sum() / (msk.sum() + 1e-6)))
        field_err.append(float((np.abs(sm.mean(0) - gt) * msk).sum() / (msk.sum() + 1e-6)))
    P = np.concatenate(coords); PA = np.concatenate(coords_all, 1)
    Jte = J[te]; Vte = V[te]
    e = joint_err(P, Jte, Vte)
    sd = PA.std(0).mean(-1)                      # (n,14) 样本离散度
    ae = np.abs(np.linalg.norm(PA.mean(0) - Jte, axis=-1))
    # 后验覆盖：best-of-K（逐样本误差取最小），表征后验是否多峰
    ek = np.stack([joint_err(PA[k], Jte, Vte) for k in range(PA.shape[0])], 0)   # (K,n,14)
    best = float(np.nanmean(ek.min(0)))
    return {"budget": budget, "policy": policy, "K": K, "mode": mode,
            "normerr": round(float(np.nanmean(e)), 5),
            "cell": round(float(np.nanmean(e) * np.hypot(R, C)), 2),
            "hidden_mse": round(float(np.mean(hidden_mse)), 6),
            "hidden_l1": round(float(np.mean(field_err)), 5),
            "uncert_corr": round(float(np.corrcoef(sd.ravel(), np.nan_to_num(ae).ravel())[0, 1]), 3),
            "uncert_mean": round(float(sd.mean()), 4),
            "best_of_K": round(best, 5),
            "best_of_K_gain": round(float(best / np.nanmean(e) - 1), 4)}


def main(a):
    t0 = time.time()
    net, tg, sec = train_completion(a.fold, a.mode, a.steps, a.bs, a.lr, a.seed)
    tea = L.load_pose("plain_f%d_s0" % a.fold)
    out = {"fold": a.fold, "tag": tg, "train_sec": round(sec, 1), "steps": a.steps, "runs": {}}
    for b in [0.05, 0.14, 0.28, 0.50]:
        for K in ([1, a.K] if a.K > 1 else [1]):
            r = run(a.fold, a.mode, b, a.policy, K, a.nsteps, teacher=tea, net=net)
            out["runs"]["b%.2f_K%d" % (b, K)] = r
            print("  b=%.2f K=%d  %.5f (cell %.2f) hidden_l1 %.4f corr %.3f"
                  % (b, K, r["normerr"], r["cell"], r["hidden_l1"], r["uncert_corr"]), flush=True)
    L.jdump(out, "G_%s_f%d.json" % (a.mode, a.fold))
    print(json.dumps(out["runs"], ensure_ascii=False)[:600])
    print("TOTAL %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="flow", choices=["flow", "pt"])
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--K", type=int, default=6)
    p.add_argument("--nsteps", type=int, default=8)
    p.add_argument("--policy", default="center", choices=["center", "oracle", "random"])
    main(p.parse_args())
