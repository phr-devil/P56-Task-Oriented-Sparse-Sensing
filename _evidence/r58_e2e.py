# -*- coding: utf-8 -*-
"""R58 | 端到端边缘化训练（E2E-M）：直接优化部署目标

两阶段做法（R55C gen-flow）= 先学补全、再用冻结教师解码、最后平均；
其目标函数只管"单样本场像不像真场"，与部署指标（K 样本平均解码误差）不一致。
本脚本把 K 个样本送进冻结教师，经**可微解码**得到关节，直接对
        L_task = ‖(1/K)Σ_k g(x_k) − y‖₁
反传，让补全后验按"解码后一致"来塑形。这不改架构，只改优化目标。

对照：同架构、同预算、同步数的两阶段 gen-flow（r56_gen）。

输出 r56_out/E2E_f{fold}.json + 权重 gen_e2e_f{fold}.pt
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
from r55_data import R, C, decode, joint_err  # noqa: E402
import r56_gen as G  # noqa: E402

OUTD = L.OUTD
DIAG = float(np.hypot(R, C))


def soft_coords(hm, win=5, beta=1.0):
    """hm (n,J,H,W) -> (n,J,2) 可微软解码：argmax 位置（detach）+ 窗口内可微质心。
    与真实 decode（argmax + 阈值质心）结构一致，仅把硬阈值换成 softmax 权重。"""
    n, J, H, W = hm.shape
    r = win // 2
    nJ = n * J
    flat = hm.reshape(nJ, -1)
    am = flat.argmax(-1).detach()
    ay = (am // W).long()
    ax = (am % W).long()
    hp = F.pad(hm.reshape(nJ, 1, H, W), (r, r, r, r), mode="replicate").reshape(nJ, H + 2 * r, W + 2 * r)
    off = torch.arange(0, 2 * r + 1, device=hm.device)
    iy = ay[:, None, None] + off[None, :, None]
    ix = ax[:, None, None] + off[None, None, :]
    iy = iy.expand(nJ, 2 * r + 1, 2 * r + 1)
    ix = ix.expand(nJ, 2 * r + 1, 2 * r + 1)
    w = hp[torch.arange(nJ, device=hm.device)[:, None, None], iy, ix]      # (nJ,K,K)
    w = torch.softmax(w.reshape(nJ, -1) * beta, -1).reshape(nJ, 2 * r + 1, 2 * r + 1)
    d = torch.arange(-r, r + 1, device=hm.device, dtype=hm.dtype)
    dx = (w.sum(2) * d).sum(1)
    dy = (w.sum(1) * d).sum(1)
    cx = ax.to(hm.dtype) + dx
    cy = ay.to(hm.dtype) + dy
    return torch.stack([cx, cy], -1).reshape(n, J, 2)


def train(fold=0, steps=1500, bs=16, lr=2e-3, seed=0, K=4, nsteps=8, lam_task=1.0,
          verbose=True, tag=None):
    torch.manual_seed(seed); np.random.seed(seed)
    ds = L.Data()
    xn, Jp = ds.xn, ds.J
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, te = ds.folds(5, 0)[fold]
    ks = [L.kof(b) for b in L.BUDGETS[:-1]]
    net = L.make_unet(base=16).cuda()
    tea = L.load_pose("plain_f%d_s0" % fold)
    for p in tea.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    rng = np.random.RandomState(seed + 11)
    t0 = time.time()
    for it in range(steps):
        b = tr[rng.randint(0, len(tr), bs)]
        k = ks[rng.randint(len(ks))]
        keep = SP.mask_from_regions(SP.sel_random(k, bs, rng))
        c = torch.from_numpy(G.cond_of(xn[b], keep, x0)).cuda()
        x1 = torch.from_numpy(xn[b][:, None]).cuda()
        # --- (1) 流匹配损失：保持补全后验本身合理（与 r56_gen 一致）---
        x0t = torch.randn_like(x1)
        tt = torch.rand(bs, device=x1.device)
        xt = (1 - tt[:, None, None, None]) * x0t + tt[:, None, None, None] * x1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = net(xt, c, tt)
        l_fm = F.mse_loss(v.float(), x1 - x0t)
        # --- (2) 任务损失：K 个样本经冻结教师解码后取平均，对部署目标反传 ---
        cc = c.repeat(K, 1, 1, 1)
        x = torch.randn(K * bs, 1, R, C, device="cuda")
        dt = 1.0 / nsteps
        for s in range(nsteps):
            t = torch.full((K * bs,), s * dt, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vv = net(x, cc, t)
            x = x + dt * vv.float()
        tin = torch.cat([x, torch.ones_like(x)], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hm = tea(tin)
        pr = soft_coords(hm.float()).reshape(K, bs, 14, 2)
        pm = pr.mean(0)
        gt = torch.from_numpy(Jp[b].astype(np.float32)).cuda()
        l_task = (pm - gt).abs().mean() / DIAG
        loss = l_fm + lam_task * l_task
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step(); sch.step()
        if verbose and it % 300 == 0:
            print("  step %4d fm %.5f task %.5f %.0fs" % (
                it, float(l_fm), float(l_task), time.time() - t0), flush=True)
    tg = tag or ("e2e_f%d_s%d" % (fold, seed))
    torch.save(net.state_dict(), os.path.join(OUTD, "gen_%s.pt" % tg))
    return net, tg, time.time() - t0


@torch.no_grad()
def evaluate(net, fold, budgets, K=6, nsteps=8, bs=32):
    ds = L.Data()
    xn, Jp, V = ds.xn, ds.J, ds.V
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, te = ds.folds(5, 0)[fold]
    tea = L.load_pose("plain_f%d_s0" % fold)
    out = {}
    for b in budgets:
        k = L.kof(b)
        sel = np.tile(SP.sel_center(k, SP.region_energy(ds.P[tr]).mean(0)), (len(te), 1))
        keep = SP.mask_from_regions(sel)
        preds = []
        for i in range(0, len(te), bs):
            sl = slice(i, i + bs)
            c = torch.from_numpy(G.cond_of(xn[te[sl]], keep[sl], x0)).cuda()
            smp = G.sample(net, c, "flow", K, nsteps)
            flat = smp.reshape(K * len(xn[te[sl]]), 1, R, C)
            tin = torch.cat([flat, torch.ones_like(flat)], 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hm = tea(tin.float())
            pr = decode(hm.float().cpu().numpy()).reshape(K, len(xn[te[sl]]), 14, 2)
            preds.append(pr.mean(0))
        P = np.concatenate(preds).astype(np.float64)
        e = joint_err(P, Jp[te], V[te])
        out[str(b)] = {"normerr": round(float(np.nanmean(e)), 5),
                       "cell": round(float(np.nanmean(e) * DIAG), 2)}
        print("  b=%.2f K=%d  %.5f" % (b, K, out[str(b)]["normerr"]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--nsteps", type=int, default=8)
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    net, tg, sec = train(a.fold, a.steps, a.bs, K=a.K, lam_task=a.lam, nsteps=a.nsteps,
                         tag="e2e_f%d" % a.fold)
    res = {"fold": a.fold, "steps": a.steps, "K_train": a.K, "lam_task": a.lam,
           "sec": round(sec, 1), "tag": tg, "nsteps_train": a.nsteps, "bs": a.bs}
    if a.eval:
        # 关键对照：训练时已把边缘化目标内化 ⇒ 推理端 K=1 应接近 K=6
        res["eval_K1"] = evaluate(net, a.fold, [0.05, 0.14, 0.28, 0.50], K=1)
        res["eval_K6"] = evaluate(net, a.fold, [0.05, 0.14, 0.28, 0.50], K=6)
    with open(os.path.join(OUTD, "E2E_f%d.json" % a.fold), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "eval"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
