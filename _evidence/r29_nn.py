# -*- coding: utf-8 -*-
"""R29-C/D：GPU 上的三臂对照（同一信息边界、同一逐帧预算）。

arm
  analytic  : 解析读-仿射-carry（R28 ECTS-J 口径，CPU 实现，作为参照）
  joint_fix : **普通联合学习**：固定 R28 相位调度 + 学习的重建网络（ReLACS 的重建端）
  joint_lrn : **ReLACS 适配**：学习的采样器（policy）+ 学习的重建网络，端到端训练
  voi_fix   : 新机制分配（VoI）+ carry（无学习）

训练只用训练折；测试折逐帧因果推进，策略只看自己的状态与已读值。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import r24_lib as R
import r26_lib as X
import r28_lib as E28
import r29_lib as V

HERE = Path(__file__).resolve().parent
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ 数据
def rec_tensors(ds, keys, device=DEV, maxfr=None):
    """把若干折的帧堆成 (W, nch) 归一化张量与 (W, nreg) 份额。逐记录按其 M 归一。"""
    get = R.get(ds)
    Xs, Ys, rid = [], [], []
    stride = 1
    for k in keys:
        for j, Rt, Xm in get(k):
            W = Rt.shape[1]
            M = Xm.sum(axis=0)
            ok = M > 0
            if ok.sum() < 2:
                continue
            sc = np.maximum(M[ok], 1e-9)
            xs = (Xm[:, ok] / sc).T                      # (W, nch)
            ys = (Rt[:, ok] / M[ok]).T                   # (W, nreg)
            if maxfr and xs.shape[0] > maxfr:
                st = max(1, xs.shape[0] // maxfr)
                xs, ys = xs[::st], ys[::st]
            Xs.append(xs.astype(np.float32))
            Ys.append(ys.astype(np.float32))
    Xa = torch.from_numpy(np.concatenate(Xs)).to(device)
    Ya = torch.from_numpy(np.concatenate(Ys)).to(device)
    return Xa, Ya


# ------------------------------------------------------------------ 网络
class Recon(nn.Module):
    """从稀疏观测 + 上一帧状态恢复份额场。"""

    def __init__(self, nch, nreg, h=384, depth=3):
        super().__init__()
        self.nch, self.nreg = nch, nreg
        d = nch * 2 + nreg * 2
        layers, prev = [], d
        for _ in range(depth):
            layers += [nn.Linear(prev, h), nn.GELU()]
            prev = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(prev, nreg)

    def forward(self, xo, mask, yprev, mprev):
        z = torch.cat([xo * mask, mask, yprev, mprev], dim=-1)
        h = self.body(z)
        return F.softmax(self.head(h) + 1e-8, dim=-1)


class Policy(nn.Module):
    """ReLACS 适配的采样器：对每个 taxel 打分，按预算取 top-B。"""

    def __init__(self, nch, nreg, h=256):
        super().__init__()
        self.nch = nch
        self.net = nn.Sequential(nn.Linear(nreg * 2 + 2, h), nn.GELU(),
                                 nn.Linear(h, h), nn.GELU(),
                                 nn.Linear(h, nch))

    def forward(self, yprev, mprev, frac):
        z = torch.cat([yprev, mprev,
                       torch.full_like(yprev[:, :1], frac),
                       torch.full_like(yprev[:, :1], float(self.nch))], dim=-1)
        return self.net(z)


def topk_mask(logits, B):
    idx = torch.topk(logits, B, dim=-1).indices
    m = torch.zeros_like(logits)
    m.scatter_(1, idx, 1.0)
    return m


# ------------------------------------------------------------------ 训练
def train_net(Xtr, Ytr, nreg, B, steps=600, bs=256, lr=2e-3, kind="fix",
              seed=0, alpha=0.5):
    torch.manual_seed(seed)
    nch = Xtr.shape[1]
    W = Xtr.shape[0]
    recon = Recon(nch, nreg).to(DEV)
    opt = torch.optim.AdamW(recon.parameters(), lr=lr, weight_decay=1e-4)
    pol = Policy(nch, nreg).to(DEV) if kind == "lrn" else None
    if pol is not None:
        optp = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=1e-4)
    for it in range(steps):
        i = torch.randint(0, W, (bs,), device=DEV)
        x = Xtr[i]
        y = Ytr[i]
        yprev = torch.zeros_like(y)
        mprev = torch.zeros_like(y)
        if pol is None:
            m = (torch.rand(bs, nch, device=DEV) < 0.05).float()
        else:
            logits = pol(yprev, mprev, 0.0)
            m = topk_mask(logits, B)
            # REINFORCE：以本批重建损失为负奖励
            logp = torch.log_softmax(logits, dim=-1)
            lp = (logp * m).sum(-1)
        est = (x * m).sum(-1, keepdim=True) / m.mean(-1, keepdim=True).clamp_min(1e-6)
        xo = x * m / est.clamp_min(1e-9)
        yh = recon(xo, m, yprev, mprev)
        l1 = (yh - y).abs().mean()
        # 尾部项：最差 30% 区域的误差
        per = (yh - y).abs()
        k = max(1, int(0.3 * nreg))
        cvar = per.topk(k, dim=-1).values.mean()
        loss = l1 + alpha * cvar
        opt.zero_grad()
        if pol is not None:
            optp.zero_grad()
            loss.backward(retain_graph=True)
            # 策略梯度（无基线时用批次均值作基线）
            adv = (l1 + alpha * cvar).detach()
            pg = (lp * (adv - adv.mean())).mean()
            pg.backward()
            optp.step()
        else:
            loss.backward()
        opt.step()
        if it % 100 == 99:
            pass
    return recon, pol


# ------------------------------------------------------------------ 评估（逐帧因果）
@torch.no_grad()
def run_net(recs, recon, pol, B, nreg, nch, mode="fix", phases=None, depth=None):
    recon.eval()
    Rt_by, Rh_by = {}, {}
    nread, nfr = 0, 0
    for j, Rt, Xm in recs:
        W = Rt.shape[1]
        M = Xm.sum(axis=0)
        ok = M > 0
        if ok.sum() < 2:
            continue
        ch = np.where(ok)[0]
        xs = torch.from_numpy(Xm.T.astype(np.float32)).to(DEV)          # (W, nch_all)
        Rh = np.zeros((nreg, W))
        if mode == "fix":
            seq = []
            for t in range(W):
                ph = phases[t % len(phases)]
                arrs = [a for (_r, a) in ph if len(a)]
                flat = (np.concatenate(arrs).astype(int) if arrs
                        else np.zeros(0, int))
                seq.append(flat[:B])
        yprev = torch.zeros(1, nreg, device=DEV)
        mprev = torch.zeros(1, nreg, device=DEV)
        for t in range(W):
            x = xs[t:t + 1]
            mfull = torch.zeros(1, nch, device=DEV)
            if mode == "fix":
                mfull[0, torch.from_numpy(seq[t]).to(DEV)] = 1.0
            else:
                logits = pol(yprev, mprev, t / max(W - 1, 1))
                mfull = topk_mask(logits, B)
            frac = mfull.mean().clamp_min(1e-6)
            est = (x * mfull).sum(-1, keepdim=True) / frac
            if t == 0:
                sc = est
            else:
                sc = 0.7 * sc + 0.3 * est
            xo = x * mfull / sc.clamp_min(1e-9)
            yh = recon(xo, mfull, yprev, mprev)
            Rh[:, t] = yh[0].cpu().numpy()
            yprev, mprev = yh, torch.zeros_like(yh)
            nread += int(mfull.sum())
        Rt_by[j] = np.asarray(Rt, float)
        Rh_by[j] = Rh
        nfr += W
    out = R.score(Rt_by, Rh_by)
    out["sensel"] = nread / max(1, nfr)
    out.pop("per_region", None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="d1")
    ap.add_argument("--budget", type=int, default=18)
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--arms", default="joint_fix,joint_lrn")
    ap.add_argument("--P", type=int, default=3)
    ap.add_argument("--maxfr", type=int, default=4000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0,
                    help="主种子；逐折种子 = (seed*1000 + 折序号) % 997，进程间可复现")
    args = ap.parse_args()
    t0 = time.time()
    ds, tag = X.load(args.db)
    get = R.get(ds)
    keys = sorted(ds.folds)[: args.folds]
    kpos = {k: i for i, k in enumerate(sorted(ds.folds))}   # 稳定折序号
    B = args.budget
    nch = ds.nch
    res = {}
    for g in keys:
        tr = [k for k in ds.folds if k != g]
        Xtr, Ytr = rec_tensors(ds, tr, maxfr=args.maxfr)
        recs = get(g)
        row = {}
        if "joint_fix" in args.arms:
            pr = V.prep_fold(ds, g, kmax=B, order_kind="ols_cv")
            order = [int(r) for r in np.argsort(-pr["prior_m"])]
            rank = {r: i for i, r in enumerate(order)}
            pol_s, depth = E28.make_sched(ds, pr["banks"], order, args.P, B, "rr",
                                          rank, seed=11, weight=pr["prior_m"])
            recon, _ = train_net(Xtr, Ytr, ds.nreg, B,
                                 steps=args.steps, kind="fix", seed=(args.seed*1000+kpos[g]) % 997)
            ph = [[(r, np.asarray(pr["banks"][min(B, max(1, depth[r]))][0][r],
                                  int)[:depth[r]]) for r in p]
                  for p in pol_s.phases]
            o = run_net(recs, recon, None, B, ds.nreg, nch, mode="fix",
                        phases=ph, depth=pol_s.depth)
            row["joint_fix"] = round(o["M4a"], 5)
            row["_sensel_fix"] = round(o["sensel"], 2)
        if "joint_lrn" in args.arms:
            recon2, pol2 = train_net(Xtr, Ytr, ds.nreg, B, steps=args.steps,
                                     kind="lrn", seed=(args.seed*1000+kpos[g]) % 997)
            o2 = run_net(recs, recon2, pol2, B, ds.nreg, nch, mode="lrn")
            row["joint_lrn"] = round(o2["M4a"], 5)
        res[str(g)] = row
        print(tag, g, row, f"{time.time()-t0:.0f}s", flush=True)
    name = args.out if hasattr(args, "out") else f"R29NN_{tag}_b{B}{args.tag}.json"
    base = json.load(open(HERE / "R28_BASE_PERFOLD.json", encoding="utf-8"))[tag]
    bm = {str(k): min(a, b) for k, a, b in
          zip(base["folds"], base["half2_mean"], base["half2_ucb"])}
    summ = {"db": tag, "budget": B, "steps": args.steps, "perfold": res,
            "device": DEV, "wall_s": round(time.time() - t0, 1)}
    for a in args.arms.split(","):
        v = np.array([res[k][a] for k in res])
        b = np.array([bm[k] for k in res])
        summ[a] = {"mean": round(float(v.mean()), 5),
                   "rel": round(float((v - b).mean() / b.mean()), 4),
                   "win": f"{int((v < b).sum())}/{len(v)}"}
    print(json.dumps({k: v for k, v in summ.items() if k != "perfold"},
                     ensure_ascii=False, indent=1))
    (HERE / name).write_text(json.dumps(summ, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    print("saved", name)


if __name__ == "__main__":
    main()
