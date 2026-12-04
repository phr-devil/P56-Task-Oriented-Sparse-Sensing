# -*- coding: utf-8 -*-
"""R62-B | 充分调优的强确定性 CNN 基线（对照组，用于回答"结构是否必要"）

与 JAPI 的差别只在结构：去掉运动链、注意力、MoE、均值姿态先验、异方差 sigma、潜变量，
只留一个残差卷积网络 + 预算条件。容量与训练预算**不低于** JAPI，避免"用弱基线衬托"。

对照口径：
  - 输入完全相同（同一 make_batch：掩码压力图 + 掩码通道）
  - 预算以同一方式条件化（标量 broadcast 到整幅图 + 一层 FiLM）
  - 优化器/调度/L1 目标相同；训练轮数可加大
  - 输出 14x2 坐标，直接回归，无先验、无收缩
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
import r63_japi3 as J3  # noqa: E402
from r55_data import NJ, joint_err  # noqa: E402

DEST = os.path.join(HERE, "r62_out")


class ResBlk(nn.Module):
    """深度可分离残差块：算力低、参数量可控，便于在同等训练预算下做大容量对照。"""

    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, 1, 1, groups=c)
        self.n1 = nn.GroupNorm(8, c)
        self.pw = nn.Conv2d(c, c, 1)
        self.n2 = nn.GroupNorm(8, c)

    def forward(self, x):
        h = self.n1(torch.nn.functional.silu(self.dw(x)))
        h = self.n2(self.pw(h))
        return torch.nn.functional.silu(x + h)


class CNN(nn.Module):
    def __init__(self, w=64, nb=4, qd=1024):
        super().__init__()
        # 两级降采样到 48x21（与 JAPI 的 token 分辨率一致，保证算力可比）
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 5, 2, 2), nn.GroupNorm(8, 32), nn.SiLU(),
                                  nn.Conv2d(32, w, 3, 2, 1), nn.GroupNorm(8, w), nn.SiLU())
        self.blocks = nn.Sequential(*[ResBlk(w) for _ in range(nb)])
        self.down = nn.Sequential(nn.Conv2d(w, w * 2, 3, 2, 1), nn.GroupNorm(8, w * 2),
                                  nn.SiLU())
        self.head = nn.Sequential(nn.Linear(w * 4 + 1, qd), nn.SiLU(),
                                  nn.Linear(qd, qd), nn.SiLU(), nn.Linear(qd, NJ * 2))

    def forward(self, x, bud):
        B = x.shape[0]
        bm = bud[:, None, None, None].expand(B, 1, x.shape[-2], x.shape[-1])
        h = self.stem(torch.cat([x, bm], 1))
        h = self.down(self.blocks(h))
        # 空间均值 + 空间最大值池化（保平均值信息与峰值信息）
        g = torch.cat([h.mean(-1).mean(-1), h.amax(-1).amax(-1)], -1)
        return self.head(torch.cat([g, bud[:, None]], -1)).reshape(B, NJ, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.RandomState(a.seed)
    tag = a.tag or "cnn_f%d_s%d" % (a.fold, a.seed)

    ds = L.Data()
    tr, te = ds.folds(5, 0)[a.fold]
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    dev = torch.device("cpu")
    net = CNN(w=a.width, nb=a.blocks).to(dev)
    npar = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    spe = max(1, len(tr) // a.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr * 3,
                                              total_steps=a.epochs * spe, pct_start=0.25)
    print("[%s] params %.2fM train %d test %d spe %d"
          % (tag, npar / 1e6, len(tr), len(te), spe), flush=True)
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        run = 0.0
        perm = rng.permutation(len(tr))
        for s in range(spe):
            idx = tr[perm[s * a.bs:(s + 1) * a.bs]]
            if len(idx) < 8:
                continue
            bud = float(J3.BUDGETS[rng.randint(len(J3.BUDGETS))])
            pol = "center" if rng.rand() < 0.7 else "random"
            x, rr, gt, vis = J3.make_batch(ds, idx, bud, pol, rng, meanE)
            x, rr, gt, vis = x.to(dev), rr.to(dev), gt.to(dev), vis.to(dev)
            pred = net(x, torch.full((len(idx),), bud, device=dev))
            loss = ((pred - gt).abs() * vis[..., None]).sum() / (2 * vis.sum() + 1e-6)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step(); sch.step()
            run += float(loss)
        print("  ep %2d loss %.4f  %.0fs" % (ep, run / spe, time.time() - t0), flush=True)

    net.eval()
    res = {"tag": tag, "fold": a.fold, "seed": a.seed, "params": int(npar),
           "epochs": a.epochs, "width": a.width, "blocks": a.blocks,
           "sec_train": time.time() - t0, "budgets": {}}
    preds = {}
    for bud in J3.BUDGETS:
        allp = []
        with torch.no_grad():
            for i in range(0, len(te), 256):
                idx = te[i:i + 256]
                x, rr, gt, vis = J3.make_batch(ds, idx, bud, "center", rng, meanE)
                allp.append(net(x.to(dev), torch.full((len(idx),), bud, device=dev)).numpy())
        P_ = np.concatenate(allp).astype(np.float32) * J3.DIAG
        e = float(np.mean(np.nanmean(joint_err(P_, ds.J[te], ds.V[te]), axis=1)))
        kk = max(1, int(round(bud * SP.NRG)))
        res["budgets"]["k%d" % kk] = {"err": e}
        preds["k%d" % kk] = P_
        print("  [%s] k=%-3d err %.5f" % (tag, kk, e), flush=True)
    torch.save(net.state_dict(), os.path.join(DEST, "CNN_%s.pt" % tag))
    with open(os.path.join(DEST, "CNN_%s.json" % tag), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    np.savez_compressed(os.path.join(DEST, "pred_%s.npz" % tag), te=te,
                        **{("p" + k): v for k, v in preds.items()})
    print("saved CNN_%s.json" % tag, flush=True)


if __name__ == "__main__":
    main()
