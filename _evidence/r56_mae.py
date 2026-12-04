# -*- coding: utf-8 -*-
"""R55C | 自监督压力预训练能否压缩表征代价 ρ

动机：三分分解里 ρ = R_full^mask − R_full^indep = 0.0224，占 5%→50% 差距的 50%–89%。
它是"为了应对缺失而改架构"的代价，与读多少无关。那么问题变成：
**能否用无标签的压力数据预训练出一个"对缺失稳健"的表征，把这个常数降下来？**

做法（不改下游任何超参，只改初始化）：
1. 掩码自编码预训练：只用训练折的压力场，随机区域掩码（k∈{4,10,20,36}/72），
   重建被掩区域的压力。目标函数只在**未读**区域计算（MAE 式）。
2. 丢弃重建头，把主干权重灌进下游掩码不变模型，再按原协议微调 24 轮。
3. 与从头训练的 mask 逐折对比。

注意：本实验是**对 §8「重建目标有害」的反向检验**——如果预训练有益，
说明问题不在"重建"本身，而在"把重建当任务损失"；如果无益，则进一步支持该结论。
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import r55_sparse as SP
import r56_lib as L
from r55_data import C, R
from r55_models import ConvNeXtPose


class Recon(nn.Module):
    def __init__(self, nch=2):
        super().__init__()
        m = ConvNeXtPose(dp=0.1, recon=True)
        m.stem = nn.Sequential(nn.Conv2d(nch, 64, 4, stride=4), nn.GroupNorm(1, 64))
        self.m = m

    def forward(self, x):
        m = self.m
        h = m.stem(x)
        for b in m.blocks:
            if isinstance(b[0], nn.LayerNorm):
                h = b[0](h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                h = b[1](h)
            else:
                h = b(h)
        f = m.norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        r = m.recon(f)
        r = F.interpolate(r, size=(R, C), mode="bilinear", align_corners=False)
        return r, f


def pretrain(fold, epochs, bs, lr, seed, masked_only=True, verbose=True):
    torch.manual_seed(seed); np.random.seed(seed)
    ds = L.Data()
    xn = ds.xn
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, _ = ds.folds(5, 0)[fold]
    ks = [L.kof(b) for b in L.BUDGETS if b < 1.0]
    net = Recon().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    nstep = max(1, len(tr) // bs) * epochs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=nstep, pct_start=0.15)
    rng = np.random.RandomState(seed + 11)
    t0 = time.time()
    for ep in range(epochs):
        perm = rng.permutation(tr)
        tot, nb = 0.0, 0
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i:i + bs]
            k = ks[rng.randint(len(ks))]
            keep = SP.mask_from_regions(SP.sel_random(k, len(b), rng))
            inp = torch.from_numpy(L.apply_keep(xn[b], keep, x0)).cuda()
            tgt = torch.from_numpy(xn[b][:, None]).cuda()
            km = torch.from_numpy(keep.astype(np.float32)[:, None]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rec, _ = net(inp)
                err = (rec.float() - tgt.float()) ** 2
                w = (1.0 - km) if masked_only else torch.ones_like(km)
                loss = (err * w).sum() / w.sum().clamp(min=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step(); sch.step()
            tot += float(loss.item()); nb += 1
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print("  pre ep %2d loss %.5f  %.0fs" % (ep, tot / max(1, nb), time.time() - t0),
                  flush=True)
    sd = net.m.state_dict()
    torch.save(sd, "%s/pose_maepre_f%d_s%d.pt" % (L.OUTD, fold, seed))
    return sd, time.time() - t0


def main(a):
    res = {"fold": a.fold, "pre_epochs": a.pre_epochs, "ft_epochs": a.ft_epochs,
           "masked_only": not a.full_recon}
    for f in [int(x) for x in a.folds.split(",")]:
        res["fold"] = f
        sd, psec = pretrain(f, a.pre_epochs, a.bs, a.lr, a.seed, masked_only=not a.full_recon)
        m, tg, fsec = L.train_pose(fold=f, arch="mask", epochs=a.ft_epochs, bs=a.bs, lr=a.lr,
                                   seed=a.seed, init=sd,
                                   tag="mae_f%d_s%d" % (f, a.seed))
        e_full, cell, _ = L.eval_budget(m, f, 1.0)
        row = {"pre_sec": round(psec, 1), "ft_sec": round(fsec, 1), "tag": tg,
               "full": {"err": round(e_full, 5), "cell": round(cell, 2)}, "grid": {}}
        for b in L.BUDGETS[:-1]:
            for pol in ("center", "oracle"):
                e, cell, _ = L.eval_budget(m, f, b, pol)
                row["grid"]["%.2f|%s" % (b, pol)] = {"err": round(e, 5), "cell": round(cell, 2)}
        res["f%d" % f] = row
        print("[mae f%d] pre %.0fs ft %.0fs  full %.5f  %s" % (
            f, psec, fsec, e_full,
            "  ".join("%s %.5f" % (k, v["err"]) for k, v in row["grid"].items())), flush=True)
        L.jdump(res, "MAE_f%d.json" % f)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folds", default="0")
    p.add_argument("--pre_epochs", type=int, default=20)
    p.add_argument("--ft_epochs", type=int, default=24)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--full_recon", action="store_true")
    main(p.parse_args())
