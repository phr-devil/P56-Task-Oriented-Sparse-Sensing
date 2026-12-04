# -*- coding: utf-8 -*-
"""R58 | MoF：姿态空间的混合条件归一化流（直接检验"后验多峰"假设）

单一 RealNVP 只能表达单峰后验。若真实后验多峰，则：
  - 精确似然会因"把概率质量摊在两峰之间"而变差（NLL 高）
  - 后验均值会落在两峰之间（L2 误差大）
本实现用 M 个耦合流 + 混合权重，NLL 精确可算（logsumexp），
可直接读出每帧后验的峰结构（max π、成分间距离），从而**测量多峰程度**而非假设它。

对照：pflow（单流，0.48M，5% 0.0912）、mask（10.85M 判别式，5% 0.1056）
输出 r56_out/MOF_f{fold}.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
from r55_data import R, C, NJ, joint_err  # noqa: E402
from r56_poseflow import Coupling, Ctx, inputs, pose_norm, prep  # noqa: E402

OUTD = L.OUTD
D = 2 * NJ


class Body(nn.Module):
    def __init__(self, nlayers, cond):
        super().__init__()
        self.layers = nn.ModuleList([Coupling(D, cond, flip=(i % 2 == 1)) for i in range(nlayers)])

    def fwd(self, x, c):
        ldj = 0.0
        for l in self.layers:
            x, d = l(x, c)
            ldj = ldj + d
        return x, ldj

    def nll(self, x, c):
        z, ldj = self.fwd(x, c)
        return -(-0.5 * (z ** 2).sum(1) - 0.5 * D * np.log(2 * np.pi) + ldj)

    def inverse(self, y, c):
        for l in reversed(self.layers):
            y = l.inverse(y, c)
        return y


class MoF(nn.Module):
    def __init__(self, M=4, nlayers=4, cond=128):
        super().__init__()
        self.M = M
        self.ctx = Ctx(dim=cond)
        self.head = nn.Linear(cond, M)
        self.bodies = nn.ModuleList([Body(nlayers, cond) for _ in range(M)])

    def logpi(self, c):
        return F.log_softmax(self.head(c), -1)

    def nll(self, x, c):
        lp = torch.stack([-b.nll(x, c) for b in self.bodies], 0)      # (M,n)
        return -torch.logsumexp(self.logpi(c).t() + lp, dim=0)

    def sample_components(self, c, K=8):
        """返回 (M,K,n,D)"""
        n = c.shape[0]
        out = []
        for b in self.bodies:
            z = torch.randn(K * n, D, device=c.device)
            y = b.inverse(z, c.repeat(K, 1))
            out.append(y.reshape(K, n, D))
        return torch.stack(out, 0)


def to_px(s):
    px = s[..., 0::2] * (C / 2) + C / 2
    py = s[..., 1::2] * (R / 2) + R / 2
    return torch.stack([px, py], -1)


def main(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    ds = L.Data(); xn = ds.xn; J = ds.J; V = ds.V
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, te, _ = prep(a.fold, 1.0, "full")
    keep_ok = (V > 0)
    Jtr = J[tr].copy()
    mean_j = np.stack([Jtr[keep_ok[tr][:, j], j].mean(0) if keep_ok[tr][:, j].any()
                       else Jtr[:, j].mean(0) for j in range(NJ)])
    Jimp = J.copy()
    for j in range(NJ):
        bad = ~keep_ok[:, j]
        Jimp[bad, j] = mean_j[j]
    pn = pose_norm(Jimp).astype(np.float32)

    ks = [L.kof(b) for b in L.BUDGETS[:-1]] + [SP.NRG]
    net = MoF(M=a.M, nlayers=a.layers).cuda()
    npar = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=a.steps, pct_start=0.1)
    rng = np.random.RandomState(a.seed + 3)
    t0 = time.time()
    for it in range(a.steps):
        b = tr[rng.randint(0, len(tr), a.bs)]
        k = ks[rng.randint(len(ks))]
        keep = None if k >= SP.NRG else SP.mask_from_regions(SP.sel_random(k, len(b), rng))
        xb = torch.from_numpy(inputs(xn[b], keep, x0)).cuda()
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
    torch.save(net.state_dict(), os.path.join(OUTD, "mof_M%d_f%d_s%d.pt" % (a.M, a.fold, a.seed)))

    out = {"fold": a.fold, "M": a.M, "layers": a.layers, "params": int(npar),
           "steps": a.steps, "train_sec": round(time.time() - t0, 1), "budget": {}}
    allv = (V[te] > 0).all(1)
    for b in L.BUDGETS:
        key = "%.2f" % b
        _, _, keep = prep(a.fold, b, "full" if b >= 1.0 else "center")
        inp = inputs(xn[te], keep, x0)
        nlls, means, sds, pis, cdist = [], [], [], [], []
        for i in range(0, len(te), 256):
            sl = slice(i, i + 256)
            xb = torch.from_numpy(inp[sl]).cuda()
            yb = torch.from_numpy(pn[te[sl]]).cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                c = net.ctx(xb)
                n = net.nll(yb, c.float())
                s = net.sample_components(c.float(), a.K)              # (M,K,n,D)
                lp = net.logpi(c.float()).exp()                        # (n,M)
            nlls.append(n.float().cpu().numpy())
            s = s.float().cpu().numpy()                                 # (M,K,n,D)
            px = to_px(torch.from_numpy(s)).numpy()                     # (M,K,n,14,2)
            w = lp.cpu().numpy().T[:, None, :, None, None]                # (M,1,n,1,1)
            means.append((px * w).sum(0).mean(0))                        # (n,14,2)
            # 成分间距离（衡量多峰分离度）
            cm = px.mean(1)                                              # (M,n,14,2)
            dd = np.linalg.norm(cm[:, None] - cm[None], axis=-1).mean(-1)  # (M,M,n)
            iu = np.triu_indices(a.M, 1)
            cdist.append(dd[iu].mean(0))
            pis.append(lp.cpu().numpy().max(1))
            sds.append(px.std(0).mean(-1).mean(0))
        nll = np.concatenate(nlls)
        P = np.concatenate(means)
        e = joint_err(P, J[te], V[te])
        out["budget"][key] = {
            "nll_all": round(float(nll.mean()), 4),
            "nll_fullvis": round(float(nll[allv].mean()), 4),
            "normerr": round(float(np.nanmean(e)), 5),
            "cell": round(float(np.nanmean(e) * np.hypot(R, C)), 2),
            "max_pi_mean": round(float(np.concatenate(pis).mean()), 3),
            "comp_dist_px_mean": round(float(np.concatenate(cdist).mean()), 3),
            "n_eff_comp": round(float(np.mean(1.0 / np.maximum(np.concatenate(pis) ** 2, 1e-9))), 3)}
        print(" b=%s nll %.3f err %.5f maxpi %.3f cdist %.2f" % (
            key, out["budget"][key]["nll_all"], out["budget"][key]["normerr"],
            out["budget"][key]["max_pi_mean"], out["budget"][key]["comp_dist_px_mean"]), flush=True)
    with open(os.path.join(OUTD, "MOF_f%d.json" % a.fold), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "budget"}, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--M", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
