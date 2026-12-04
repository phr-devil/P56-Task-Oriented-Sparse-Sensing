# -*- coding: utf-8 -*-
"""R58 | 按理论指引提升偏差：更宽/更深的姿态空间条件流

1/K 律给出：err²(K) = bias² + tr(JΣJᵀ)/K，采样收益在 K≈8 就枯竭，剩余全在 bias。
因此下一步唯一有效的杠杆是**降低偏差**——更强的条件表征与更深的流。
本脚本把 pflow 的上下文通道与耦合层数加宽，其余（目标函数、评测口径）完全不变，
用于隔离"容量/深度"这一项的独立贡献。

对照：pflow（cond=128, 6 层, 0.48M）5% 0.0912 / 100% 0.0739；plain 100% 0.0613
输出 r56_out/PF2_f{fold}.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
from r55_data import R, C, NJ, joint_err  # noqa: E402
from r56_poseflow import PoseFlow, inputs, pose_norm, prep  # noqa: E402

OUTD = L.OUTD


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
    net = PoseFlow(nlayers=a.layers, cond=a.cond).cuda()
    npar = sum(p.numel() for p in net.parameters())
    print("params %.2fM  cond %d  layers %d" % (npar / 1e6, a.cond, a.layers), flush=True)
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
        if it % 500 == 0:
            print("  step %4d nll %.4f  %.0fs" % (it, float(loss), time.time() - t0), flush=True)
    tg = "pflow2_c%d_l%d_f%d_s%d" % (a.cond, a.layers, a.fold, a.seed)
    torch.save(net.state_dict(), os.path.join(OUTD, "%s.pt" % tg))

    out = {"fold": a.fold, "cond": a.cond, "layers": a.layers, "params": int(npar),
           "steps": a.steps, "train_sec": round(time.time() - t0, 1), "budget": {}}
    allv = (V[te] > 0).all(1)
    for b in L.BUDGETS:
        key = "%.2f" % b
        _, _, keep = prep(a.fold, b, "full" if b >= 1.0 else "center")
        inp = inputs(xn[te], keep, x0)
        nlls, preds = [], []
        for i in range(0, len(te), 512):
            sl = slice(i, i + 512)
            xb = torch.from_numpy(inp[sl]).cuda()
            yb = torch.from_numpy(pn[te[sl]]).cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                c = net.ctx(xb)
                n = net.nll(yb, c.float())
                s = net.sample(c.float(), a.K)
            nlls.append(n.float().cpu().numpy())
            s = s.float().cpu().numpy()
            px = s[..., 0::2] * (C / 2) + C / 2
            py = s[..., 1::2] * (R / 2) + R / 2
            preds.append(np.stack([px, py], -1).mean(0))
        nll = np.concatenate(nlls)
        P = np.concatenate(preds)
        e = joint_err(P, J[te], V[te])
        out["budget"][key] = {"nll_all": round(float(nll.mean()), 4),
                              "nll_fullvis": round(float(nll[allv].mean()), 4),
                              "normerr": round(float(np.nanmean(e)), 5),
                              "cell": round(float(np.nanmean(e) * np.hypot(R, C)), 2)}
        print(" b=%s nll %.3f err %.5f" % (key, out["budget"][key]["nll_all"],
                                           out["budget"][key]["normerr"]), flush=True)
    with open(os.path.join(OUTD, "PF2_f%d.json" % a.fold), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved PF2_f%d.json" % a.fold)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--cond", type=int, default=192)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
