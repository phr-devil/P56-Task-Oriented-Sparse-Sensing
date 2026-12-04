# -*- coding: utf-8 -*-
"""R60-A1 | HTB: 热图 + 可微任务损失 + 骨长约束

R56/R58 的事实：`mask` 族（掩码训练、仅热图 MSE）全读出 0.08362，比 `plain`
（全读出专用）0.06126 差 0.0224，这一项"表征代价"占 5% 读出家总差距的 50%。
`mix`（40% 全读出 + 60% 随机掩码）把全读出拉到 0.0724、5% 拉到 0.1020，
说明其中一部分是训练分布问题，不是容量问题（容量对照 w=1.5 反而更差）。

本实验在 `mix` 之上加两项**任务导向**信号，逐一隔离：
  hm          : 仅热图 MSE（= mix 的重现基线）
  hm_task     : + 可微软解码坐标的掩码 L2（优化目标直接对准任务量）
  hm_task_bone: + 骨长一致性（SLP 躯干段骨长 CV 仅 0.09，是可信软约束）

骨长先验由训练折统计（中位数 + IQR 尺度），不用测试折信息；
颈-肩两段 CV>0.4 不约束（2D 投影下肩部旋转使该"骨长"无意义）。
"""
import argparse
import contextlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
import r60_core as K  # noqa: E402
from r55_data import C, NJ, R  # noqa: E402

DIAG = float(np.hypot(R, C))


def _dev():
    return torch.device("cpu" if os.environ.get("R60_DEV") == "cpu"
                        else ("cuda" if torch.cuda.is_available() else "cpu"))


def heat_target(J, V, sigma=3.0):
    d = _dev()
    yy, xx = torch.meshgrid(torch.arange(R, dtype=torch.float32, device=d),
                            torch.arange(C, dtype=torch.float32, device=d),
                            indexing="ij")
    p = torch.as_tensor(J, device=d, dtype=torch.float32)[:, :, None, None]
    d2 = (xx[None, None] - p[..., 0]) ** 2 + (yy[None, None] - p[..., 1]) ** 2
    v = torch.as_tensor(V, device=d, dtype=torch.float32)[:, :, None, None]
    return (torch.exp(-d2 / (2 * sigma ** 2)) * (v > 0).float()).float()


def train(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = str(_dev())
    ac = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if dev == "cuda" \
        else contextlib.nullcontext
    ds, tr, te, x0 = K.prep_fold(a.fold)
    xn, J, V = ds.xn, ds.J, ds.V
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    Lp, sp, cv = K.bone_prior(J, V, tr)
    use_bones = [i for i in range(len(K.BONES)) if cv[i] <= a.cv_max]
    pn = torch.as_tensor(J, device=dev, dtype=torch.float32)

    model = L.make_pose().to(dev)
    print("[%s f%d] params %.2fM variant %s bones %d/%d"
          % (a.tag, a.fold, K.nparams(model) / 1e6, a.variant, len(use_bones),
             len(K.BONES)), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    nstep = max(1, len(tr) // a.bs) * a.epochs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=nstep,
                                              pct_start=0.15)
    ks = [L.kof(b) for b in L.BUDGETS[:-1]] + [SP.NRG]
    rng = np.random.RandomState(a.seed + 7)
    ck = os.path.join(a.out, "ck.pt")
    start_ep = 0
    if a.resume and os.path.exists(ck):
        st = torch.load(ck, map_location=dev)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sch.load_state_dict(st["sch"])
        start_ep = st["ep"] + 1
        print("[%s] resumed at ep %d" % (a.tag, start_ep), flush=True)

    t0 = time.time()
    for ep in range(start_ep, a.epochs):
        perm = rng.permutation(tr)
        agg = {"hm": 0.0, "task": 0.0, "bone": 0.0, "n": 0}
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            if a.smoke and i // a.bs >= 8:
                break
            b = perm[i:i + a.bs]
            if rng.rand() < a.pfull:
                keep = None
            else:
                k = ks[rng.randint(len(ks) - 1)]
                keep = SP.mask_from_regions(SP.sel_random(k, len(b), rng))
            inp = K.make_input(xn[b], keep, x0)
            xb = torch.from_numpy(inp).to(dev, non_blocking=True)
            hm_t = heat_target(J[b], V[b])
            with ac():
                hm = model(xb)
            hmf = hm.float()
            l_hm = F.mse_loss(hmf, hm_t)
            loss = l_hm
            l_task = torch.zeros((), device=dev)
            l_bone = torch.zeros((), device=dev)
            if a.variant in ("hm_task", "hm_task_bone"):
                pred = K.soft_coords(hmf, win=a.win, beta=a.beta)
                vb = torch.as_tensor(V[b], device=dev) > 0
                l_task = K.task_loss(pred / DIAG, pn[b] / DIAG, vb.float())
                loss = loss + a.lam_task * l_task
                if a.variant == "hm_task_bone":
                    l_bone = K.bone_loss(pred / DIAG, Lp / DIAG, sp / DIAG,
                                         vis=vb, bones=use_bones).clamp(max=a.bone_clamp)
                    loss = loss + a.lam_bone * l_bone
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sch.step()
            agg["hm"] += float(l_hm)
            agg["task"] += float(l_task)
            agg["bone"] += float(l_bone)
            agg["n"] += 1
        if ep % 4 == 0 or ep == a.epochs - 1:
            n = max(1, agg["n"])
            print("  ep %2d hm %.6f task %.6f bone %.4f  %.0fs"
                  % (ep, agg["hm"] / n, agg["task"] / n, agg["bone"] / n,
                     time.time() - t0), flush=True)
        tmp = ck + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sch": sch.state_dict(), "ep": ep}, tmp)
        os.replace(tmp, ck)

    model.eval()
    lim = 288 if a.smoke else None
    res = {"tag": a.tag, "fold": a.fold, "algo": "HTB", "variant": a.variant,
           "seed": a.seed, "params": K.nparams(model), "cfg": vars(a).copy(),
           "bones_used": [K.BONE_NAMES[i] for i in use_bones],
           "bone_cv": [round(float(x), 3) for x in cv],
           "train_sec": round(time.time() - t0, 1), "budget": {}}
    for b in L.BUDGETS:
        k = L.kof(b)
        if b >= 1.0:
            e, n = K.eval_heatmap(model, a.fold, SP.NRG, "full", meanE=meanE, limit=lim)
            res["budget"]["1.00"] = {"normerr": round(e, 5), "n": n}
            print("  b=1.00 normerr %.5f" % e, flush=True)
            continue
        for pol in ("center", "oracle"):
            e, n = K.eval_heatmap(model, a.fold, k, pol, meanE=meanE, limit=lim)
            res["budget"]["%.2f|%s" % (b, pol)] = {"normerr": round(e, 5), "n": n}
        print("  b=%.2f center %.5f oracle %.5f"
              % (b, res["budget"]["%.2f|center" % b]["normerr"],
                 res["budget"]["%.2f|oracle" % b]["normerr"]), flush=True)
    K.atomic_json(res, os.path.join(a.out, "result.json"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="hm_task_bone",
                    choices=["hm", "hm_task", "hm_task_bone"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pfull", type=float, default=0.4)
    ap.add_argument("--lam_task", type=float, default=1.0)
    ap.add_argument("--lam_bone", type=float, default=0.05)
    ap.add_argument("--bone_clamp", type=float, default=6.0)
    ap.add_argument("--cv_max", type=float, default=0.22)
    ap.add_argument("--win", type=int, default=5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--wait", type=int, default=3600)
    a = ap.parse_args()
    a.tag = a.tag or ("%s_f%d_s%d" % (a.variant, a.fold, a.seed))
    a.out = K.run_dir(a.tag + ("_smoke" if a.smoke else ""))
    if os.environ.get("R60_DEV") != "cpu" and torch.cuda.is_available() \
            and not K.wait_gpu(5000, a.wait):
        print("[skip] gpu not available", flush=True)
        return
    with K.TaskLock(a.tag):
        r = train(a)
    print(json.dumps({k: v for k, v in r["budget"].items()
                      if "center" in k or k == "1.00"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
