# -*- coding: utf-8 -*-
"""R55 | 真实 GPU 训练：压力场 -> 14 关节热图（受试者隔离五折）

用法:
  python r55_train.py --model cnx --fold 0 --seed 0 --epochs 60
  python r55_train.py --model vit --init mae.pt ...
每次运行 = 1 次独立拟合，写入 _runs_r55.jsonl 台账。
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from r55_data import C, NJ, R, SLP, decode, joint_err
from r55_models import MAEViT, ConvNeXtPose

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEDGER = os.path.join(ROOT, "_evidence", "R55_LEDGER.jsonl")
OUTD = os.path.join(ROOT, "_evidence", "r55_out")
os.makedirs(OUTD, exist_ok=True)


def ledger(rec):
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def make_targets(J, V, sigma=3.0):
    """J (n,14,2), V (n,14) -> (n,14,192,84) 高斯热图 (torch)"""
    n = J.shape[0]
    yy, xx = torch.meshgrid(torch.arange(R, dtype=torch.float32), torch.arange(C, dtype=torch.float32), indexing="ij")
    cx = J[:, :, 0][:, :, None, None]
    cy = J[:, :, 1][:, :, None, None]
    d2 = (xx[None, None] - cx) ** 2 + (yy[None, None] - cy) ** 2
    hm = torch.exp(-d2 / (2 * sigma ** 2)) * V[:, :, None, None]
    return hm


def evaluate(model, x, J, V, idx, bs=256, fast=False):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            xb = torch.from_numpy(x[b]).unsqueeze(1).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hm = model(xb)
            h = hm.float().cpu().numpy()
            if fast:
                a = h.reshape(len(b), NJ, -1).argmax(-1)
                preds.append(np.stack([a % C, a // C], -1).astype(np.float32))
            else:
                preds.append(decode(h))
    return np.concatenate(preds)


def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ds = SLP()
    folds = ds.folds(5, args.foldseed)
    tr, te = folds[args.fold]
    # 训练内部再按受试者切验证集（早停），绝不跨受试者
    subs = np.unique(ds.sid[tr])
    rng = np.random.RandomState(args.seed + 7)
    val_subs = set(rng.permutation(subs)[:max(6, len(subs) // 8)].tolist())
    vm = np.array([s in val_subs for s in ds.sid[tr]])
    va, trn = tr[vm], tr[~vm]

    x = (ds.x - ds.mu) / ds.sd
    x0 = float((0.0 - ds.mu) / ds.sd)
    keep = None
    pool = None
    if args.policy == "randmask":
        import r55_sparse as SP
        k = SP.budget_k(args.budget)
        rng0 = np.random.RandomState(args.seed + 5)
        pool = SP.mask_from_regions(SP.sel_random(k, args.pooln, rng0))
        print("randmask budget %.3f k=%d pool=%d masks" % (args.budget, k, len(pool)), flush=True)
    elif args.policy != "full":
        import r55_sparse as SP
        Etr = SP.region_energy(ds.P[tr])
        ctx = {"meanE": Etr.mean(0), "energy": SP.region_energy(ds.P)}
        if args.policy == "fss":
            ctx["sens"] = np.load(args.sens)
        if args.policy == "scout":
            ctx["scout"] = SP.Scout(Etr)
        sel = SP.build(args.policy, args.budget, ds.n, np.random.RandomState(args.seed + 3), ctx)
        keep = SP.mask_from_regions(sel)
        print("policy %s budget %.3f -> %.1f%% sensels" % (args.policy, args.budget, keep.mean() * 100), flush=True)
    model = ConvNeXtPose(dp=0.1, recon=args.auxw > 0) if args.model == "cnx" else MAEViT()
    if args.init and os.path.exists(args.init):
        sd = torch.load(args.init, map_location="cpu")
        miss = model.load_state_dict(sd, strict=False)
        print("init from %s (missing %d)" % (args.init, len(miss.missing_keys)), flush=True)
    model = model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))
    nstep = max(1, len(trn) // args.bs) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=nstep, pct_start=0.1)

    t0 = time.time()
    best, best_state, best_ep = 1e9, None, -1
    for ep in range(args.epochs):
        model.train()
        perm = np.random.permutation(trn)
        tot, nb = 0.0, 0
        for i in range(0, len(perm) - args.bs + 1, args.bs):
            b = perm[i:i + args.bs]
            xb = torch.from_numpy(x[b]).unsqueeze(1).cuda()
            if pool is not None:
                pid = torch.randint(0, len(pool), (len(b),)).numpy()
                kb = torch.from_numpy(pool[pid]).cuda()
                xb = torch.where(kb.unsqueeze(1), xb, torch.tensor(x0, device=xb.device))
            elif keep is not None:
                kb = torch.from_numpy(keep[b]).cuda()
                xb = torch.where(kb.unsqueeze(1), xb, torch.tensor(x0, device=xb.device))
            Jb = torch.from_numpy(ds.J[b])
            Vb = torch.from_numpy(ds.V[b])
            hm = make_targets(Jb, Vb).cuda()
            aux = 0.0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if args.auxw > 0 and pool is not None:
                    out, feat = model(xb, return_feat=True)
                else:
                    out = model(xb)
                loss = F.mse_loss(out.float(), hm)
            if args.auxw > 0 and pool is not None:
                xt = torch.from_numpy(x[b]).unsqueeze(1).cuda()
                rec = model.recon(feat.float())
                rec = F.interpolate(rec, size=(R, C), mode="bilinear", align_corners=False)
                msk = (1.0 - kb.float()).unsqueeze(1)
                aux = ((rec - xt.float()).abs() * msk).sum() / (msk.sum() + 1e-6)
                loss = loss + args.auxw * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < nstep - 1:
                sched.step()
            tot += float(loss.item())
            nb += 1
        # 验证（每 valevery 轮，子集 + argmax，省时）
        if ep % args.valevery == 0 or ep == args.epochs - 1:
            vas = va[:: max(1, len(va) // args.valsub)][: args.valsub]
            vp = evaluate(model, x, ds.J, ds.V, vas, fast=True)
            e = joint_err(vp, ds.J[vas], ds.V[vas])
            vmed = float(np.nanmean(e))
            if vmed < best:
                best, best_ep = vmed, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == args.epochs - 1:
            print("ep %d loss %.5f val_normerr %.5f (best %.5f@%d) %.0fs" %
                  (ep, tot / max(nb, 1), vmed, best, best_ep, time.time() - t0), flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    tp = evaluate(model, x, ds.J, ds.V, te)
    e = joint_err(tp, ds.J[te], ds.V[te])
    per_j = np.nanmean(e, 0)
    rec = {
        "run": "R55_%s_f%d_s%d%s" % (args.model, args.fold, args.seed, args.policy),
        "model": args.model, "fold": args.fold, "seed": args.seed,
        "n_train": int(len(trn)), "n_val": int(len(va)), "n_test": int(len(te)),
        "epochs": args.epochs, "bs": args.bs, "lr": args.lr, "wd": args.wd,
        "best_ep": int(best_ep), "val_normerr": round(float(best), 5),
        "test_normerr": round(float(np.nanmean(e)), 5),
        "test_cell": round(float(np.nanmean(e) * np.sqrt(R ** 2 + C ** 2)), 3),
        "per_joint": [round(float(v), 4) for v in per_j],
        "by_cov": {str(c): round(float(np.nanmean(e[ds.cov[te] == c])), 5) for c in (0, 1, 2)},
        "sec": round(time.time() - t0, 1),
        "gpu": torch.cuda.get_device_name(0),
        "policy": args.policy, "budget": args.budget, "auxw": args.auxw,
    }
    tag = "%s_f%d_s%d%s" % (args.model, args.fold, args.seed,
                             "" if args.policy == "full" else "_%s%02d" % (args.policy, round(args.budget * 72)))
    if args.auxw > 0:
        tag += "_aux%02d" % round(args.auxw * 100)
    torch.save(model.state_dict(), os.path.join(OUTD, "model_%s.pt" % tag))
    np.savez_compressed(os.path.join(OUTD, "pred_%s.npz" % tag), pred=tp, idx=te)
    with open(os.path.join(OUTD, "res_%s.json" % tag), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    ledger({"kind": "fit", "model": args.model, "fold": args.fold, "seed": args.seed,
            "sec": rec["sec"], "normerr": rec["test_normerr"], "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="cnx", choices=["cnx", "vit"])
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--foldseed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--init", default="")
    p.add_argument("--valevery", type=int, default=5)
    p.add_argument("--valsub", type=int, default=600)
    p.add_argument("--policy", default="full", choices=["full", "uniform", "random", "fss", "center", "scout", "dopt", "sal", "randmask"])
    p.add_argument("--budget", type=float, default=0.139)
    p.add_argument("--sens", default="")
    p.add_argument("--pooln", type=int, default=512)
    p.add_argument("--auxw", type=float, default=0.0)
    a = p.parse_args()
    run(a)
