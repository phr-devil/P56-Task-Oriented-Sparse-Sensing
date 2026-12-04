# -*- coding: utf-8 -*-
"""R55 | MAE 自监督预训练（He et al. 2022）在 SLP 压力场上，无标签、无受试者信息。"""
import argparse
import json
import os
import time

import numpy as np
import torch

from r55_data import SLP
from r55_models import MAEViT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "_evidence", "r55_out", "mae_pretrain.pt")


def main(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    ds = SLP()
    x = ((ds.x - ds.mu) / ds.sd).astype(np.float32)
    model = MAEViT().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05, betas=(0.9, 0.95))
    nstep = (ds.n // a.bs) * a.epochs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=nstep, pct_start=0.1)
    t0 = time.time()
    step = 0
    for ep in range(a.epochs):
        model.train()
        perm = np.random.permutation(ds.n)
        tot, nb = 0.0, 0
        for i in range(0, ds.n - a.bs + 1, a.bs):
            b = perm[i:i + a.bs]
            xb = torch.from_numpy(x[b]).unsqueeze(1).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.forward_mae(xb, a.mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step < nstep - 1:
                sch.step()
            step += 1
            tot += loss.item()
            nb += 1
        if ep % 20 == 0 or ep == a.epochs - 1:
            print("ep %d mae %.5f %.0fs" % (ep, tot / max(nb, 1), time.time() - t0), flush=True)
    torch.save(model.state_dict(), OUT)
    rec = {"run": "R55_mae_pretrain", "epochs": a.epochs, "bs": a.bs, "mask": a.mask,
           "final_loss": round(tot / max(nb, 1), 6), "sec": round(time.time() - t0, 1), "ckpt": OUT}
    with open(os.path.join(ROOT, "_evidence", "r55_out", "mae_pretrain.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--mask", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
