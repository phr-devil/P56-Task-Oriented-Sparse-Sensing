# -*- coding: utf-8 -*-
"""R55C | 训练入口：plain（独立全读出参照）/ mask（多预算掩码不变）/ distill（密集教师-稀疏学生）"""
import argparse
import json
import os
import time

import numpy as np

import r56_lib as L


def main(a):
    t0 = time.time()
    if a.arch == "distill":
        tea = L.load_pose("plain_f%d_s0" % a.fold)
        m, tg, sec = L.train_pose(a.fold, "mask", a.epochs, a.bs, a.lr, a.seed,
                                  teacher=tea, lam=a.lam,
                                  tag="distill_f%d_s%d" % (a.fold, a.seed))
    else:
        m, tg, sec = L.train_pose(a.fold, a.arch, a.epochs, a.bs, a.lr, a.seed)
    res = {"arch": a.arch, "fold": a.fold, "tag": tg, "sec": round(sec, 1),
           "epochs": a.epochs, "lam": a.lam, "nparams": int(sum(p.numel() for p in m.parameters()))}
    # 全读出（该折模型自身）
    e, cell, n = L.eval_budget(m, a.fold, 1.0)
    res["full_input"] = {"normerr": round(e, 5), "cell": round(cell, 2), "n": n}
    # 预算扫描（center 策略，确定性）
    res["budget"] = {}
    for b in L.BUDGETS[:-1]:
        e, cell, n = L.eval_budget(m, a.fold, b, "center")
        res["budget"]["%.2f" % b] = {"normerr": round(e, 5), "cell": round(cell, 2)}
    L.jdump(res, "T_%s_f%d.json" % (a.arch, a.fold))
    print(json.dumps(res, ensure_ascii=False))
    print("TOTAL %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="mask", choices=["plain", "mask", "distill", "mix", "phys"])
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lam", type=float, default=0.5)
    main(p.parse_args())
