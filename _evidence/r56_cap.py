# -*- coding: utf-8 -*-
"""R55C | 分母效度检验 + 容量归因

三分分解的全部解释都压在两个参照上：
  R_full^indep = 0.0613（独立全读出，当作"信息够就能做到"的地板）
  R_full^mask  = 0.0836（掩码不变模型的全读出，ρ 的来源）
如果 0.0613 只是"训练不足/容量不足"的产物，那么 ρ 就被高估了（把优化差距算成表征代价）。
本脚本用两种独立的加码来检验：
  cap: 加宽加深（w=1.5）→ 测容量
  ep : 同一架构多训一倍（ep=48）→ 测优化
同时对 mask 加宽，检验"14–50% 下瓶颈是模型能力"这一诊断：
  若加宽后 center 与 oracle 的差距拉大（而不只是整体变好），说明能力上去后选点才开始有用。
"""
import argparse
import json
import time

import numpy as np

import r56_lib as L

CFG = [
    ("plain_w15", dict(arch="plain", w=1.5, dep=1.0, epochs=24)),
    ("plain_ep48", dict(arch="plain", w=1.0, dep=1.0, epochs=48)),
    ("mask_w15", dict(arch="mask", w=1.5, dep=1.0, epochs=24)),
]


def run(name, cfg, folds):
    res = {"name": name, "cfg": cfg, "folds": {}}
    for f in folds:
        t0 = time.time()
        m, tg, sec = L.train_pose(fold=f, arch=cfg["arch"], epochs=cfg["epochs"],
                                  seed=0, w=cfg["w"], dep=cfg["dep"],
                                  tag="%s_f%d_s0" % (name, f))
        np_ = int(sum(p.numel() for p in m.parameters()))
        e_full, cell_full, _ = L.eval_budget(m, f, 1.0)
        row = {"sec": round(sec, 1), "nparams": np_,
               "full": {"err": round(e_full, 5), "cell": round(cell_full, 2)}, "grid": {}}
        for b in L.BUDGETS[:-1]:
            for pol in ("center", "oracle"):
                e, cell, _ = L.eval_budget(m, f, b, pol)
                row["grid"]["%.2f|%s" % (b, pol)] = {"err": round(e, 5), "cell": round(cell, 2)}
        res["folds"]["%d" % f] = row
        print("[%s f%d] full %.5f (%d params, %.0fs)  %s" % (
            name, f, e_full, np_, sec,
            "  ".join("%s %.5f" % (k, v["err"]) for k, v in row["grid"].items())), flush=True)
        del m
        import torch
        torch.cuda.empty_cache()
        L.jdump(res, "CAP_%s_f%d.json" % (name, f))
    mean_full = float(np.mean([v["full"]["err"] for v in res["folds"].values()]))
    res["mean_full"] = round(mean_full, 5)
    L.jdump(res, "CAP_%s.json" % name)
    return res


def main(a):
    names = [c[0] for c in CFG] if a.which == "all" else a.which.split(",")
    folds = [int(x) for x in a.folds.split(",")]
    for name, cfg in CFG:
        if name not in names:
            continue
        r = run(name, cfg, folds)
        print("== %s mean_full %.5f" % (name, r["mean_full"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--which", default="all")
    p.add_argument("--folds", default="0,1")
    main(p.parse_args())
