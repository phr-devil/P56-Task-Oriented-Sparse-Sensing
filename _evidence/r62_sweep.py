# -*- coding: utf-8 -*-
"""R62 | 批量训练调度：五折 x 多种子 主结果 + 消融 + sigma 标定的 OOF 内层

设计要点：
 - 固定线程数，按 --par 并发，避免把机器打满（每 job --threads 4~6）
 - 每个 job 一条独立日志 r62_out/log_<tag>.txt，失败不阻塞其它 job
 - 已存在的 JAPI3_<tag>.json 跳过（断点续跑）
 - 只负责训练，不做统计；统计交给 r62_fold5.py / r62_cmp.py / r62_theory.py / r62_calib.py
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
PY = sys.executable


def job_tag(kind, fold, seed, ablate="ionly", refine=1, rgrid=3, inner=-1):
    if kind == "main":
        return "m_f%ds%d" % (fold, seed)
    if kind == "abl":
        return "a_%s" % ablate if ablate != "ionly" else "a_ionly"
    if kind == "grid":
        return "g_rg%d" % rgrid
    if kind == "oof":
        return "in%d" % inner
    return "x"


def build(args):
    jobs = []
    if args.mode in ("main", "all"):
        for f, s in itertools.product(args.folds, args.seeds):
            jobs.append(dict(tag=job_tag("main", f, s), fold=f, seed=s, ablate="ionly",
                             refine=args.refine, rgrid=3, inner=-1))
    if args.mode in ("abl", "all"):
        for ab in args.ablate_list:
            if ab == "ionly":
                continue          # 与 main 的 fold0/seed0 完全等价，直接复用 m_f0s0
            jobs.append(dict(tag="a_%s" % ab, fold=args.abl_fold, seed=0, ablate=ab,
                             refine=args.refine, rgrid=3, inner=-1))
    if args.mode in ("grid", "all"):
        for rg in args.grids:
            if rg == 3:
                continue
            jobs.append(dict(tag="g_rg%d" % rg, fold=args.abl_fold, seed=0, ablate="ionly",
                             refine=1, rgrid=rg, inner=-1))
    if args.mode in ("oof", "all"):
        for i in range(args.inner_k):
            jobs.append(dict(tag="in%d" % i, fold=args.oof_fold, seed=0, ablate="ionly",
                             refine=args.refine, rgrid=3, inner=i))
    return jobs


def run_one(j, args):
    out = os.path.join(DEST, "JAPI3_%s.json" % j["tag"])
    if os.path.exists(out) and not args.force:
        return (j["tag"], "skip", 0.0)
    cmd = [PY, os.path.join(HERE, "r63_japi3.py"),
           "--fold", str(j["fold"]), "--seed", str(j["seed"]),
           "--epochs", str(args.epochs), "--threads", str(args.threads),
           "--bs", str(args.bs), "--ablate", j["ablate"],
           "--refine", str(j["refine"]), "--rgrid", str(j["rgrid"]),
           "--tag", j["tag"]]
    if j["inner"] >= 0:
        cmd += ["--inner", str(j["inner"]), "--inner-k", str(args.inner_k)]
    t0 = time.time()
    with open(os.path.join(DEST, "log_%s.txt" % j["tag"]), "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, cwd=HERE, stdout=lf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    return (j["tag"], "ok" if p.returncode == 0 else "fail(%d)" % p.returncode, dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["main", "abl", "grid", "oof", "all"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--par", type=int, default=5)
    ap.add_argument("--refine", type=int, default=1)
    ap.add_argument("--abl-fold", type=int, default=0, dest="abl_fold")
    ap.add_argument("--ablate-list", default="plain,none,nochain,noattn,moe,donly,nolam,noprior")
    ap.add_argument("--grids", default="5")
    ap.add_argument("--oof-fold", type=int, default=0, dest="oof_fold")
    ap.add_argument("--inner-k", type=int, default=4, dest="inner_k")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.folds = [int(x) for x in args.folds.split(",") if x != ""]
    args.seeds = [int(x) for x in args.seeds.split(",") if x != ""]
    args.ablate_list = [x for x in args.ablate_list.split(",") if x]
    args.grids = [int(x) for x in args.grids.split(",") if x != ""]

    jobs = build(args)
    print("jobs %d, par %d, threads %d, epochs %d" % (len(jobs), args.par, args.threads, args.epochs),
          flush=True)
    os.makedirs(DEST, exist_ok=True)
    rec = []
    with ThreadPoolExecutor(max_workers=args.par) as ex:
        futs = {ex.submit(run_one, j, args): j for j in jobs}
        for fu in as_completed(futs):
            j = futs[fu]
            try:
                tag, st, dt = fu.result()
            except Exception as e:                      # 单 job 崩溃不影响其它
                tag, st, dt = j["tag"], "exc:%s" % type(e).__name__, 0.0
            rec.append({"tag": tag, "status": st, "sec": round(dt, 1), **j})
            print("  %-12s %-8s %6.0fs" % (tag, st, dt), flush=True)
    with open(os.path.join(DEST, "SWEEP_%s.json" % args.mode), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, ensure_ascii=False)
    ok = sum(1 for r in rec if r["status"] == "ok")
    print("done ok=%d/%d" % (ok, len(rec)), flush=True)


if __name__ == "__main__":
    main()
