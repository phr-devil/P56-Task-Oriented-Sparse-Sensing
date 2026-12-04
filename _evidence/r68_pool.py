# -*- coding: utf-8 -*-
r"""R68-A · 名义等价类与扰动响应

问题：R67 证明 k≥4 的序列身份在标称精度上不可辨识（Δ<0.25 px）。
     若这些"统计上同一个布局"在**扰动下**表现不同，则可靠性维度上仍有真实的优化空间。

做法（每折）：
  1) 宇宙 U = 8 条基线序列前 12 位 ∪ energy 前 12（数据驱动，不含新搜索）。
  2) 候选池 P = 8 条基线前缀 ∪ {最优布局的 1-swap（每位置换 U 中任一区）} ∪ {40 个随机 2-swap}。
  3) 标称 2000 帧评估 → 取 τ=0.25 px 内为**等价类** E。
  4) 对 E 成员评估 5 种空间偏移 + 2 档噪声；对选中的少数布局再评估单点失效。

产物：r62_out/POOL68_f{F}.json；逐帧误差缓存 P68_f{F}.npz。
"""
import argparse
import itertools
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r68_lib as B               # noqa: E402
import r65_layout as LY           # noqa: E402

DEST = B.DEST
NR, NC = B.NR, B.NC
SHIFTS = [(1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (0, 2)]
NOISES = [0.2, 0.4]


def neighbours(S):
    out = set()
    for r in S:
        i, j = divmod(int(r), NC)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            i2, j2 = i + di, j + dj
            if 0 <= i2 < NR and 0 <= j2 < NC:
                out.add(i2 * NC + j2)
    return out - set(int(x) for x in S)


def patches(S):
    """4-邻接连通块数 = 施工贴片数。"""
    S = set(int(x) for x in S)
    seen, n = set(), 0
    for r in S:
        if r in seen:
            continue
        n += 1
        stack = [r]
        while stack:
            c = stack.pop()
            if c in seen:
                continue
            seen.add(c)
            i, j = divmod(c, NC)
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                i2, j2 = i + di, j + dj
                if 0 <= i2 < NR and 0 <= j2 < NC and i2 * NC + j2 in S:
                    stack.append(i2 * NC + j2)
    return n


def load_orders(F):
    o = {}
    a = json.load(open(os.path.join(DEST, "ORD67_f%d.json" % F), encoding="utf-8"))["orders"]
    for nm in ("task_plain", "task_lcb", "task_seeded_lcb"):
        o[nm] = [int(x) for x in a[nm]]
    b = json.load(open(os.path.join(DEST, "ORD66_f%d.json" % F), encoding="utf-8"))["orders"]
    for nm in ("energy", "task_strict", "task_p16", "riskw", "minimax"):
        if nm in b and b[nm]:
            o[nm] = [int(x) for x in b[nm]]
    return o


def build_pool(ords, k, meanE, rng):
    U = set()
    for nm, seq in ords.items():
        U |= set(seq[:12])
    U = sorted(U)
    base = {}
    for nm, seq in ords.items():
        base[nm] = [int(x) for x in seq[:k]]
    seen, pool = set(), []

    def add(lay, src):
        key = tuple(sorted(int(x) for x in lay))
        if len(set(key)) < k or key in seen:
            return
        seen.add(key)
        pool.append({"layout": [int(x) for x in lay], "src": src})

    for nm, lay in base.items():
        add(lay, nm)
    # 以 energy 与 task_strict 为锚做 1-swap
    anchors = [base["energy"], base.get("task_strict", base["energy"]),
               base.get("task_p16", base["energy"])]
    for anchor in anchors:
        for i in range(k):
            for c in U:
                if c in anchor:
                    continue
                lay = list(anchor)
                lay[i] = c
                add(lay, "swap1")
    # 随机 2-swap，增加结构多样性（贴片数、空间分散度）
    for _ in range(60):
        lay = list(base["energy"])
        for _ in range(2):
            i = rng.integers(0, k)
            c = int(rng.choice([x for x in U if x not in lay]))
            lay[i] = c
        add(lay, "swap2")
    return U, base, pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--eval-frames", type=int, default=2000, dest="eval_frames")
    ap.add_argument("--ks", default="6,12")
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--max-class", type=int, default=48, dest="max_class")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    res = {"tau": a.tau, "shifts": [list(s) for s in SHIFTS], "noises": NOISES,
           "per_fold": {}, "timing": {}}
    t00 = time.time()
    for F in [int(x) for x in a.folds.split(",")]:
        t0 = time.time()
        ds, tr, te, net, prior, meanE = B.load(F, threads=a.threads)
        idx = LY.spread(te, a.eval_frames)
        pe = B.PertProbe(net, ds, idx, prior,
                         os.path.join(DEST, "P68_f%d.npz" % F), tag="ev%d" % a.eval_frames)
        ords = load_orders(F)
        out = {"n_frames": int(len(idx)), "n_subj": int(len(pe.usid)), "k": {}}
        print("[fold %d] %d frames / %d subj, %.1fs" % (F, len(idx), len(pe.usid),
                                                        time.time() - t0), flush=True)
        for k in [int(x) for x in a.ks.split(",")]:
            rng = np.random.default_rng(100 + F * 10 + k)
            U, base, pool = build_pool(ords, k, meanE, rng)
            # 1) 标称评估
            for c in pool:
                st = pe.stats(c["layout"], None)
                c["nom"] = st["err"]
                c["q90"] = st["q90"]
                c["per_sub"] = [None if np.isnan(x) else float(x) for x in st["per_sub"]]
            pool.sort(key=lambda c: c["nom"])
            best = pool[0]["nom"]
            cls = [c for c in pool if c["nom"] <= best + a.tau]
            n_cls_raw = len(cls)
            if len(cls) > a.max_class:
                cls = cls[:a.max_class]
            # 2) 等价类内扰动评估
            for c in cls:
                c["patches"] = patches(c["layout"])
                nb = neighbours(c["layout"])
                c["n_neigh"] = len(nb)
                c["ebdry"] = float(np.mean([meanE[r] for r in nb])) if nb else 0.0
                c["pert"] = {}
                for s in SHIFTS:
                    st = pe.stats(c["layout"], ("shift", s[0], s[1]))
                    c["pert"][B.pkey(("shift", s[0], s[1]))] = {
                        "err": st["err"], "q90": st["q90"],
                        "rel_pct": (st["err"] / c["nom"] - 1) * 100}
                for s in NOISES:
                    st = pe.stats(c["layout"], ("noise", s))
                    c["pert"][B.pkey(("noise", s))] = {
                        "err": st["err"], "q90": st["q90"],
                        "rel_pct": (st["err"] / c["nom"] - 1) * 100}
                c["robust_mean"] = float(np.mean([v["err"] for v in c["pert"].values()]))
                c["robust_worst"] = float(np.max([v["err"] for v in c["pert"].values()]))
                c["robust_mean_rel"] = (c["robust_mean"] / c["nom"] - 1) * 100
            out["k"]["k%d" % k] = {
                "universe": U, "n_pool": len(pool), "n_class_raw": n_cls_raw,
                "n_class": len(cls), "best_nom": best,
                "base_nom": {nm: pool[[i for i, c in enumerate(pool)
                                       if sorted(c["layout"]) == sorted(lay)][0]]["nom"]
                             for nm, lay in base.items()},
                "class": cls}
            print("  k=%-2d |U|=%d pool=%d class=%d(τ=%.2f) best %.3f px  %.0fs"
                  % (k, len(U), len(pool), len(cls), a.tau, best, time.time() - t0), flush=True)
            pe.flush()
        res["per_fold"]["f%d" % F] = out
        res["timing"]["f%d" % F] = round(time.time() - t0, 1)
        print("[fold %d] done %.0fs" % (F, time.time() - t0), flush=True)

    res["timing"]["total_s"] = round(time.time() - t00, 1)
    name = a.out or ("POOL68_f%s.json" % a.folds.replace(",", ""))
    json.dump(res, open(os.path.join(DEST, name), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("saved %s  %.0fs" % (name, time.time() - t00))


if __name__ == "__main__":
    main()
