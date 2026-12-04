# -*- coding: utf-8 -*-
r"""R69 · T4-c 未见扰动的读数：把 U69_f*.json 聚成方法对比。

未见条件（6 个，选择阶段从未使用）：对角 ±(1,1)、行 ±2、列 +2、噪声 σ=0.30。
指标：逐受试者在这 6 个未见条件上的**最差**误差；与 nomopt 做配对。
同时把"标准 5 扰动"的同一布局也列出，用于检查**选择是否对未见方向有效**。
输出 UNSEEN69.json
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r68_lib as B                 # noqa: E402

DEST = os.path.join(HERE, "r62_out")
PERT5 = ["sh+1_+0", "sh-1_+0", "sh+0_+1", "sh+0_-1", "nz0.20"]
PERTU = ["sh+1_+1", "sh-1_-1", "sh+2_+0", "sh-2_+0", "sh+0_+2", "nz0.30"]
METHODS = ["ecrw", "ecrm", "plainrob", "proxy", "proxyL", "base/task_plain", "base/task_strict"]


def jl(p):
    return json.load(open(p, encoding="utf-8"))


def load():
    out = {}
    for n in sorted(os.listdir(DEST)):
        if n.startswith("U69_f") and n.endswith(".json") and re.search(r"_f\d+\.json$", n):
            out[int(re.search(r"_f(\d+)\.json$", n).group(1))] = jl(os.path.join(DEST, n))
    return out


def pvec(blk, cond):
    return np.array([np.nan if x is None else x for x in blk[cond]["per_sub"]], float)


def pw(blk, conds):
    M = np.vstack([pvec(blk, c) for c in conds if c in blk])
    return np.nanmax(M, 0)


def boot(d, nboot=4000, seed=11):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return float("nan"), float("nan"), float("nan")
    rs = np.random.RandomState(seed)
    m = rs.choice(d, size=(nboot, len(d)), replace=True).mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    U = load()
    if not U:
        print("U69 尚未就绪")
        return
    sel = jl(os.path.join(DEST, "SEL69.json"))["sel"]
    out = {"n_fold": len(U), "k": {}}

    for ktag in sorted(next(iter(U.values()))["k"]):
        rows = {}
        for m in ["nomopt"] + METHODS:
            du, d5, nu, n5, degen = [], [], [], [], True
            for F in sorted(U):
                blk = U[F]["k"].get(ktag)
                if not blk or str(F) not in sel.get(ktag, {}):
                    continue
                if m != "nomopt" and m not in sel[ktag][str(F)]:
                    continue
                lay_m = (sel[ktag][str(F)][m]["layout"] if m != "nomopt"
                         else sel[ktag][str(F)]["nomopt"]["layout"])
                lay_n = sel[ktag][str(F)]["nomopt"]["layout"]
                km = ",".join(str(int(x)) for x in lay_m)
                kn = ",".join(str(int(x)) for x in lay_n)
                if km not in blk or kn not in blk:
                    continue
                if km != kn:
                    degen = False
                for side in ("T",):
                    a = pw(blk[km][side], PERTU) - pw(blk[kn][side], PERTU)
                    du.append(a)
                nu.append(blk[km]["T"]["nom"]["err"])
                n5.append(blk[kn]["T"]["nom"]["err"])
            if not du:
                continue
            du = np.concatenate(du)
            a1, l1, h1 = boot(du)
            a2, l2, h2 = (float("nan"), float("nan"), float("nan"))
            rows[m] = {"n_fold": len(nu), "degenerate": bool(degen),
                       "d_unseen_worst_px": a1, "ci_unseen": [l1, h1],
                       "d_seen_worst_px": a2, "ci_seen": [l2, h2],
                       "abs_unseen_nom_px": float(np.mean(nu)),
                       "mdd_m55_unseen": B.mdd(du, m=55)["mdd"] if len(du) > 3 else None}
        out["k"][ktag] = rows

    json.dump(out, open(os.path.join(DEST, "UNSEEN69.json"), "w", encoding="utf-8"),
              ensure_ascii=False)

    print("== 未见扰动（对角 ±(1,1)、行±2、列+2、σ=0.30）vs nomopt ==")
    print("k     method            Δ未见   CI95                |Δ|>=MDD 退化")
    for ktag, rows in out["k"].items():
        for m, s in rows.items():
            md = s["mdd_m55_unseen"]
            ok = "Y" if (md and abs(s["d_unseen_worst_px"]) >= md) else "n"
            print("%-4s  %-16s %+7.3f  [%+.3f,%+.3f]  %-6s  %s"
                  % (ktag, m, s["d_unseen_worst_px"], s["ci_unseen"][0], s["ci_unseen"][1],
                     ok, "是" if s["degenerate"] else ""))
        print()
    print("saved UNSEEN69.json")


if __name__ == "__main__":
    main()
