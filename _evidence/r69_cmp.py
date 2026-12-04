# -*- coding: utf-8 -*-
r"""R69 · T4 的主判定：把 SEL69 里的各方法布局拿到评估侧做**逐受试者配对**推断。

fold 级配对（r69_alg 打印的 Δworst）只有 n=3，不能作为判据。
本脚本用 E69 落盘的 per_sub：
  worst 口径 = 每个受试者跨 5 个扰动的最大误差；
  mean  口径 = 跨 5 个扰动的均值；
再与 nomopt 逐受试者相减，做 bootstrap CI / TOST(0.25 px) / MDD(按比较数)。
输出 CMP69.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r68_lib as B                 # noqa: E402

DEST = os.path.join(HERE, "r62_out")
KS = ["k4", "k6", "k8", "k12", "k16"]
PERT = ["sh+1_+0", "sh-1_+0", "sh+0_+1", "sh+0_-1", "nz0.20"]
METHODS = ["ecrw", "ecrm", "plainrob", "proxy", "proxyL",
           "base/task_plain", "base/task_strict", "base/energy"]


def jl(p):
    return json.load(open(p, encoding="utf-8"))


def pvec(blk, cond, mode):
    return np.array([np.nan if x is None else x for x in blk[cond]["per_sub"]], float)


def psub(blk, mode):
    M = np.vstack([pvec(blk, c, mode) for c in PERT if c in blk])
    return np.nanmax(M, 0) if mode == "worst" else np.nanmean(M, 0)


def boot(d, nboot=4000, seed=11):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return float("nan"), float("nan"), float("nan")
    rs = np.random.RandomState(seed)
    m = rs.choice(d, size=(nboot, len(d)), replace=True).mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_q(d, nboot=4000, seed=11):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    rs = np.random.RandomState(seed)
    m = rs.choice(d, size=(nboot, len(d)), replace=True).mean(1)
    return float(np.percentile(m, 5)), float(np.percentile(m, 95))


def main():
    sel = jl(os.path.join(DEST, "SEL69.json"))["sel"]
    E = {int(n.split("_f")[1].split(".")[0]): jl(os.path.join(DEST, n))
         for n in os.listdir(DEST) if n.startswith("E69_f") and n.endswith(".json")}
    out = {"n_fold": len(E), "k": {}}

    for ktag in KS:
        rows = {}
        for m in METHODS:
            dw, dm, nf = [], [], 0
            degen = True
            for F in sorted(E):
                if ktag not in sel or str(F) not in sel[ktag] or m not in sel[ktag][str(F)]:
                    continue
                full = E[F]["k"][ktag]["full"]
                i_m = sel[ktag][str(F)][m]["idx"]
                i_n = sel[ktag][str(F)]["nomopt"]["idx"]
                if i_m != i_n:
                    degen = False
                nf += 1
                dw.append(psub(full[i_m]["T"], "worst") - psub(full[i_n]["T"], "worst"))
                dm.append(psub(full[i_m]["T"], "mean") - psub(full[i_n]["T"], "mean"))
            if not dw:
                continue
            dw = np.concatenate(dw)
            dm = np.concatenate(dm)
            a1, l1, h1 = boot(dw)
            a2, l2, h2 = boot(dm)
            q5, q95 = boot_q(dw)
            rows[m] = {
                "n_fold": nf, "degenerate_vs_nomopt": bool(degen),
                "d_worst_px": a1, "ci_worst": [l1, h1],
                "d_mean_px": a2, "ci_mean": [l2, h2],
                "tost_ok": bool(q5 > -0.25 and q95 < 0.25),
                "mdd_m1": B.mdd(dw, m=1)["mdd_m1"],
                "mdd_m55": B.mdd(dw, m=55)["mdd"],
                "pass_mdd": bool(B.mdd(dw, m=55)["mdd"] > 0 and abs(a1) >= B.mdd(dw, m=55)["mdd"]),
                "per_fold": [float(x.mean()) for x in
                             [psub(E[F]["k"][ktag]["full"][sel[ktag][str(F)][m]["idx"]]["T"], "worst")
                              - psub(E[F]["k"][ktag]["full"][sel[ktag][str(F)]["nomopt"]["idx"]]["T"], "worst")
                              for F in sorted(E) if ktag in sel and str(F) in sel[ktag]
                              and m in sel[ktag][str(F)]]],
            }
        out["k"][ktag] = rows

    json.dump(out, open(os.path.join(DEST, "CMP69.json"), "w", encoding="utf-8"),
              ensure_ascii=False)

    print("== 评估侧逐受试者配对（相对 nomopt；负 = 更好）==")
    print("k     method            Δworst   CI95               Δmean   TOST MDD55 退化")
    for ktag in KS:
        for m, s in out["k"].get(ktag, {}).items():
            print("%-4s  %-16s %+7.3f  [%+.3f,%+.3f]  %+6.3f  %-4s %-5s %s"
                  % (ktag, m, s["d_worst_px"], s["ci_worst"][0], s["ci_worst"][1],
                     s["d_mean_px"], "Y" if s["tost_ok"] else "n",
                     "Y" if s["pass_mdd"] else "n",
                     "是" if s["degenerate_vs_nomopt"] else ""))
        print()
    print("saved CMP69.json")


if __name__ == "__main__":
    main()
