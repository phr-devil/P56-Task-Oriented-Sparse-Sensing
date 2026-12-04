# -*- coding: utf-8 -*-
r"""R69 · T5 精度—可靠性—读出数—贴片数 的联合逆向设计（无泄漏）。

对每个 k 与每折 F：
  * 选择器 = 设计侧类内按跨扰动最差（ECR-w）；
  * 评估侧给出**逐受试者跨扰动最差误差**，据此报"受试者满足率"曲线；
  * 贴片约束：类内再加 patches ≤ p，重选，量化代价；
  * τ 敏感性：换类阈值重算（与 SPACE69 的 tau_sens 口径一致）。

输出 DESIGN69.json
"""
import json
import re
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r68_lib as B                 # noqa: E402

DEST = os.path.join(HERE, "r62_out")
KS = ["k4", "k6", "k8", "k12", "k16"]
PERT = ["sh+1_+0", "sh-1_+0", "sh+0_+1", "sh+0_-1", "nz0.20"]
EPS = [11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 18.0]


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_e():
    return {int(re.search(r"_f(\d+)\.json$", n).group(1)): jl(os.path.join(DEST, n)) for n in sorted(os.listdir(DEST))
            if n.startswith("E69_f") and n.endswith(".json") and re.search(r"_f\d+\.json$", n)}


def wstat(blk, mode="worst"):
    v = [blk[c]["err"] for c in PERT if c in blk]
    return float(np.mean(v)) if mode == "mean" else float(np.max(v))


def psub_worst(blk):
    M = np.vstack([np.array([np.nan if x is None else x for x in blk[c]["per_sub"]], float)
                   for c in PERT if c in blk])
    return np.nanmax(M, 0)


def psub_nom(blk):
    return np.array([np.nan if x is None else x for x in blk["nom"]["per_sub"]], float)


def main():
    E = load_e()
    if not E:
        print("E69 未就绪")
        return
    out = {"eps": EPS, "k": {}, "patch_cost": {}, "tau": {}}

    for ktag in KS:
        rec = {"per_fold": []}
        for F in sorted(E):
            if ktag not in E[F]["k"]:
                continue
            blk = E[F]["k"][ktag]
            full = blk["full"]
            Dn = np.array([c["D"]["nom"]["err"] for c in full])
            Dw = np.array([wstat(c["D"]) for c in full])
            cls = np.where(Dn <= Dn.min() + 0.25)[0]
            if len(cls) < 2:
                cls = np.argsort(Dn)[:2]
            i_e = int(cls[np.argmin(Dw[cls])])
            i_n = int(np.argmin(Dn))
            pw = psub_worst(full[i_e]["T"])
            pn = psub_nom(full[i_e]["T"])
            rec["per_fold"].append({
                "fold": F, "layout": full[i_e]["layout"], "patches": full[i_e]["geom"]["patches"],
                "T_nom": float(full[i_n]["T"]["nom"]["err"]),
                "T_worst": float(wstat(full[i_e]["T"])),
                "sub_worst": [None if np.isnan(x) else float(x) for x in pw],
                "sub_nom": [None if np.isnan(x) else float(x) for x in pn],
                "sat_worst": {("%.1f" % e): float(np.nanmean(pw <= e)) for e in EPS},
                "sat_nom": {("%.1f" % e): float(np.nanmean(pn <= e)) for e in EPS},
                "p80_worst": float(np.nanpercentile(pw, 80)),
                "p90_worst": float(np.nanpercentile(pw, 90)),
                "n_class": int(len(cls))})
        if not rec["per_fold"]:
            continue
        pf = rec["per_fold"]
        rec["sat_worst"] = {("%.1f" % e): float(np.mean([r["sat_worst"]["%.1f" % e] for r in pf]))
                            for e in EPS}
        rec["sat_nom"] = {("%.1f" % e): float(np.mean([r["sat_nom"]["%.1f" % e] for r in pf]))
                          for e in EPS}
        rec["p80_worst"] = float(np.mean([r["p80_worst"] for r in pf]))
        rec["patches"] = float(np.mean([r["patches"] for r in pf]))
        rec["T_worst"] = float(np.mean([r["T_worst"] for r in pf]))
        out["k"][ktag] = rec

    # ---------------- 贴片约束的代价
    for p in (2, 3, 4, 5, 6, 8):
        row = {}
        for ktag in KS:
            if ktag not in E[list(E)[0]]["k"]:
                continue
            d, dp, tw, n_ok = [], [], [], 0
            for F in sorted(E):
                if ktag not in E[F]["k"]:
                    continue
                blk = E[F]["k"][ktag]
                full = blk["full"]
                Dn = np.array([c["D"]["nom"]["err"] for c in full])
                Dw = np.array([wstat(c["D"]) for c in full])
                pa = np.array([c["geom"]["patches"] for c in full])
                cls = np.where(Dn <= Dn.min() + 0.25)[0]
                ok = cls[pa[cls] <= p]
                if not len(ok):
                    continue
                n_ok += 1
                i = int(ok[np.argmin(Dw[ok])])
                i_n = int(np.argmin(Dn))
                d.append(wstat(full[i]["T"]) - wstat(full[i_n]["T"]))
                dp.append(int(pa[i]))
                tw.append(wstat(full[i]["T"]))
            if d:
                a1, lo, hi = B.boot_ci(d)
                row[ktag] = {"d_worst_vs_nomopt": a1, "ci": [lo, hi], "n_fold": len(d),
                             "patches": float(np.mean(dp)),
                             "T_worst_abs": float(np.mean(tw))}
        out["patch_cost"]["p%d" % p] = row

    # ---------------- τ 敏感性（含贴片与满足率）
    for tau in (0.15, 0.25, 0.40, 0.60):
        row = {}
        for ktag in KS:
            d, nc = [], []
            for F in sorted(E):
                if ktag not in E[F]["k"]:
                    continue
                full = E[F]["k"][ktag]["full"]
                Dn = np.array([c["D"]["nom"]["err"] for c in full])
                Dw = np.array([wstat(c["D"]) for c in full])
                cls = np.where(Dn <= Dn.min() + tau)[0]
                nc.append(len(cls))
                i = int(cls[np.argmin(Dw[cls])])
                i_n = int(np.argmin(Dn))
                d.append(wstat(full[i]["T"]) - wstat(full[i_n]["T"]))
            if d:
                a1, lo, hi = B.boot_ci(d)
                row[ktag] = {"d_worst": a1, "ci": [lo, hi], "n_class": float(np.mean(nc))}
        out["tau"]["tau%.2f" % tau] = row

    json.dump(out, open(os.path.join(DEST, "DESIGN69.json"), "w", encoding="utf-8"),
              ensure_ascii=False)

    print("== 满足率（跨扰动最差口径；ECR-w 选出的布局）==")
    print("k      patches  worst_px  " + "  ".join("ε≤%.0f" % e for e in EPS))
    for ktag, r in out["k"].items():
        print("%-5s %6.1f %8.3f   " % (ktag, r["patches"], r["T_worst"])
              + "  ".join("%.2f" % r["sat_worst"]["%.1f" % e] for e in EPS))
    print("\n== 贴片约束的代价（相对该类名义最优的 worst 差，px）==")
    for p, row in out["patch_cost"].items():
        print("  %-3s " % p + "  ".join("%s %+.3f=%5.2f/%d折%.1f片"
                                        % (kk, v["d_worst_vs_nomopt"], v["T_worst_abs"],
                                           v["n_fold"], v["patches"])
                                        for kk, v in row.items()))
    print("\n== τ 敏感性 ==")
    for tk, row in out["tau"].items():
        print("  %s " % tk + "  ".join("%s %+.3f(n_c=%4.1f)" % (kk, v["d_worst"], v["n_class"])
                                       for kk, v in row.items()))
    print("\nsaved DESIGN69.json")


if __name__ == "__main__":
    main()
