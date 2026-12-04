# -*- coding: utf-8 -*-
"""R68 · D2 阶段：留出受试者上的独立验证。

口径（全部在外层训练侧选型，只在留出折上读数）：
  1. 精度满足率 P(err<=eps) —— 名义 / 4 条件最差 / 逐条件；
  2. 等精度读出节省 —— 基线在 RK68 曲线上达到 ECR 在同一 eps 下满足率所需的最小 k；
  3. 扰动鲁棒性 —— 逐条件满足率衰减。
比较对象：ECRw / ECRq / 候选集名义最优 / energy / task_plain / p16 / strict32。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
sys.path.insert(0, HERE)
import r68_lib as B  # noqa: E402

CONDS = ["nom", "sh+1_+0", "sh+0_+1", "nz0.20"]   # 与 RK68 可比的 4 条件
EPS = [12.0, 13.0, 14.0, 16.0]
KS_RK = [4, 6, 8, 10, 12, 16, 20, 24, 28, 32]


def jl(n):
    with open(os.path.join(DEST, n), encoding="utf-8") as f:
        return json.load(f)


def sub_of(e, sid, cond="nom"):
    return np.array([e[cond]["per_sub"].get(s, np.nan) for s in sid], float)


def base_keys(F, k):
    """与 r68_ana.base_keys 同口径（键=原顺序 join）。"""
    o67 = jl("ORD67_f%d.json" % F)["orders"]
    o66 = jl("ORD66_f%d.json" % F)["orders"]
    out = {}
    for nm, seq in (("task_plain", o67["task_plain"]), ("task_lcb", o67["task_seeded_lcb"]),
                    ("energy", o66["energy"]), ("task_strict", o66.get("task_strict") or []),
                    ("p16", o66.get("task_p16") or [])):
        if not seq:
            continue
        lay = [int(x) for x in seq[:k]]
        if len(set(lay)) == k:
            out[nm] = ",".join(str(x) for x in lay)
    return out


def prate(x, eps):
    """满足率：x 为逐受试者误差（可能含 nan）。"""
    v = x[~np.isnan(x)]
    return float(np.mean(v <= eps)) if len(v) else np.nan


def main():
    ana = jl("ANA68.json")["M3_pros"]
    xev = {F: jl("X68_f%d.json" % F)["per_fold"]["f%d" % F]["k"] for F in range(5)}
    rk = {F: jl("RK68_f%d.json" % F)["per_fold"]["f%d" % F]["k"] for F in range(5)}

    out = {"eps": EPS, "conds": CONDS, "k": {}}
    for ktag in ("k6", "k12"):
        k = int(ktag[1:])
        rows = []
        for F in range(5):
            sid = sorted(xev[F][ktag][next(iter(xev[F][ktag]))]["nom"]["per_sub"], key=int)
            sel = ana[ktag]["per_tau"]["tau0.25"][F]
            meth = {"ECRw": sel["ecrw_key"], "ECRq": sel["ecrq_key"], "nomopt": sel["nomopt_key"]}
            for nm, kk in base_keys(F, k).items():
                meth[nm] = kk
            rec = {"fold": F, "n_subj": len(sid), "methods": {}}
            for nm, kk in meth.items():
                if kk not in xev[F][ktag]:
                    continue
                e = xev[F][ktag][kk]
                M = np.vstack([sub_of(e, sid, c) for c in CONDS])          # (4, n)
                rec["methods"][nm] = {
                    "key": kk,
                    "mean": float(np.nanmean(M)),
                    "worst_sub": M.max(0).tolist(),                      # 逐受试者跨条件最差
                    "cond_mean": {c: float(np.nanmean(sub_of(e, sid, c))) for c in CONDS},
                    "pass": {("eps%.0f" % ep): {"nom": prate(sub_of(e, sid, "nom"), ep),
                                                "worst": prate(M.max(0), ep)}
                             for ep in EPS}}
            rows.append(rec)

        # 聚合：满足率（跨折均值）
        agg = {}
        allm = sorted({m for r in rows for m in r["methods"]})
        for m in allm:
            got = [r["methods"][m] for r in rows if m in r["methods"]]
            agg[m] = {"n_fold": len(got), "mean": float(np.mean([g["mean"] for g in got])),
                      "pass": {("eps%.0f" % ep): {
                          "nom": float(np.mean([g["pass"]["eps%.0f" % ep]["nom"] for g in got])),
                          "worst": float(np.mean([g["pass"]["eps%.0f" % ep]["worst"] for g in got]))}
                          for ep in EPS}}

        # 等精度读出节省：ECR 在 (eps, k) 的满足率 → 基线在 RK68 曲线上的最小 k'
        sav = {}
        for m in ("energy", "task_plain", "p16", "strict32"):
            for ep in EPS:
                got = []
                for r in rows:
                    if "ECRw" not in r["methods"]:
                        continue
                    tgt = r["methods"]["ECRw"]["pass"]["eps%.0f" % ep]["worst"]
                    curve = []
                    for kk in KS_RK:
                        e = rk[r["fold"]]["k%d" % kk].get(m)
                        if not e:
                            continue
                        ec = e["cond"]
                        sid2 = sorted(ec["nom"]["per_sub"], key=int)
                        M2 = np.vstack([sub_of(ec, sid2, c) for c in CONDS])
                        curve.append((kk, prate(M2.max(0), ep)))
                    if not curve:
                        continue
                    hit = [kk for kk, p in curve if p >= tgt]
                    if not hit:
                        got.append({"k": None, "tgt": tgt, "reach_max": max(p for _, p in curve)})
                    else:
                        kp = min(hit)
                        got.append({"k": kp, "tgt": tgt, "saving": kp - k,
                                    "frac": 1.0 - k / float(kp)})
                ok = [g for g in got if g["k"] is not None]
                sav["%s|eps%.0f" % (m, ep)] = {
                    "n_fold": len(got), "n_reach": len(ok),
                    "median_k": float(np.median([g["k"] for g in ok])) if ok else None,
                    "median_saving": float(np.median([g["saving"] for g in ok])) if ok else None,
                    "median_frac": float(np.median([g["frac"] for g in ok])) if ok else None,
                    "detail": got}
        out["k"][ktag] = {"rows": rows, "agg": agg, "saving": sav}

        print("=" * 78)
        print("%s  留出受试者验证（每折 %d 人上下，4 条件 = %s）"
              % (ktag, rows[0]["n_subj"], ",".join(CONDS)))
        for m in allm:
            a = agg[m]
            line = "  %-11s n=%d 均值 %.3f | " % (m, a["n_fold"], a["mean"])
            line += " ".join("eps%.0f nom%.2f/wor%.2f"
                             % (ep, a["pass"]["eps%.0f" % ep]["nom"],
                                a["pass"]["eps%.0f" % ep]["worst"]) for ep in EPS)
            print(line)
        print("  -- 等精度读出节省（ECRw@%s 的满足率 → 基线所需最小 k）" % ktag)
        for key, v in sav.items():
            print("     %-18s 可达 %d/%d 折  中位 k'=%s  节省 %s 区 (%s)"
                  % (key, v["n_reach"], v["n_fold"],
                     "-" if v["median_k"] is None else "%.0f" % v["median_k"],
                     "-" if v["median_saving"] is None else "%+.0f" % v["median_saving"],
                     "-" if v["median_frac"] is None else "%.0f%%" % (100 * v["median_frac"])))

    json.dump(out, open(os.path.join(DEST, "VALID68.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("\nsaved VALID68.json")


if __name__ == "__main__":
    main()
