# -*- coding: utf-8 -*-
r"""R70 · 任务 4：同成本竞争（三条风险轴并列）。

选择器（全部只用设计侧）：
  nomopt    类内设计侧名义最优                     成本 0
  plainrob  R69 的稳健重排（5 条件共模最差）        成本 5/候选
  diffrob   类内设计侧**差模**最差（3 个半区偏移）   成本 3/候选   ← 本轮新
  mmr       类内 min-max 逐区敏感度                成本 2k/候选  ← 本轮新（k=4 时 8）
  sumrob    类内 Σ逐区敏感度                       成本 2k/候选
  ecrw/proxyL/task_strict  继承 R69
读数轴：
  common = 5 个整布局扰动（R67–R69 的轴）
  diff   = 3 个半区扰动（物理失效轴）
  unseen = 6 个未参与选择的整布局扰动
推断：逐受试者配对 + 折为随机效应（R70 修正口径），MDD(m=55)。

输出 ALG70.json
"""
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DEST = os.path.join(HERE, "r62_out")

import r70_sig as SG          # noqa: E402
import r70_ctx as CX          # noqa: E402

PERT = ["sh+1_+0", "sh-1_+0", "sh+0_+1", "sh+0_-1", "nz0.20"]
PT = ["pt0.5_-1_+0", "pt0.5_+1_+0", "pt0.5_+0_+1"]
UNSEEN = ["sh+1_+1", "sh-1_-1", "sh+2_+0", "sh-2_+0", "sh+0_+2", "nz0.30"]
TAU = 0.25


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def sw(blk, conds):
    M = np.vstack([np.array([np.nan if x is None else x for x in blk[c]["per_sub"]], float)
                   for c in conds if c in blk])
    return np.nanmax(M, 0)


def main():
    # 主折集来自 PART70（5 折，覆盖共模/差模/未见三轴）；
    # REG4（逐区敏感度，2k=8 成本）只跑了 f0/f3，mmr/sumrob 因此只在 2 折上可得 —— 必须显式标注折数，
    # 否则 2 折均值会与 5 折均值混在同一张表里（R70 曾因 folds 取自 REG4 glob 而静默退化成 2 折）。
    folds = sorted(int(re.search(r"_f(\d+)_k4\.json$", p).group(1))
                   for p in glob.glob(os.path.join(DEST, "PART70_f*_k4.json")))
    folds_rg = sorted(int(re.search(r"_f(\d+)\.json$", p).group(1))
                      for p in glob.glob(os.path.join(DEST, "REG4_f*.json"))) \
        if glob.glob(os.path.join(DEST, "REG4_f*.json")) else []
    if not folds:
        raise SystemExit("PART70 缺失")
    print("折集（主轴 %d 折）：%s；REG4 可用折（%d 折）：%s"
          % (len(folds), folds, len(folds_rg), folds_rg or "-"))
    out = {"method": {}, "cost": {}, "folds": folds, "folds_reg4": folds_rg}
    print("== 选择器 × 三条风险轴（k=4，读数为评估侧逐受试者配对，相对 nomopt）==")

    picks = {"nomopt": [], "plainrob": [], "diffrob": [], "mmr": [], "sumrob": [],
             "ecrw": [], "proxyL": [], "base/task_strict": []}
    for F in folds:
        E = jl(os.path.join(DEST, "E69_f%d.json" % F))["k"]["k4"]["full"]
        P = jl(os.path.join(DEST, "PART70_f%d_k4.json" % F))["rows"]
        sel = jl(os.path.join(DEST, "SEL69.json"))["sel"]["k4"][str(F)]
        Dn = np.array([c["D"]["nom"]["err"] for c in E])
        cls = np.where(Dn <= Dn.min() + TAU)[0]
        if len(cls) < 2:
            cls = np.argsort(Dn)[:2]
        i_nom = int(np.argmin(Dn))
        pD = np.array([float(np.mean(sw(r["D"], PT))) for r in P])
        pk = {"nomopt": i_nom,
              "diffrob": int(cls[np.argmin(pD[cls])]),
              "plainrob": sel["plainrob"]["idx"],
              "ecrw": sel["ecrw"]["idx"],
              "proxyL": sel["proxyL"]["idx"]}
        for nm in ("base/task_strict",):
            if nm in sel:
                pk[nm] = sel[nm]["idx"]
        rg = os.path.join(DEST, "REG4_f%d.json" % F)
        if os.path.exists(rg):
            # REG4 的条目只有 pkey + err/q90/worst/per_sub（无 kind/S/nom，且不含标称），
            # 必须从 pkey "ss{r}_{dr}_+0" 反解区域与方向，标称取 E69 的 full[ci]["D"]["nom"]。
            RG = jl(rg)
            B = []
            for r in RG["rows"]:
                ci = int(r["idx"])
                nm = float(E[ci]["D"]["nom"]["err"])
                b = {}
                for key, v in r["D"].items():
                    m2 = re.match(r"^ss(\d+)_([+-]\d+)_([+-]\d+)$", key)
                    if not m2:
                        continue
                    reg = int(m2.group(1))
                    b.setdefault(reg, {})["up" if int(m2.group(2)) < 0 else "dn"] = \
                        (float(v["err"]) - nm) / nm * 100.0
                B.append(b)
            mx = np.array([max(max(d.values()) for d in b.values()) if b else np.nan
                           for b in B])
            sm = np.array([sum(max(d.values()) for d in b.values()) if b else np.nan
                           for b in B])
            pk["mmr"] = int(cls[np.nanargmin(mx[cls])])
            pk["sumrob"] = int(cls[np.nanargmin(sm[cls])])
            out.setdefault("reg4_diag", {})[str(F)] = {
                "n": int(len(B)),
                "max_range": [float(np.nanmin(mx)), float(np.nanmax(mx))],
                "sum_range": [float(np.nanmin(sm)), float(np.nanmax(sm))]}
        for nm, i in pk.items():
            if nm not in picks:
                continue
            e, p = E[i], P[i]
            r = {"fold": F, "idx": int(i),
                 "nom": float(np.mean(sw(e["T"], ["nom"]))) - float(np.mean(sw(E[i_nom]["T"], ["nom"]))),
                 "common": sw(e["T"], PERT) - sw(E[i_nom]["T"], PERT),
                 "diff": sw(p["T"], PT) - sw(P[i_nom]["T"], PT)}
            pu = os.path.join(DEST, "U69_f%d.json" % F)
            if os.path.exists(pu):
                U = jl(pu)["k"]["k4"]

                def g(ix):
                    return U.get(",".join(str(int(x)) for x in P[ix]["layout"]))
                a, b = g(i), g(i_nom)
                if a and b:
                    r["unseen"] = sw(a["T"], UNSEEN) - sw(b["T"], UNSEEN)
            picks[nm].append(r)

    print("  %-18s %8s %8s %8s %8s  %s" % ("方法", "名义Δ", "共模Δ", "差模Δ", "未见Δ", "选中"))
    for nm, rows in picks.items():
        if not rows:
            continue

        def agg(key):
            v = [float(np.mean(x[key])) for x in rows if key in x]
            return (np.mean(v) if v else float("nan")), v
        mnom, _ = agg("nom")
        mc, vc = agg("common")
        md, vd = agg("diff")
        mu, vu = agg("unseen")
        out["method"][nm] = {"nom_px": float(mnom), "common": float(mc), "diff": float(md),
                            "unseen": float(mu) if vu else None,
                            "common_pf": vc, "diff_pf": vd, "unseen_pf": vu,
                            "folds": [x["fold"] for x in rows],
                            "idx": [x["idx"] for x in rows]}
        print("  %-18s %+8.3f %+8.3f %+8.3f %8s  n=%d %s"
              % (nm, mnom, mc, md, ("%+0.3f" % mu) if vu else "-", len(rows),
                 ",".join("%d:%d" % (x["fold"], x["idx"]) for x in rows)))

    # 逐轴随机效应推断
    print("\n== 折为随机效应的显著性（MDD m=55）==")
    print("  %-18s %-7s %2s %7s %8s %8s %8s %s"
          % ("方法", "轴", "nF", "Δ", "se_re", "MDD_re", "CI95", "判"))
    _cache = {}

    def _ep(F):
        if F not in _cache:
            _cache[F] = (jl(os.path.join(DEST, "E69_f%d.json" % F))["k"]["k4"]["full"],
                         jl(os.path.join(DEST, "PART70_f%d_k4.json" % F))["rows"],
                         jl(os.path.join(DEST, "SEL69.json"))["sel"]["k4"][str(F)])
        return _cache[F]

    for nm in ("plainrob", "diffrob", "mmr", "sumrob", "ecrw", "proxyL", "base/task_strict"):
        rows = picks.get(nm) or []
        for ax in ("common", "diff", "unseen"):
            pf = []
            for F in folds:
                r = next((x for x in rows if x["fold"] == F), None)
                if r is None:
                    continue
                E, P, sel = _ep(F)
                i_nom = sel["nomopt"]["idx"]
                i = r["idx"]
                if ax == "common":
                    pf.append(sw(E[i]["T"], PERT) - sw(E[i_nom]["T"], PERT))
                elif ax == "diff":
                    pf.append(sw(P[i]["T"], PT) - sw(P[i_nom]["T"], PT))
                else:
                    pu = os.path.join(DEST, "U69_f%d.json" % F)
                    if not os.path.exists(pu):
                        continue
                    U = jl(pu)["k"]["k4"]
                    a = U.get(",".join(str(int(x)) for x in P[i]["layout"]))
                    b = U.get(",".join(str(int(x)) for x in P[i_nom]["layout"]))
                    if a and b:
                        pf.append(sw(a["T"], UNSEEN) - sw(b["T"], UNSEEN))
            if not pf:
                continue
            if len(pf) < 3:
                # 2 折时折随机效应不可估（τ̂² 无自由度），只记录点值，不给 MDD
                out.setdefault("sig", {})["%s|%s" % (nm, ax)] = {
                    "label": "%s|%s" % (nm, ax),
                    "mu": float(np.mean([float(np.mean(x)) for x in pf])),
                    "per_fold": [float(np.mean(x)) for x in pf],
                    "n_fold": len(pf), "se_re": None,
                    "mdd_re": None, "pass_re": False, "note": "n_fold<3，不可估"}
                print("  %-18s %-7s %2d %+7.3f %8s %8s %8s  %s"
                      % (nm, ax, len(pf), np.mean([float(np.mean(x)) for x in pf]),
                         "-", "-", "-", "折数不足"))
                continue
            c = SG.contrast(pf, 55, "%s|%s" % (nm, ax))
            out.setdefault("sig", {})["%s|%s" % (nm, ax)] = c
            print("  %-18s %-7s %2d %+7.3f %8.3f %8.3f  [%+0.2f,%+0.2f]  %s"
                  % (nm, ax, len(pf), c["mu"], c["se_re"], c["mdd_re"], c["ci_cluster"][0],
                     c["ci_cluster"][1], "PASS" if c["pass_re"] else "-"))

    # 成本
    out["cost"] = {"nomopt": 0, "diffrob": 3, "plainrob": 5, "ecrw": "5×类",
                   "proxyL": 0, "mmr": "2k=8", "sumrob": "2k=8"}
    print("\n成本（每候选扰动前向次数）：nomopt 0 · diffrob 3 · plainrob 5 · ecrw 5×类 · "
          "proxyL 0 · mmr/sumrob 2k=8")

    json.dump(out, open(os.path.join(DEST, "ALG70.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("\nsaved ALG70.json")


if __name__ == "__main__":
    main()
