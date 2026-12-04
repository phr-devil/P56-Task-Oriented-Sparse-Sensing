# -*- coding: utf-8 -*-
r"""R68-F · 分析：等价类内的可靠性差异、机制、留一折前瞻验证

三块：
  M1 等价类内稳健性差异（POOL68）：名义跨度 ≤0.25 px 的类里，扰动响应跨度多大？是否可辨识？
  M2 机制（POOL68）：稳健性与结构特征（贴片数、邻域信息、分散度、尾部）的关系
  M3 前瞻验证（X68）：在其它 4 折上设计 → 在这一折受试者上验证

产物：ANA68.json
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r68_lib as B               # noqa: E402

DEST = B.DEST
PERT = ["sh+1_+0", "sh-1_+0", "sh+0_+1", "nz0.20", "dp_maxE", "dp_minE"]


def jl(nm):
    p = os.path.join(DEST, nm)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def merge_x(prefix):
    """把 X68_f*.json / SUBMOD68_f*.json 逐折文件合并成一个。"""
    import glob
    files = sorted(glob.glob(os.path.join(DEST, prefix + "_f[0-9].json")))
    if not files:
        return None
    out = None
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        if out is None:
            out = dict(d)
            out["per_fold"] = {}
        for F, v in d["per_fold"].items():
            out["per_fold"][F] = v
    return out


def rankdata(x):
    x = np.asarray(x, float)
    o = np.argsort(x)
    r = np.empty(len(x))
    r[o] = np.arange(len(x), dtype=float)
    return r


def spearman(a, b):
    if len(a) < 3:
        return float("nan")
    ra, rb = rankdata(a) - rankdata(a).mean(), rankdata(b) - rankdata(b).mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


# ---------------------------------------------------------------- M1
def m1(pool):
    out = {}
    for k in ("k6", "k12"):
        rows = []
        for F in range(5):
            d = jl("POOL68_f%d.json" % F)
            if not d:
                continue
            cls = d["per_fold"]["f%d" % F]["k"].get(k, {}).get("class", [])
            if len(cls) < 4:
                continue
            nom = np.array([c["nom"] for c in cls])
            q9 = np.array([c["q90"] for c in cls])
            rob = np.array([c["robust_mean"] for c in cls])
            wor = np.array([c["robust_worst"] for c in cls])
            i_n = int(np.argmin(nom))
            i_r = int(np.argmin(rob))
            i_w = int(np.argmin(wor))
            i_x = int(np.argmin(wor))
            rows.append({
                "fold": F, "n": len(cls),
                "worst_best": {"layout": cls[i_x]["layout"], "nom": float(nom[i_x]),
                               "q90": float(q9[i_x]), "rob": float(rob[i_x]),
                               "worst": float(wor[i_x]), "patches": cls[i_x]["patches"]},
                "pert_span": {c: float(np.max([x["pert"][c]["rel_pct"] for x in cls])
                                       - np.min([x["pert"][c]["rel_pct"] for x in cls]))
                              for c in cls[0]["pert"]},
                "nom_span": float(nom.max() - nom.min()),
                "q90_span": float(q9.max() - q9.min()),
                "rho_nom_q90": spearman(nom, q9),
                "q90_best": {"layout": cls[int(np.argmin(q9))]["layout"],
                             "nom": float(nom[int(np.argmin(q9))]),
                             "q90": float(q9.min()), "rob": float(rob[int(np.argmin(q9))])},
                "rob_span": float(rob.max() - rob.min()),
                "worst_span": float(wor.max() - wor.min()),
                "rho_nom_rob": spearman(nom, rob),
                "nom_best": {"layout": cls[i_n]["layout"], "nom": float(nom[i_n]),
                             "q90": float(q9[i_n]), "rob": float(rob[i_n]),
                             "worst": float(wor[i_n]), "patches": cls[i_n]["patches"]},
                "rob_best": {"layout": cls[i_r]["layout"], "nom": float(nom[i_r]),
                             "rob": float(rob[i_r]), "worst": float(wor[i_r]),
                             "patches": cls[i_r]["patches"]},
                "switch": bool(tuple(sorted(cls[i_n]["layout"])) != tuple(sorted(cls[i_r]["layout"]))),
                "nom_penalty_of_switch": float(nom[i_r] - nom[i_n]),
                "rob_gain_of_switch": float(rob[i_n] - rob[i_r]),
            })
        if rows:
            out[k] = {
                "per_fold": rows,
                "mean_nom_span": float(np.mean([r["nom_span"] for r in rows])),
                "mean_rob_span": float(np.mean([r["rob_span"] for r in rows])),
                "mean_worst_span": float(np.mean([r["worst_span"] for r in rows])),
                "mean_rho": float(np.nanmean([r["rho_nom_rob"] for r in rows])),
                "mean_q90_span": float(np.mean([r["q90_span"] for r in rows])),
                "mean_rho_nom_q90": float(np.nanmean([r["rho_nom_q90"] for r in rows])),
                "mean_q90_gain": float(np.mean([r["nom_best"]["nom"] - r["q90_best"]["nom"]
                                                for r in rows])),
                "mean_q90_self_gain": float(np.mean([r["nom_best"]["q90"] - r["q90_best"]["q90"]
                                                     for r in rows])),
                "n_switch": int(sum(r["switch"] for r in rows)),
                "mean_worst_gain": float(np.mean([r["nom_best"]["worst"] - r["worst_best"]["worst"]
                                                  for r in rows])),
                "mean_worst_cost": float(np.mean([r["worst_best"]["nom"] - r["nom_best"]["nom"]
                                                  for r in rows])),
                "mean_pert_span": {c: float(np.mean([r["pert_span"][c] for r in rows]))
                                   for c in rows[0]["pert_span"]},
                "mean_nom_penalty": float(np.mean([r["nom_penalty_of_switch"] for r in rows])),
                "mean_rob_gain": float(np.mean([r["rob_gain_of_switch"] for r in rows])),
            }
    return out


# ---------------------------------------------------------------- M2
def m2(pool):
    out = {}
    for k in ("k6", "k12"):
        X, y = {}, []
        for F in range(5):
            d = jl("POOL68_f%d.json" % F)
            if not d:
                continue
            for c in d["per_fold"]["f%d" % F]["k"].get(k, {}).get("class", []):
                y.append(c["robust_mean_rel"])
                P = np.array([[int(x) // 6, int(x) % 6] for x in c["layout"]], float)
                DM = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
                mpd = float(DM[np.triu_indices(len(P), 1)].mean()) if len(P) > 1 else 0.0
                span = float((P[:, 0].max() - P[:, 0].min() + 1) *
                             (P[:, 1].max() - P[:, 1].min() + 1) / len(P))
                for nm, v in (("patches", c["patches"]), ("ebdry", c["ebdry"]),
                              ("n_neigh", c["n_neigh"]), ("q90", c["q90"]),
                              ("nom", c["nom"]), ("pair_dist", mpd), ("sparsity", span)):
                    X.setdefault(nm, []).append(v)
        if len(y) < 8:
            continue
        yv = np.array(y)
        o = {"n": len(y), "mean_rel_pct": float(yv.mean()),
             "sd_rel_pct": float(yv.std(ddof=1)), "corr": {}}
        nomv = np.array(X["nom"])
        for nm in X:
            o["corr"][nm] = float(np.corrcoef(X[nm], yv)[0, 1])
            o["corr"]["rank_" + nm] = spearman(X[nm], yv)
            if nm != "nom":
                o["corr"]["vs_nom_" + nm] = float(np.corrcoef(X[nm], nomv)[0, 1])
        # 逐区域脆弱性：含 r 的布局与不含 r 的布局在扰动增幅上的差
        regs, rr = [], []
        for F in range(5):
            d = jl("POOL68_f%d.json" % F)
            if not d:
                continue
            for c in d["per_fold"]["f%d" % F]["k"].get(k, {}).get("class", []):
                regs.append(set(int(x) for x in c["layout"]))
                rr.append(c["robust_mean_rel"])
        eff = {}
        for r in range(72):
            i1 = [rr[i] for i in range(len(rr)) if r in regs[i]]
            i0 = [rr[i] for i in range(len(rr)) if r not in regs[i]]
            if len(i1) >= 8 and len(i0) >= 8:
                eff[str(r)] = {"delta": float(np.mean(i1) - np.mean(i0)),
                               "n_in": len(i1), "n_out": len(i0)}
        ranked = sorted(eff.items(), key=lambda x: -x[1]["delta"])
        o["region_effect"] = {"fragile_top": ranked[:6], "robust_top": ranked[-6:],
                              "n_regions": len(eff),
                              "rule": "仅当含/不含该区的布局各 ≥8 个时报告，避免小样本假象"}
        out[k] = o
    return out


# ---------------------------------------------------------------- M3
def subj_pool(e):
    """(布局键 -> {折: {sid: err}}) 的池化工具"""
    return {sid: v for sid, v in e.items() if v is not None}


def base_keys(F, k):
    o67 = jl("ORD67_f%d.json" % F)["orders"]
    o66 = jl("ORD66_f%d.json" % F)["orders"]
    out = {}
    for nm, seq in (("task_plain", o67["task_plain"]), ("task_lcb", o67["task_lcb"]),
                    ("seeded", o67["task_seeded_lcb"]), ("energy", o66["energy"]),
                    ("task_strict", o66.get("task_strict", [])),
                    ("p16", o66.get("task_p16", []))):
        if not seq:
            continue
        lay = [int(x) for x in seq[:k]]
        if len(set(lay)) == k:
            # 键格式必须与 r68_xeval.py 一致（保持原顺序，不排序）
            out[nm] = ",".join(str(x) for x in lay)
    return out


def rob_vec(e, sids, mode="mean"):
    """逐受试者的扰动聚合误差（mean=跨扰动均值, worst=跨扰动最大）。"""
    M = []
    for c in PERT:
        v = e[c]["per_sub"]
        M.append(np.array([v.get(s) if v.get(s) is not None else np.nan for s in sids], float))
    M = np.vstack(M)
    return np.nanmean(M, 0) if mode == "mean" else np.nanmax(M, 0)


def m3(xeval, taus=(0.25,)):
    """留一折前瞻：设计侧=其余 4 折（只用公共候选集）；验证侧=目标折（含逐折基线）。"""
    if not xeval:
        return {}
    out = {}
    for k in ("k6", "k12"):
        folds = sorted(xeval["per_fold"])
        KK = {F: set(xeval["per_fold"][F]["k"].get(k, {})) for F in folds}
        common = sorted(set.intersection(*[KK[F] for F in folds])) if all(KK.values()) else []
        if len(common) < 5:
            continue
        M = {F: xeval["per_fold"][F]["k"][k] for F in folds}
        SID = {F: sorted(M[F][common[0]]["nom"]["per_sub"]) for F in folds}

        def ev(key, F):
            e = M[F][key]
            nom = [v for v in e["nom"]["per_sub"].values() if v is not None]
            rb = {c: np.mean([v for v in e[c]["per_sub"].values() if v is not None])
                  for c in PERT}
            return {"nom": float(np.mean(nom)), "q90": float(np.percentile(nom, 90)),
                    "rob": float(np.mean(list(rb.values()))),
                    "rob_worst": float(max(rb.values())),
                    "sh1": rb["sh+1_+0"], "shc": rb["sh+0_+1"], "nz": rb["nz0.20"]}

        EVC = {(key, F): ev(key, F) for F in folds for key in KK[F]}
        res = {"n_common": len(common), "n_eval": {F: len(KK[F]) for F in folds}, "per_tau": {}}
        for tau in taus:
            rows = []
            for F in folds:
                D = [G for G in folds if G != F]

                def score(key):
                    return (float(np.mean([EVC[(key, G)]["nom"] for G in D])),
                            float(np.mean([EVC[(key, G)]["rob"] for G in D])),
                            float(np.mean([EVC[(key, G)]["rob_worst"] for G in D])),
                            float(np.mean([EVC[(key, G)]["q90"] for G in D])))
                sc = {key: score(key) for key in common}
                best = min(v[0] for v in sc.values())
                cls = [key for key in common if sc[key][0] <= best + tau]
                if not cls:
                    continue
                nopt = min(cls, key=lambda x: sc[x][0])
                ecr = min(cls, key=lambda x: sc[x][1])
                ecrw = min(cls, key=lambda x: sc[x][2])
                ecrq = min(cls, key=lambda x: sc[x][3])
                bk = base_keys(int(str(F).lstrip("f")), int(k[1:]))
                base = {nm: EVC[(kk, F)] for nm, kk in bk.items() if (kk, F) in EVC}

                def pd(a, b, mode="mean"):
                    return rob_vec(M[F][a], SID[F], mode) - rob_vec(M[F][b], SID[F], mode)

                db = {}
                dbw = {}
                dbn = {}
                dbwn = {}
                for nm, kk in bk.items():
                    if (kk, F) in EVC:
                        db[nm] = pd(ecrw, kk).tolist()
                        dbw[nm] = pd(ecrw, kk, "worst").tolist()
                        dbn[nm] = pd(nopt, kk).tolist()
                        dbwn[nm] = pd(nopt, kk, "worst").tolist()

                rows.append({
                    "fold": F, "n_class": len(cls),
                    "ecr": EVC[(ecr, F)], "nomopt": EVC[(nopt, F)],
                    "ecrw": EVC[(ecrw, F)], "ecrq": EVC[(ecrq, F)],
                    "cls_avg": {m: float(np.mean([EVC[(x, F)][m] for x in cls]))
                                for m in ("nom", "q90", "rob", "rob_worst")},
                    "cls_best_rob": float(min(EVC[(x, F)]["rob"] for x in cls)),
                    "base": base, "ecr_key": ecr, "nomopt_key": nopt,
                    "ecrw_key": ecrw, "ecrq_key": ecrq,
                    "same": ecr == nopt, "same_w": ecrw == nopt, "same_q": ecrq == nopt,
                    "d_ecr_nomopt": pd(ecr, nopt).tolist(),
                    "d_ecr_clsavg": np.mean([pd(ecr, x) for x in cls if x != ecr],
                                            axis=0).tolist(),
                    "d_w_nomopt": pd(ecrw, nopt, "worst").tolist(),
                    "d_w_clsavg": np.mean([pd(ecrw, x, "worst") for x in cls if x != ecrw],
                                          axis=0).tolist(),
                    "d_b": db, "d_bw": dbw, "d_bn": dbn, "d_bwn": dbwn})
            res["per_tau"]["tau%.2f" % tau] = rows
            # 基线（严格 OOF / 能量排序 / p16）跨折聚合，用于公平比较
            names = sorted({nm for r in rows for nm in r["base"]})
            agg = {}
            for nm in names:
                got = [r["base"][nm] for r in rows if nm in r["base"]]
                agg[nm] = {"n_fold": len(got),
                           "nom": float(np.mean([g["nom"] for g in got])),
                           "q90": float(np.mean([g["q90"] for g in got])),
                           "rob": float(np.mean([g["rob"] for g in got])),
                           "rob_worst": float(np.mean([g["rob_worst"] for g in got]))}
            res.setdefault("base_agg", {})["tau%.2f" % tau] = agg
            res.setdefault("vs_base", {})["tau%.2f" % tau] = {
                nm: {"mean": float(np.mean(np.concatenate([r["d_b"][nm] for r in rows if nm in r["d_b"]]))),
                     "n_fold": sum(nm in r["d_b"] for r in rows),
                     "worst": float(np.mean(np.concatenate([r["d_bw"][nm] for r in rows if nm in r["d_bw"]])))}
                for nm in names if any(nm in r["d_b"] for r in rows)}
            dec = {}
            for nm in names:
                if not any(nm in r["d_bwn"] for r in rows):
                    continue
                pool_ = float(np.mean(np.concatenate([r["d_bwn"][nm] for r in rows if nm in r["d_bwn"]])))
                ecr_ = float(np.mean(np.concatenate([r["d_bw"][nm] for r in rows if nm in r["d_bw"]])))
                dec[nm] = {"pool": pool_, "ecr": ecr_ - pool_, "total": ecr_}
            res.setdefault("decomp", {})["tau%.2f" % tau] = dec
        out[k] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ANA68.json")
    a = ap.parse_args()
    pool = jl("POOL68_f0.json")
    xeval = merge_x("X68")
    res = {"M1_class": m1(pool), "M2_mech": m2(pool), "M3_pros": m3(xeval)}
    json.dump(res, open(os.path.join(DEST, a.out), "w", encoding="utf-8"), ensure_ascii=False)
    for k, v in res["M1_class"].items():
        print("%s 类内：名义跨 %.3f | 稳健均值跨 %.3f | 最差跨 %.3f | ρ(nom,rob) %.2f | 切换 %d/%d"
              " | 切换代价 名义%+.3f 稳健%+.3f"
              % (k, v["mean_nom_span"], v["mean_rob_span"], v["mean_worst_span"],
                 v["mean_rho"], v["n_switch"], len(v["per_fold"]), v["mean_nom_penalty"],
                 v["mean_rob_gain"]))
    for k, v in res["M2_mech"].items():
        print("%s 机制 n=%d rel %.2f%%±%.2f%%  corr %s" % (
            k, v["n"], v["mean_rel_pct"], v["sd_rel_pct"],
            {a1: round(b1, 2) for a1, b1 in v["corr"].items() if not a1.startswith("rank_")}))
    for k, v in res["M3_pros"].items():
        print("%s 公共候选 %d （逐折评估数 %s）" % (k, v["n_common"], v["n_eval"]))
        for tk, rows in v["per_tau"].items():
            dp = np.concatenate([r["d_ecr_nomopt"] for r in rows])
            dc = np.concatenate([r["d_ecr_clsavg"] for r in rows])
            dw = np.concatenate([r["d_w_nomopt"] for r in rows])
            a1, lo1, hi1 = B.boot_ci(dp)
            a2, lo2, hi2 = B.boot_ci(dc)
            b1, lo3, hi3 = B.boot_ci(dw)
            print("  %s  n_class=%.0f  ECRw≠名义最优 %d/%d" %
                  (tk, np.mean([r["n_class"] for r in rows]),
                   sum(not r["same_w"] for r in rows), len(rows)))
            print("      Δrob(ECR−名义最优)   %+.3f [%+.3f,%+.3f]" % (a1, lo1, hi1))
            print("      Δrob(ECR−类内平均)   %+.3f [%+.3f,%+.3f]" % (a2, lo2, hi2))
            print("      Δworst(ECRw−名义最优) %+.3f [%+.3f,%+.3f]" % (b1, lo3, hi3))
            agg = v.get("base_agg", {}).get(tk, {})
            if agg:
                print("      基线（跨折均值 nom/q90/worst）：" + "  ".join(
                    "%s %.3f/%.3f/%.3f(n=%d)" % (nm, g["nom"], g["q90"], g["rob_worst"],
                                                 g["n_fold"]) for nm, g in agg.items()))
                print("      类内平均 nom/q90/worst：%.3f/%.3f/%.3f" % (
                    np.mean([r["cls_avg"]["nom"] for r in rows]),
                    np.mean([r["cls_avg"]["q90"] for r in rows]),
                    np.mean([r["cls_avg"]["rob_worst"] for r in rows])))
            for nm, vb in v.get("vs_base", {}).get(tk, {}).items():
                dv = np.concatenate([r["d_b"][nm] for r in rows if nm in r["d_b"]])
                dwb = np.concatenate([r["d_bw"][nm] for r in rows if nm in r["d_bw"]])
                e1, f1, g1 = B.boot_ci(dv)
                e2, f2, g2 = B.boot_ci(dwb)
                print("      Δ(ECRw−%s) 均值口径 %+.3f [%+.3f,%+.3f] | 最差口径 %+.3f [%+.3f,%+.3f]"
                      " (n=%d 折)" % (nm, e1, f1, g1, e2, f2, g2, vb["n_fold"]))
            # 增益归因：Δ(ECRw−基线) = Δ(候选集名义最优−基线) + Δ(ECRw−候选集名义最优)
            if v.get("decomp", {}).get(tk):
                print("      归因分解（最差口径）：" + " | ".join(
                    "%s 候选集名义最优−基线 %+.3f，ECRw−候选集名义最优 %+.3f，合计 %+.3f"
                    % (nm, d["pool"], d["ecr"], d["total"]) for nm, d in v["decomp"][tk].items()))
            print("      P5 逐折 Δrob(ECR−类内平均): " + "  ".join(
                "%s %+.3f" % (r["fold"], float(np.mean(r["d_ecr_clsavg"]))) for r in rows))
            for r in rows:
                bs = {nm: round(b["rob_worst"], 2) for nm, b in r["base"].items()}
                print("    %s n=%-2d | nomopt %.3f/%.3f/%.3f | ECRw %.3f/%.3f/%.3f | "
                      "ECRq q90 %.3f | 基线worst %s"
                      % (r["fold"], r["n_class"],
                         r["nomopt"]["nom"], r["nomopt"]["q90"], r["nomopt"]["rob_worst"],
                         r["ecrw"]["nom"], r["ecrw"]["q90"], r["ecrw"]["rob_worst"],
                         r["ecrq"]["q90"], bs))


if __name__ == "__main__":
    main()
