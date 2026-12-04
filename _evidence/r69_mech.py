# -*- coding: utf-8 -*-
r"""R69 · T3 纵向不对称的机制与可预测代理。

1) 现象：在干净候选池上重测方向不对称（相对增幅差），按 k 与折报告；
2) 证伪：压力场能量落差能否解释方向差；
3) 分解：单区有限差分给出的逐区域损伤 w(r,±1)；
4) 代理：用**标签无关**特征线性预测 w，留一折外推，报 R² 与秩相关；
5) 可加性：Σ w 与布局内实测损伤的对比。
"""
import json
import re
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DEST = os.path.join(HERE, "r62_out")
KS = ["k4", "k6", "k8", "k12", "k16"]
PERT = ["sh+1_+0", "sh-1_+0", "sh+0_+1", "sh+0_-1", "nz0.20"]


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_e():
    return {int(re.search(r"_f(\d+)\.json$", n).group(1)): jl(os.path.join(DEST, n)) for n in sorted(os.listdir(DEST))
            if n.startswith("E69_f") and n.endswith(".json") and re.search(r"_f\d+\.json$", n)}


def load_r():
    return {int(re.search(r"_f(\d+)\.json$", n).group(1)): jl(os.path.join(DEST, n)) for n in sorted(os.listdir(DEST))
            if n.startswith("REG69_f") and n.endswith(".json") and re.search(r"_f\d+\.json$", n)}


def affinity_vecs():
    R = jl(os.path.join(DEST, "REGION67.json"))
    JN, regs = R["joint_names"], R["regions"]
    V = []
    for r in range(72):
        v = np.zeros(len(JN))
        for nm, f in zip(regs[str(r)]["top3"], regs[str(r)]["top3_frac"]):
            v[JN.index(nm)] = f
        V.append(v / (np.linalg.norm(v) + 1e-12))
    return np.array(V), regs


def rel(x, base):
    return (x - base) / base * 100.0


def main():
    E, RG = load_e(), load_r()
    out = {}
    if not E:
        print("E69 未就绪")
        return
    AFF, regs = affinity_vecs()

    # ---------------- 1) 方向不对称（干净池，评估侧）
    asym = {}
    ASYM_ALL, ENG_ALL = {}, []
    for ktag in KS:
        per_fold, allr = [], []
        for F in sorted(E):
            if ktag not in E[F]["k"]:
                continue
            rows = []
            for c in E[F]["k"][ktag]["full"]:
                T, nom = c["T"], c["T"]["nom"]["err"]
                up = rel(T["sh-1_+0"]["err"], nom)   # 行号−1 = 向足侧
                dn = rel(T["sh+1_+0"]["err"], nom)   # 行号+1 = 向头侧
                lay = [int(x) for x in c["layout"]]
                rr = [divmod(r, 6)[0] for r in lay]
                rows.append({"asym": up - dn, "up": up, "dn": dn,
                             "row": float(np.mean(rr)),
                             "frac_top": float(np.mean([1 if 5 <= x <= 6 else 0 for x in rr])),
                             "frac_low": float(np.mean([1 if x >= 9 else 0 for x in rr])),
                             "patches": c["geom"]["patches"], "nom": nom})
            allr += rows
            per_fold.append({"fold": F, "n": len(rows),
                             "asym_mean": float(np.mean([r["asym"] for r in rows])),
                             "frac_pos": float(np.mean([1 if r["asym"] > 0 else 0 for r in rows])),
                             "up_mean": float(np.mean([r["up"] for r in rows])),
                             "dn_mean": float(np.mean([r["dn"] for r in rows]))})
        if not allr:
            continue
        a = np.array([r["asym"] for r in allr], float)
        A = {"per_fold": per_fold, "n": len(a), "asym_mean": float(a.mean()),
             "asym_sd": float(a.std()), "frac_pos": float((a > 0).mean()),
             "sign_consistent_folds": int(sum(1 for pf in per_fold if pf["asym_mean"] > 0)),
             "n_fold": len(per_fold),
             "up_mean": float(np.mean([r["up"] for r in allr])),
             "dn_mean": float(np.mean([r["dn"] for r in allr]))}
        A["corr"] = {}
        for nm in ("row", "frac_top", "frac_low", "patches", "nom"):
            x = np.array([r[nm] for r in allr], float)
            m = np.isfinite(x)
            A["corr"][nm] = float(np.corrcoef(x[m], a[m])[0, 1])
        asym[ktag] = A
        ASYM_ALL[ktag] = allr
    out["asym"] = asym
    # 合并 + 控制 k 的 OLS
    if ASYM_ALL:
        a_, r_, kk_ = [], [], []
        for ki, ktag in enumerate(KS):
            for r in ASYM_ALL.get(ktag, []):
                a_.append(r["asym"]); r_.append(r["row"]); kk_.append(ki)
        a_, r_, kk_ = (np.array(v, float) for v in (a_, r_, kk_))
        X = np.column_stack([np.ones(len(a_)), r_] + [(kk_ == i).astype(float)
                                                     for i in range(1, len(KS))])
        beta, *_ = np.linalg.lstsq(X, a_, rcond=None)
        pred = X @ beta
        r2 = 1 - ((a_ - pred) ** 2).sum() / ((a_ - a_.mean()) ** 2).sum()
        out["merged"] = {"n": int(len(a_)), "corr_row": float(np.corrcoef(r_, a_)[0, 1]),
                         "beta_row_per_row": float(beta[1]), "r2": float(r2)}
        print("  [合并] n=%d  corr(asym,行号)=%+.3f  控制 k 后 %+0.3f pp/行  R²=%.3f"
              % (len(a_), out["merged"]["corr_row"], beta[1], r2))

    # ---------------- 2) 能量落差能否解释方向差
    eg = {}
    if RG:
        for ktag in KS:
            rows = []
            for F in sorted(set(E) & set(RG)):
                if ktag not in E[F]["k"]:
                    continue
                feats = {int(r): v["feat"] for r, v in RG[F]["regions"].items()}
                for c in E[F]["k"][ktag]["full"]:
                    lay = [int(x) for x in c["layout"]]
                    e0 = sum(feats[r]["energy"] for r in lay)
                    du = dd = 0.0
                    ok = True
                    for r in lay:
                        i, j = divmod(r, 6)
                        if i - 1 < 0 or i + 1 >= 12:
                            ok = False
                            break
                        du += feats[(i - 1) * 6 + j]["energy"] - feats[r]["energy"]
                        dd += feats[(i + 1) * 6 + j]["energy"] - feats[r]["energy"]
                    if not ok:
                        continue
                    nom = c["T"]["nom"]["err"]
                    rows.append((rel(c["T"]["sh-1_+0"]["err"], nom)
                                 - rel(c["T"]["sh+1_+0"]["err"], nom),
                                 du / e0 * 100, dd / e0 * 100))
            if len(rows) > 10:
                M = np.array(rows, float)
                eg[ktag] = {"n": len(rows),
                            "corr_asym_dE_feet": float(np.corrcoef(M[:, 0], M[:, 1])[0, 1]),
                            "corr_asym_dE_head": float(np.corrcoef(M[:, 0], M[:, 2])[0, 1]),
                            "corr_asym_dEdiff": float(np.corrcoef(M[:, 0], M[:, 1] - M[:, 2])[0, 1]),
                            "dE_feet_mean": float(M[:, 1].mean()),
                            "dE_head_mean": float(M[:, 2].mean())}
                ENG_ALL.append(M)
    out["energy_test"] = eg
    if ENG_ALL:
        Mall = np.vstack(ENG_ALL)
        xd = Mall[:, 1] - Mall[:, 2]
        sl, ic = np.polyfit(xd, Mall[:, 0], 1)
        out["merged_energy"] = {"n": int(len(Mall)),
                                "corr": float(np.corrcoef(xd, Mall[:, 0])[0, 1]),
                                "slope": float(sl), "intercept": float(ic)}
        print("  [合并] n=%d  corr(asym, ΔE差)=%+.3f  asym = %+.2f %+.3f·ΔE差"
              % (len(Mall), out["merged_energy"]["corr"], ic, sl))

    # ---------------- 3/4) 逐区域损伤与代理
    if RG:
        recs = []
        for F in sorted(RG):
            for r, v in RG[F]["regions"].items():
                r = int(r)
                f, base = v["feat"], v["D"]["nom"]
                i, j = f["row"], f["col"]
                for tag, nb, dr in (("up", f["e_up"], -1), ("dn", f["e_dn"], 1)):
                    val = v["D"].get(tag)
                    if val is None:
                        continue
                    i2 = i + dr
                    aff = 1 - float(AFF[r] @ AFF[i2 * 6 + j])
                    feat = [1.0, f["energy"] / 1000.0,
                            (nb - f["energy"]) / 1000.0 if nb is not None else 0.0,
                            (f["energy"] - f["nb_mean"]) / 1000.0,
                            i / 11.0, j / 5.0, f["area"] / 200.0, aff,
                            1.0 if dr < 0 else 0.0]
                    recs.append({"F": F, "r": r, "tag": tag,
                                 "y": rel(val, base), "x": feat})
        loo = {}
        for tag in ("up", "dn"):
            sub = [x for x in recs if x["tag"] == tag]
            if len(sub) < 30:
                continue
            X = np.array([x["x"] for x in sub], float)
            y = np.array([x["y"] for x in sub], float)
            Fs = np.array([x["F"] for x in sub])
            r2s, rhos = [], []
            for F in sorted(set(Fs)):
                tr, te = Fs != F, Fs == F
                if tr.sum() < 30 or te.sum() < 10:
                    continue
                beta, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
                pr = X[te] @ beta
                ss = np.sum((y[te] - y[te].mean()) ** 2)
                r2s.append(1 - np.sum((y[te] - pr) ** 2) / ss if ss > 0 else np.nan)
                rhos.append(float(np.corrcoef(pr, y[te])[0, 1]))
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            r2_in = 1 - np.sum((y - X @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
            loo[tag] = {"n": int(len(y)), "y_mean_pct": float(y.mean()), "y_sd_pct": float(y.std()),
                        "R2_lofo_mean": float(np.nanmean(r2s)),
                        "R2_lofo_per_fold": [None if np.isnan(x) else float(x) for x in r2s],
                        "rho_lofo_mean": float(np.nanmean(rhos)),
                        "R2_in_sample": float(r2_in),
                        "beta": [float(b) for b in beta],
                        "beta_names": ["const", "energy/1e3", "grad_to_nb/1e3",
                                       "e_minus_nbmean/1e3", "row", "col", "area", "sem_aff_dist",
                                       "is_feet_ward"]}
        out["proxy_regional"] = loo

    # ---------------- 5) 可加性（单区 Σ vs 布局内实测）
    if RG:
        add = []
        for F in sorted(RG):
            for ref in RG[F].get("refs", []):
                d = {}
                for side in ("D", "T"):
                    blk = ref[side]
                    nom = blk["nom"]
                    s = {"up": 0.0, "dn": 0.0}
                    n = {"up": 0, "dn": 0}
                    for r, row in blk["per_region"].items():
                        for tag in ("up", "dn"):
                            if row[tag] is None:
                                continue
                            s[tag] += rel(row[tag], nom)
                            n[tag] += 1
                    d[side] = {tag: (s[tag] if n[tag] else None) for tag in ("up", "dn")}
                add.append({"fold": F, "layout": ref["layout"], "sum_inlayout": d["D"],
                            "sum_inlayout_eval": d["T"]})
        # 单区 Σ（同布局区域）预测
        for a in add:
            lay = [int(x) for x in a["layout"]]
            pu = pd = 0.0
            for r in lay:
                v = RG[a["fold"]]["regions"].get(str(r))
                if not v:
                    continue
                i, j = divmod(r, 6)
                if i - 1 >= 0 and v["D"].get("up") is not None:
                    pu += rel(v["D"]["up"], v["D"]["nom"])
                if i + 1 < 12 and v["D"].get("dn") is not None:
                    pd += rel(v["D"]["dn"], v["D"]["nom"])
            a["sum_single_region"] = {"up": pu, "dn": pd}
        out["additivity"] = add

    json.dump(out, open(os.path.join(DEST, "MECH69.json"), "w", encoding="utf-8"),
              ensure_ascii=False)

    print("== 方向不对称（相对 %% ；正 = 向足侧更贵）==")
    for ktag, A in asym.items():
        print("  %-4s n=%3d  asym %+.2f±%.2f pp | 同号折 %d/%d | 正比例 %.0f%% "
              "| corr(row)=%+.2f corr(frac_top)=%+.2f corr(nom)=%+.2f"
              % (ktag, A["n"], A["asym_mean"], A["asym_sd"], A["sign_consistent_folds"],
                 A["n_fold"], 100 * A["frac_pos"], A["corr"]["row"], A["corr"]["frac_top"],
                 A["corr"]["nom"]))
    if eg:
        print("\n== 能量落差解释（负相关 = 能量解释方向相反）==")
        for ktag, v in eg.items():
            print("  %-4s n=%3d  corr(asym,ΔE_足)=%+.2f  corr(asym,ΔE_头)=%+.2f  "
                  "corr(asym,Δ差)=%+.2f  ΔE_足 %+.1f%% / ΔE_头 %+.1f%%"
                  % (ktag, v["n"], v["corr_asym_dE_feet"], v["corr_asym_dE_head"],
                     v["corr_asym_dEdiff"], v["dE_feet_mean"], v["dE_head_mean"]))
    if out.get("proxy_regional"):
        print("\n== 逐区域损伤代理（留一折外推）==")
        for tag, v in out["proxy_regional"].items():
            print("  %-2s n=%3d  y=%+.2f%% (sd %.2f)  R²_LOFO=%+.3f  ρ=%+.3f  (in-sample %+.3f)"
                  % (tag, v["n"], v["y_mean_pct"], v["y_sd_pct"], v["R2_lofo_mean"],
                     v["rho_lofo_mean"], v["R2_in_sample"]))
    if out.get("additivity"):
        print("\n== 可加性（单区 Σ vs 布局内实测，单位 %%）==")
        for a in out["additivity"][:6]:
            print("  f%d %s  足侧: 单区Σ %+.1f / 布局内 %+.1f | 头侧: 单区Σ %+.1f / 布局内 %+.1f"
                  % (a["fold"], a["layout"], a["sum_single_region"]["up"],
                     a["sum_inlayout"]["up"] or 0, a["sum_single_region"]["dn"],
                     a["sum_inlayout"]["dn"] or 0))
    print("\nsaved MECH69.json")


if __name__ == "__main__":
    main()
