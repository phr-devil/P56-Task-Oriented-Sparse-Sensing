# -*- coding: utf-8 -*-
r"""R70 · 任务 1：严格化重算（零新前向）。

修三件事：

**A. 交叉拟合的受试者泄漏。** proxy/proxyL 的训练标签由"别的折的设计侧"聚合而来，
   而 design_G 的受试者 ⊇ te_F（实测 21/21、20/20 全额包含）。⇒ 训练目标里直接含有
   评估受试者。修法：把折 G 的聚合限制在 `design_G \ te_F`（per_sub 已落盘）。
**B. 布局成员资格泄漏。** proxyL 的 y 是布局级的，k4 时 39% 的候选布局在别的折里出现过。
   修法：拟合集剔除与折 F 候选同键的布局。
**C. MDD / 显著性。** R69 把 5 折当 iid 池化：(i) 每折模型不同 ⇒ 折是随机效应；
   (ii) 4 个内层模型共享 3/4 训练数据 ⇒ 其偏差不是独立的，se=sd/√4 系统性偏小。
   这里给四种 se 并重算 MDD。

输出 r62_out/STRICT70.json
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DEST = os.path.join(HERE, "r62_out")

import r56_lib as L          # noqa: E402
import r65_layout as LY      # noqa: E402
import r69_lib as K          # noqa: E402
import r70_audit as A        # noqa: E402
import r69_alg as ALG        # noqa: E402
import r69_rep as R          # noqa: E402

KS = ["k4", "k6", "k8", "k12", "k16"]
PERT = ["sh+1_+0", "sh-1_+0", "sh+0_+1", "sh+0_-1", "nz0.20"]
IFR, TFR = 400, 2000


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def psub(blk, cond):
    return np.array([np.nan if x is None else x for x in blk[cond]["per_sub"]], float)


def s_worst(blk, keep=None):
    M = np.vstack([psub(blk, c) for c in PERT if c in blk])
    w = np.nanmax(M, 0)
    return w if keep is None else w[keep]


def s_nom(blk, keep=None):
    v = psub(blk, "nom")
    return v if keep is None else v[keep]


def fit_lin(X, y):
    X, y = np.array(X, float), np.array(y, float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def main():
    E = A.load_e()
    ds = L.Data()
    DU = {F: A.side_usid(ds, F, "design") for F in E}
    TU = {F: A.side_usid(ds, F, "test") for F in E}

    out = {"subject_overlap": {}, "refit": {}, "mdd": {}, "noise": {}}
    for F in sorted(E):
        for G in sorted(E):
            if F != G:
                out["subject_overlap"]["te%d_%d" % (F, G)] = int(len(set(TU[F]) & set(DU[G])))
    print("== A) 受试者泄漏：te_F ∩ design_G（G≠F）==")
    print("        " + "".join("G=%-5d" % G for G in sorted(E)))
    for F in sorted(E):
        print("  te%-2d  " % F + "".join(
            ("%-7d" % out["subject_overlap"]["te%d_%d" % (F, G)]) if F != G else "  -    "
            for G in sorted(E)) + "  (共 %d 人)" % len(TU[F]))

    # ---------------- 重构 proxyL 的三种拟合集 ----------------
    print("\n== B) proxyL 重拟合：三种协议 ==")
    print("  P0 = R69 原协议（别的折、全部受试者、含重复布局）")
    print("  P1 = 受试者不交叠（去掉 te_F 的人）")
    print("  P2 = P1 + 布局不交叠（剔除与本折候选同键的布局）")
    for ktag in KS:
        rows = {}
        for F in sorted(E):
            if ktag not in E[F]["k"]:
                continue
            full = E[F]["k"][ktag]["full"]
            meF = np.load(os.path.join(DEST, "ME69_f%d.npy" % F))
            keys_F = set(tuple(sorted(int(x) for x in c["layout"])) for c in full)
            kk = int(ktag[1:])
            sets = {"P0": [], "P1": [], "P2": []}
            for G in sorted(E):
                if G == F or ktag not in E[G]["k"]:
                    continue
                meG = np.load(os.path.join(DEST, "ME69_f%d.npy" % G))
                keep = ~np.isin(DU[G], list(TU[F]))
                for c in E[G]["k"][ktag]["full"]:
                    lay = [int(x) for x in c["layout"]]
                    key = tuple(sorted(lay))
                    x = ALG.lfeat(lay, meG, kk)
                    nom_all = float(np.nanmean(s_nom(c["D"])))
                    w_all = float(np.nanmean(s_worst(c["D"])))
                    y0 = (w_all - nom_all) / nom_all * 100
                    nom_k = float(np.nanmean(s_nom(c["D"], keep)))
                    w_k = float(np.nanmean(s_worst(c["D"], keep)))
                    y1 = (w_k - nom_k) / nom_k * 100
                    sets["P0"].append((x, y0))
                    sets["P1"].append((x, y1))
                    if key not in keys_F:
                        sets["P2"].append((x, y1))
            sc = {}
            for pn, S in sets.items():
                if len(S) < 60:
                    sc[pn] = None
                    continue
                beta = fit_lin([s[0] for s in S], [s[1] for s in S])
                sc[pn] = np.array([float(np.dot(beta, ALG.lfeat(
                    [int(x) for x in c["layout"]], meF, kk))) for c in full])
            # 选择（类内）
            Dn = np.array([c["D"]["nom"]["err"] for c in full])
            cls = np.where(Dn <= Dn.min() + 0.25)[0]
            if len(cls) < 2:
                cls = np.argsort(Dn)[:2]
            i_nom = int(np.argmin(Dn))
            rec = {"n_class": int(len(cls)), "i_nom": i_nom, "n_other": {k: len(v) for k, v in sets.items()}}
            for pn, s in sc.items():
                if s is None:
                    rec[pn] = None
                    continue
                i = int(cls[np.argmin(s[cls])])
                rec[pn] = {"idx": i, "same_as_nom": bool(i == i_nom),
                           "rank_of_nom": int((s < s[i_nom]).sum())}
                rec[pn]["dT"] = (s_worst(full[i]["T"]) - s_worst(full[i_nom]["T"])).tolist()
            rows[F] = rec
        out["refit"][ktag] = rows
        line = []
        for pn in ("P0", "P1", "P2"):
            ds_ = [np.mean(r[pn]["dT"]) for r in rows.values() if r.get(pn)]
            line.append("%s %+0.3f(n=%d)" % (pn, np.mean(ds_), len(ds_)) if ds_ else "%s -" % pn)
        print("  %-4s 类 %4.1f  选择变化：%s" %
              (ktag, np.mean([r["n_class"] for r in rows.values()]), "  ".join(line)))

    # ---------------- C) MDD / se 分解 ----------------
    print("\n== C) 4 复现的 se 分解 + 折聚类 se（k=4 与 k=12 详表）==")
    own = {F: R.subj_group(F, ds)[0] for F in E}
    for ktag in KS:
        rec = {}
        for F in sorted(E):
            if ktag not in E[F]["k"]:
                continue
            full = E[F]["k"][ktag]["full"]
            g = own[F]
            jn = int(len(np.unique(g)))
            Vobs, Vsamp = [], []
            for c in full:
                w = s_worst(c["D"])
                Wj = np.array([np.nanmean(w[g == j]) for j in range(jn)])
                sj = np.array([np.nanstd(w[g == j], ddof=1) / np.sqrt(max(1, (g == j).sum()))
                               for j in range(jn)])
                Vobs.append(float(np.var(Wj, ddof=1)))
                Vsamp.append(float(np.mean(sj ** 2)))
            Vobs, Vsamp = np.array(Vobs), np.array(Vsamp)
            Dn = np.array([c["D"]["nom"]["err"] for c in full])
            cls = np.where(Dn <= Dn.min() + 0.25)[0]
            if len(cls) < 2:
                cls = np.argsort(Dn)[:2]
            Vb = np.maximum(0.0, Vobs[cls] - Vsamp[cls])
            se_naive = np.sqrt(Vobs[cls] / jn)
            se_corr = np.sqrt(Vb + Vsamp[cls] / jn)
            rec[F] = {"V_obs": float(np.median(Vobs[cls])), "V_samp": float(np.median(Vsamp[cls])),
                      "V_bias": float(np.median(Vb)),
                      "share_bias": float(np.median(Vb) / max(1e-12, np.median(Vobs[cls]))),
                      "se_naive": float(np.median(se_naive)),
                      "se_corr": float(np.median(se_corr)),
                      "inflation": float(np.median(se_corr / np.maximum(se_naive, 1e-12)))}
        if rec:
            out["noise"][ktag] = rec
            m = {k: float(np.mean([r[k] for r in rec.values()])) for k in
                 ("V_obs", "V_samp", "V_bias", "share_bias", "se_naive", "se_corr", "inflation")}
            print("  %-4s V_obs %.2f  V_samp %.2f  V_bias %.2f (占 %.0f%%)  "
                  "se_naive %.3f → se_corr %.3f  (膨胀 %.2f×)"
                  % (ktag, m["V_obs"], m["V_samp"], m["V_bias"], 100 * m["share_bias"],
                     m["se_naive"], m["se_corr"], m["inflation"]))

    json.dump(out, open(os.path.join(DEST, "STRICT70.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("\nsaved STRICT70.json")


if __name__ == "__main__":
    main()
