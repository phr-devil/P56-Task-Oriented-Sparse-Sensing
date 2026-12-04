# -*- coding: utf-8 -*-
r"""R69 · T2 可靠性优化空间的分解（无泄漏口径）。

对每个 k、每折 F：
  设计侧（严格嵌套）给出 D_nom 与 D_{mean,worst}；评估侧（留出折）给出 T_*。
  类 = {c : D_nom ≤ min D_nom + τ}（**只用设计侧**）。

四个量：
  ceiling   = 评估侧 oracle 稳健最优（池内最好）− 评估侧 oracle 名义最优
              ⇒ 同样名义水平下可靠性最多能换到多少（用评估侧标签=上界，仅作标尺）
  achieved  = ECR-w − 名义最优（评估侧配对）⇒ 算法实际收益
  gen_loss  = 设计侧同口径差值 − 评估侧差值 ⇒ 泛化损失
  left      = oracle − ECR-w ⇒ 池内还剩多少没被算法拿到

另报：设计侧/评估侧的秩相关（D 能否预测 T）、τ 敏感性。
"""
import json
import re
import os
import sys
import itertools

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r68_lib as B                 # noqa: E402

DEST = os.path.join(HERE, "r62_out")
KS = ["k4", "k6", "k8", "k12", "k16"]
PERT = ["sh+1_+0", "sh-1_+0", "sh+0_+1", "sh+0_-1", "nz0.20"]


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load():
    return {int(re.search(r"_f(\d+)\.json$", n).group(1)): jl(os.path.join(DEST, n))
            for n in sorted(os.listdir(DEST))
            if n.startswith("E69_f") and n.endswith(".json") and re.search(r"_f\d+\.json$", n)}


def agg(blk, mode="mean"):
    """单布局在评估侧/设计侧的聚合误差（跨扰动）。"""
    v = [blk[c]["err"] for c in PERT if c in blk]
    return float(np.mean(v)) if mode == "mean" else float(np.max(v))


def persub(blk, mode="mean"):
    """逐受试者跨扰动聚合，供配对自助。"""
    M = np.vstack([np.array([np.nan if x is None else x for x in blk[c]["per_sub"]], float)
                   for c in PERT if c in blk])
    return np.nanmean(M, 0) if mode == "mean" else np.nanmax(M, 0)


def main():
    E = load()
    out = {"tau": 0.25, "k": {}, "tau_sens": {}}
    if not E:
        print("E69 尚未就绪")
        return

    for ktag in KS:
        k = int(ktag[1:])
        rec = {"per_fold": [], "summary": {}}
        for F, d in E.items():
            if ktag not in d["k"]:
                continue
            blk = d["k"][ktag]
            full = blk["full"]
            pool = blk["pool"]
            Dn = np.array([c["D"]["nom"]["err"] for c in full])
            Tn = np.array([c["T"]["nom"]["err"] for c in full])
            Dw = np.array([agg(c["D"], "worst") for c in full])
            Tw = np.array([agg(c["T"], "worst") for c in full])
            Dm = np.array([agg(c["D"], "mean") for c in full])
            Tm = np.array([agg(c["T"], "mean") for c in full])
            best_d = Dn.min()
            cls = np.where(Dn <= best_d + 0.25)[0]
            if len(cls) < 2:
                cls = np.argsort(Dn)[:2]
            i_nomopt = int(np.argmin(Dn))
            i_ecrw = int(cls[np.argmin(Dw[cls])])
            i_ecrm = int(cls[np.argmin(Dm[cls])])
            i_orc_nom = int(np.argmin(Tn))
            i_orc_w = int(np.argmin(Tw))
            r = {"fold": F, "n_pool": len(pool), "n_full": len(full), "n_class": int(len(cls)),
                 "idx": {"nomopt": i_nomopt, "ecrw": i_ecrw, "ecrm": i_ecrm,
                         "orc_nom": i_orc_nom, "orc_w": i_orc_w},
                 "T": {"nomopt": {"nom": Tn[i_nomopt], "worst": Tw[i_nomopt], "mean": Tm[i_nomopt]},
                       "ecrw": {"nom": Tn[i_ecrw], "worst": Tw[i_ecrw], "mean": Tm[i_ecrw]},
                       "ecrm": {"nom": Tn[i_ecrm], "worst": Tw[i_ecrm], "mean": Tm[i_ecrm]},
                       "orc_nom": {"nom": Tn[i_orc_nom], "worst": Tw[i_orc_nom]},
                       "orc_w": {"nom": Tn[i_orc_w], "worst": Tw[i_orc_w]}},
                 "D": {"nomopt": {"nom": Dn[i_nomopt], "worst": Dw[i_nomopt]},
                       "ecrw": {"nom": Dn[i_ecrw], "worst": Dw[i_ecrw]}},
                 # 配对差（评估侧，逐受试者）
                 "d_T_ecrw_nomopt_w": (persub(full[i_ecrw]["T"], "worst")
                                       - persub(full[i_nomopt]["T"], "worst")).tolist(),
                 "d_T_ecrw_nomopt_m": (persub(full[i_ecrw]["T"], "mean")
                                       - persub(full[i_nomopt]["T"], "mean")).tolist(),
                 "d_T_ecrm_nomopt_m": (persub(full[i_ecrm]["T"], "mean")
                                       - persub(full[i_nomopt]["T"], "mean")).tolist(),
                 "d_D_ecrw_nomopt_w": float(Dw[i_ecrw] - Dw[i_nomopt]),
                 "rank_corr_DT_worst": float(np.corrcoef(
                     np.argsort(np.argsort(Dw)), np.argsort(np.argsort(Tw)))[0, 1]),
                 "rank_corr_DT_nom": float(np.corrcoef(
                     np.argsort(np.argsort(Dn)), np.argsort(np.argsort(Tn)))[0, 1]),
                 "patches": {"ecrw": full[i_ecrw]["geom"]["patches"],
                             "nomopt": full[i_nomopt]["geom"]["patches"]}}
            # 池级 oracle（评估侧，含未补评扰动的候选：只用名义）
            r["pool_oracle_nom"] = float(min(c["T_nom"] for c in pool))
            r["pool_best_design_nom"] = float(min(c["D_nom"] for c in pool))
            rec["per_fold"].append(r)

        if not rec["per_fold"]:
            continue
        pf = rec["per_fold"]
        # 汇总
        def mean_of(fn):
            v = [fn(r) for r in pf]
            return float(np.mean(v))
        d_w = np.concatenate([np.array(r["d_T_ecrw_nomopt_w"], float) for r in pf])
        d_m = np.concatenate([np.array(r["d_T_ecrw_nomopt_m"], float) for r in pf])
        d_mm = np.concatenate([np.array(r["d_T_ecrm_nomopt_m"], float) for r in pf])
        a1, l1, h1 = B.boot_ci(d_w)
        a2, l2, h2 = B.boot_ci(d_m)
        a3, l3, h3 = B.boot_ci(d_mm)
        md = B.mdd(d_w, m=1)
        md55 = B.mdd(d_w, m=55)
        rec["summary"] = {
            "n_fold": len(pf),
            "ceiling_worst": mean_of(lambda r: r["T"]["orc_w"]["worst"] - r["T"]["orc_nom"]["worst"]),
            "ceiling_mean": mean_of(lambda r: r["T"]["ecrw"]["nom"] * 0 + 0) if False else None,
            "achieved_worst_px": a1, "achieved_worst_ci": [l1, h1],
            "achieved_mean_px": a2, "achieved_mean_ci": [l2, h2],
            "ecrm_mean_px": a3, "ecrm_mean_ci": [l3, h3],
            "gen_loss_worst_px": mean_of(lambda r: r["d_D_ecrw_nomopt_w"])
            - mean_of(lambda r: r["T"]["ecrw"]["worst"] - r["T"]["nomopt"]["worst"]),
            "left_on_table_px": mean_of(lambda r: r["T"]["ecrw"]["worst"] - r["T"]["orc_w"]["worst"]),
            "nominal_cost_px": mean_of(lambda r: r["T"]["ecrw"]["nom"] - r["T"]["nomopt"]["nom"]),
            "rank_corr_DT": mean_of(lambda r: r["rank_corr_DT_worst"]),
            "n_class_mean": mean_of(lambda r: r["n_class"]),
            "se_worst": md["se"], "mdd_m1": md["mdd_m1"], "mdd_m55": md55["mdd"],
        }
        out["k"][ktag] = rec

    # τ 敏感性：换阈值重算 achieved
    for tau in (0.15, 0.25, 0.40, 0.60, 1.00):
        blk = {}
        for ktag in KS:
            if ktag not in out["k"]:
                continue
            diffs, ncls = [], []
            for F, d in E.items():
                if ktag not in d["k"]:
                    continue
                full = d["k"][ktag]["full"]
                Dn = np.array([c["D"]["nom"]["err"] for c in full])
                Dw = np.array([agg(c["D"], "worst") for c in full])
                Tw = np.array([agg(c["T"], "worst") for c in full])
                cls = np.where(Dn <= Dn.min() + tau)[0]
                ncls.append(len(cls))
                i_n = int(np.argmin(Dn))
                i_e = int(cls[np.argmin(Dw[cls])])
                diffs.append(Tw[i_e] - Tw[i_n])
            blk[ktag] = {"achieved_worst_px": float(np.mean(diffs)), "n_class": float(np.mean(ncls))}
        out["tau_sens"]["tau%.2f" % tau] = blk

    json.dump(out, open(os.path.join(DEST, "SPACE69.json"), "w", encoding="utf-8"),
              ensure_ascii=False)

    # ---------------- 打印
    print("k     n_cls  ceiling  achieved(worst)      CI            gen_loss  left  nom_cost  ρ(D,T)  patches")
    for ktag in KS:
        s = out["k"].get(ktag, {}).get("summary")
        if not s:
            continue
        print("%-4s %5.1f  %+6.3f  %+7.3f [%+.3f,%+.3f]  %+7.3f  %+6.3f  %+7.3f  %+.2f   %.1f→%.1f"
              % (ktag, s["n_class_mean"], s["ceiling_worst"], s["achieved_worst_px"],
                 s["achieved_worst_ci"][0], s["achieved_worst_ci"][1], s["gen_loss_worst_px"],
                 s["left_on_table_px"], s["nominal_cost_px"], s["rank_corr_DT"],
                 np.mean([r["patches"]["nomopt"] for r in out["k"][ktag]["per_fold"]]),
                 np.mean([r["patches"]["ecrw"] for r in out["k"][ktag]["per_fold"]])))
    print("\nτ 敏感性（achieved, worst 口径；括号内为类大小）：")
    for tk, blk in out["tau_sens"].items():
        print("  %s  " % tk + "  ".join("%s %+.3f(%4.1f)" % (kk, v["achieved_worst_px"], v["n_class"])
                                        for kk, v in blk.items()))
    print("\nsaved SPACE69.json")


if __name__ == "__main__":
    main()
