# -*- coding: utf-8 -*-
"""R66-C · 边际价值泛化失效的机制分解（四个可证伪通道）。

问题：训练侧测得的区域价值在留出受试者上失效（R65 实测 ρ 从 +0.94 掉到 −0.22）。
四种解释在 R65 被混在一起，本轮分开检验，每条都给出可证伪的判别量：

  M1 估计方差   若只抽少量帧，价值向量本身噪声大到无法排序。
                判别：ρ 随受试者数 n 的增长曲线；n 从 10→全部 时 ρ 是否显著上升并收敛。
  M2 记忆/过拟合 训练侧价值测的是"模型记住了哪些区域"，不是"哪些区域有信息"。
                判别：同一折、同训练集，只改梯度步数（6/30/90 轮）→ ρ(训练侧, OOF) 应随步数下降。
  M3 价值饱和   训练侧误差已经很低（5.7 px vs 留出 9.7 px），边际价值被天花板压平。
                判别：|S|=0 → 2 → 4 的最大边际增益；训练侧应比 OOF 侧更早塌到 0。
  M4 真实区域交互 区域之间的互补性在"见过的受试者"与"没见过的受试者"上结构不同。
                判别：两两交互项 |inter| 是否显著大于受试者级自助噪声；
                若 |inter| ≪ noise ⇒ 价值近似可加，交互不成立，M4 被否证。

产物：r62_out/MECH66.json
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out")


def val(fn, key="value_px"):
    p = os.path.join(DEST, fn)
    if not os.path.exists(p):
        return None
    b = json.load(open(p, encoding="utf-8"))
    return np.array([b[key][str(r)] for r in range(72)]), b


def boot_rho(A, B, ns, reps=300, seed=0):
    """受试者级配对自助：只抽 n 个受试者时价值向量的秩相关分布。"""
    rng = np.random.RandomState(seed)
    out = {}
    for n in ns:
        r = []
        for _ in range(reps):
            ii = rng.randint(0, A.shape[0], min(n, A.shape[0]))
            r.append(spearmanr(A[ii].mean(0), B[ii].mean(0)).correlation)
        out[n] = [float(np.nanmean(r)), float(np.nanpercentile(r, 5)),
                  float(np.nanpercentile(r, 95))]
    return out


def main():
    folds = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["0", "1", "2"])]
    res = {"folds": folds, "M1_variance": {}, "M2_epochs": {}, "M3_saturation": {},
           "M4_interaction": {}}

    for F in folds:
        # ---------- M1：估计方差 ----------
        st = val("VAL66_strict_f%d.json" % F)
        tr = val("VAL66_train_f%d.json" % F)
        lk = val("VAL66_leak_f%d.json" % F)
        if st and tr:
            S, bs_ = st
            T, bt = tr
            ids = np.array(bs_["sub_ids"])
            assert np.array_equal(ids, np.array(bt["sub_ids"]))
            Pa = np.array([bt["per_sub"][str(r)] for r in range(72)]).T
            Pb = np.array([bs_["per_sub"][str(r)] for r in range(72)]).T
            ns = [8, 16, 32, 64, len(ids)]
            res["M1_variance"]["train_vs_strict_f%d" % F] = {
                "rho_full": float(spearmanr(T, S).correlation),
                "n_subj": int(len(ids)),
                "by_n": boot_rho(Pa, Pb, ns)}
            if lk:
                L, bl = lk
                Pl = np.array([bl["per_sub"][str(r)] for r in range(72)]).T
                res["M1_variance"]["leak_vs_strict_f%d" % F] = {
                    "rho_full": float(spearmanr(L, S).correlation),
                    "by_n": boot_rho(Pl, Pb, ns)}
        # ---------- M2：轮次（记忆） ----------
        for ep in ("ep6", "ep90"):
            e = val("VAL66_%s_f%d.json" % (ep, F))
            if e and st:
                res["M2_epochs"]["%s_f%d" % (ep, F)] = float(spearmanr(e[0], st[0]).correlation)
        if tr and st:
            res["M2_epochs"]["train30_f%d" % F] = float(spearmanr(tr[0], st[0]).correlation)
            res["M2_epochs"]["train_mean_px_f%d" % F] = float(tr[0].mean())
        if st:
            res["M2_epochs"]["strict_mean_px_f%d" % F] = float(st[0].mean())

        # ---------- M3：饱和 ----------
        for est in ("train", "strict"):
            p = os.path.join(DEST, "SAT66_%s_f%d.json" % (est, F))
            if not os.path.exists(p):
                continue
            b = json.load(open(p, encoding="utf-8"))
            row = {}
            for k, v in b["ctx"].items():
                marg = np.array(list(v["marg"].values()))
                ps = np.array([v["marg_per_sub"][str(r)] for r in v["marg"]])
                rng = np.random.RandomState(0)
                tops = [np.max(ps[:, i]) for i in rng.randint(0, ps.shape[1], 400)]
                row[k] = {"max": float(marg.max()), "mean": float(marg.mean()),
                          "top_region": int(list(v["marg"])[int(np.argmax(marg))]),
                          "boot_sd_of_max": float(np.std(tops))}
            res["M3_saturation"]["%s_f%d" % (est, F)] = row

        # ---------- M4：交互 ----------
        for est in ("train", "strict"):
            p = os.path.join(DEST, "PAIR66_%s_f%d.json" % (est, F))
            if not os.path.exists(p):
                continue
            b = json.load(open(p, encoding="utf-8"))
            it = np.array(list(b["inter"].values()))
            sg = np.array(list(b["single"].values()))
            res["M4_interaction"]["%s_f%d" % (est, F)] = {
                "n_pairs": int(len(it)), "inter_mean": float(it.mean()),
                "inter_sd": float(it.std()), "inter_max_abs": float(np.abs(it).max()),
                "single_mean": float(sg.mean()), "single_sd": float(sg.std()),
                "ratio_abs_inter_over_single": float(np.abs(it).mean() / max(sg.mean(), 1e-9)),
                "inter": b["inter"], "single": b["single"]}

    # ---------- M3b：跨估计器的边际价值秩相关（直接重测 R65 的 |S|=2 塌陷） ----------
    for F in folds:
        rows = {}
        for est in ("train", "strict", "leak"):
            p = os.path.join(DEST, "SAT66_%s_f%d.json" % (est, F))
            if os.path.exists(p):
                rows[est] = json.load(open(p, encoding="utf-8"))["ctx"]
        pair = {}
        for s_ in ("s2", "s4"):
            for a, b in (("train", "strict"), ("train", "leak"), ("leak", "strict")):
                if a in rows and b in rows and s_ in rows[a] and s_ in rows[b]:
                    ka = sorted(rows[a][s_]["marg"], key=int)
                    kb = sorted(rows[b][s_]["marg"], key=int)
                    if ka == kb:
                        va = np.array([rows[a][s_]["marg"][k] for k in ka])
                        vb = np.array([rows[b][s_]["marg"][k] for k in kb])
                        pair["%s_%s_%s" % (s_, a, b)] = float(spearmanr(va, vb).correlation)
        if pair:
            res.setdefault("M3b_cross_estimator_rho", {})["f%d" % F] = pair

    json.dump(res, open(os.path.join(DEST, "MECH66.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=float)

    # ---- 打印摘要 ----
    print("== M1 估计方差：ρ(训练侧, strict) 随受试者数 ==")
    for k, v in res["M1_variance"].items():
        if k.startswith("train"):
            print("  %-22s ρ_full=%+.3f  " % (k, v["rho_full"])
                  + "  ".join("n=%d:%+.2f[%+.2f,%+.2f]" % (n, a, b_, c)
                              for n, (a, b_, c) in v["by_n"].items()))
    print("== M1b 泄漏：ρ(leak, strict) ==")
    for k, v in res["M1_variance"].items():
        if k.startswith("leak"):
            print("  %-22s ρ_full=%+.3f  " % (k, v["rho_full"])
                  + "  ".join("n=%d:%+.2f" % (n, a) for n, (a, b_, c) in v["by_n"].items()))
    print("== M2 轮次：ρ(训练侧(ep), strict) ==")
    for k in sorted(res["M2_epochs"]):
        if k.startswith("train"):
            print("  %-18s %+.3f" % (k, res["M2_epochs"][k]))
    print("== M3 饱和：最大边际增益 (px) ==")
    for k, v in res["M3_saturation"].items():
        print("  %-14s " % k + "  ".join("%s:%.2f(±%.2f)" % (s, d["max"], d["boot_sd_of_max"])
                                         for s, d in v.items()))
    print("== M3b 跨估计器边际价值秩相关（|S|=2/4） ==")
    for F, d in res.get("M3b_cross_estimator_rho", {}).items():
        print("  %s  " % F + "  ".join("%s:%+.3f" % (k, v) for k, v in d.items()))
    print("== M4 交互 ==")
    for k, v in res["M4_interaction"].items():
        print("  %-14s |inter|均值 %.2f  sd %.2f  max %.2f  单区均值 %.2f  比 %.2f"
              % (k, abs(v["inter_mean"]), v["inter_sd"], v["inter_max_abs"],
                 v["single_mean"], v["ratio_abs_inter_over_single"]))


if __name__ == "__main__":
    main()
