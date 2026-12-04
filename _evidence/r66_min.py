# -*- coding: utf-8 -*-
"""R66-D · 目标精度约束下的最小读出 + 关节级价值 + 稳健布局。

输入（全部是既有产物，不重训）：
  XEVAL66_f{F}.json   r65_xeval.py 的交叉评估（需 --save-frames）
  VAL66_*_f{F}.json   单区域价值向量与逐关节分解

三件事：
 1) 最小读出：k*(ε) = min{k : err(k) ≤ ε}，同时对 ε 做受试者级稳健版本
    k*_rob(ε) = min{k : Q90_受试者误差(k) ≤ ε}。给出"要打到 ε 精度，最少贴几个区域"。
 2) 关节级价值：V[j,r] = ej_none[j] − ej1[r][j]，看价值是否集中在少数关节/区域；
    由此导出两个**静态**（无需贪心）序列：
      riskw  ：按 Σ_j (ej_none[j]/Σ) · V[j,r] 排序（难度加权）
      minimax：贪心最大化 min_j (V[j,r]/ej_none[j])（最差关节的相对改善）
 3) 稳健布局：比较各序列在受试者级 Q90 / 最差受试者上的表现——均值最优 ≠ 稳健最优。

产物：r62_out/MIN66_f{F}.json
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import curve_fit

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out")
EPS = [16.0, 14.0, 12.0, 10.0, 9.0, 8.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--xeval", default="XEVAL66_f%d.json")
    ap.add_argument("--val", default="VAL66_strict_f%d.json")
    ap.add_argument("--ks", default="1,2,3,4,5,6,8,10,12")
    a = ap.parse_args()
    KS = [int(x) for x in a.ks.split(",")]

    for F in [int(x) for x in a.folds.split(",")]:
        px = os.path.join(DEST, a.xeval % F)
        pv = os.path.join(DEST, a.val % F)
        if not os.path.exists(px):
            print("[skip f%d] 缺 %s" % (F, os.path.basename(px)))
            continue
        X = json.load(open(px, encoding="utf-8"))
        KS = sorted(int(k[1:]) for k in X["eval"])
        res0 = {"ks": KS}
        subj = np.array(X["subj"])
        us = np.unique(subj)
        res = {"fold": F, "n_eval": X["n_eval"], "n_subj": int(len(us)),
               "frame_mode": X.get("frame_mode"), "ks": KS, "orders": {}}

        for name in X["eval"]["k1"]:
            curve, curve_q90, curve_worst = [], [], []
            for k in KS:
                row = X["eval"]["k%d" % k][name]
                fe = np.array(row["frame_err"], dtype=float)
                per = np.array([fe[subj == s].mean() for s in us])
                curve.append(float(row["err"]))
                curve_q90.append(float(np.percentile(per, 90)))
                curve_worst.append(float(per.max()))
            res["orders"][name] = {
                "err": curve, "q90_subj": curve_q90, "worst_subj": curve_worst,
                "layout_at_12": X["eval"]["k%d" % KS[-1]][name]["layout"],
                "rel_pct_at_12": X["eval"]["k%d" % KS[-1]][name].get(
                    "rel_vs_energy_pct", X["eval"]["k%d" % KS[-1]][name].get(
                        "rel_vs_r63_energy_pct"))}
            for tag, cc in (("mean", curve), ("rob", curve_q90)):
                res["orders"][name]["kstar_%s" % tag] = {
                    "%g" % e: (next((k for k, v in zip(KS, cc) if v <= e), None))
                    for e in EPS}

        # --- 1/k 律反演：err(k) ≈ a + b·k^(−α) ⇒ k*(ε) = ((ε−a)/b)^(−1/α) ---
        def _law(k, a, b, al):
            return a + b * np.power(k, -al)
        for name, v in res["orders"].items():
            y = np.array(v["err"], float)
            x = np.array(KS, float)
            try:
                popt, _ = curve_fit(_law, x, y, p0=[min(y) * 0.8, (y[0] - min(y) * 0.8), 0.5],
                                    bounds=([0, 1e-6, 0.05], [min(y), 1e4, 3.0]), maxfev=20000)
                a_, b_, al_ = [float(t) for t in popt]
                v["law"] = {"a": a_, "b": b_, "alpha": al_,
                            "rmse": float(np.sqrt(np.mean((_law(x, *popt) - y) ** 2))),
                            "kstar_pred": {"%g" % e: (float(((e - a_) / b_) ** (-1.0 / al_))
                                                      if e > a_ else None) for e in EPS}}
            except Exception as ex:
                v["law"] = {"err": str(ex), "note": "k 跨度不足时 a/α 不可辨识（拟合顶到边界）"}
                if len(KS) and KS[-1] <= 12:
                    v["law"]["unidentifiable"] = True

        # 汇总：每个 ε 下哪个序列用最少读出达到精度
        best = {}
        for e in EPS:
            cand = [(v["kstar_mean"]["%g" % e], n) for n, v in res["orders"].items()
                    if v["kstar_mean"]["%g" % e] is not None]
            cand.sort()
            rb = [(v["kstar_rob"]["%g" % e], n) for n, v in res["orders"].items()
                  if v["kstar_rob"]["%g" % e] is not None]
            rb.sort()
            best["%g" % e] = {"mean": cand[:3], "robust": rb[:3]}
        res["kstar_table"] = best

        # --- 关节级价值 ---
        if os.path.exists(pv):
            V = json.load(open(pv, encoding="utf-8"))
            ej_none = np.array(V["ej_none"])
            M = np.array([V["ej1"][str(r)] for r in range(72)])      # (72,14)
            val = ej_none[None, :] - M                                # (72,14) 正=改善
            res["joint_value"] = {
                "ej_none": ej_none.tolist(),
                "mat_px": val.tolist(),
                "per_joint_best_region": [int(np.argmax(val[:, j])) for j in range(14)],
                "per_joint_best_gain": [float(val[:, j].max()) for j in range(14)],
                "concentration_top3_frac": float(
                    np.sort(val.sum(0))[::-1][:3].sum() / val.sum(0).sum())}
            w = ej_none / ej_none.sum()
            score_risk = (w[None, :] * val).sum(1)
            o_risk = [int(x) for x in np.argsort(-score_risk)]
            # minimax：每步选使"最差关节相对改善"最大的区域
            cur = np.zeros(14)
            o_mm = []
            for _ in range(12):
                bestv, bestr, bestrow = -1e18, None, None
                for r in range(72):
                    if r in o_mm:
                        continue
                    cand = cur + val[r] / np.maximum(ej_none, 1e-6)
                    v = float(cand.min())
                    if v > bestv:
                        bestv, bestr, bestrow = v, r, cand
                o_mm.append(int(bestr))
                cur = bestrow
            res["static_orders"] = {"riskw": o_risk, "minimax": o_mm,
                                    "why": "静态排序，不依赖贪心前向，零额外读出成本"}
            print("  [f%d] 关节价值集中度 top3=%.3f  minimax 首 4 %s"
                  % (F, res["joint_value"]["concentration_top3_frac"], o_mm[:4]))

        json.dump(res, open(os.path.join(DEST, "MIN66_f%d.json" % F), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print("[f%d] k* 表：" % F)
        for e in EPS:
            m = res["kstar_table"]["%g" % e]["mean"][:2]
            r_ = res["kstar_table"]["%g" % e]["robust"][:2]
            print("    ε=%4.1f px  mean %s   robust %s" % (e, m, r_))


if __name__ == "__main__":
    main()
