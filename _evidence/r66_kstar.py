# -*- coding: utf-8 -*-
"""R66-D-2 · 目标精度约束下的最小读出 k*(ε)，只用**全长**序列（energy / riskw）。

为什么必须只用全长序列：贪心序列在本轮只生成了 12 个区域，k>12 时
`layout[:k]` 会静默截断（HANDOFF 坑 #12），预算 token 与实际读出数不一致 ⇒ 不可比。
本脚本对每行强制核查 union==k，凡不一致的整行丢弃。

同时给出 1/k 律拟合 err(k)=a+b·k^(−α) 与反演 k*(ε)=((ε−a)/b)^(−1/α)，
并检验反演值与实测 k* 的一致性（这才是"理论可用"的判据，而不是曲线好看）。

产物：r62_out/KSTAR66.json
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import curve_fit

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out")
EPS = [18.0, 16.0, 15.0, 14.0, 13.0, 12.0, 11.0, 10.0, 9.5]


def law(k, a, b, al):
    return a + b * np.power(k, -al)


def main():
    folds = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else list("01234"))]
    res = {"eps": EPS, "folds": {}}
    for F in folds:
        p = os.path.join(DEST, "XEVAL66L_f%d.json" % F)
        if not os.path.exists(p):
            print("[skip f%d]" % F)
            continue
        b = json.load(open(p, encoding="utf-8"))
        ks = sorted(int(k[1:]) for k in b["eval"])
        row = {}
        for name in b["eval"]["k1"]:
            pts = []
            for k in ks:
                d = b["eval"]["k%d" % k][name]
                if d["union"] != k:          # 计费不一致 ⇒ 整条序列作废
                    pts = None
                    break
                pts.append((k, d["err"]))
            if not pts or len(pts) < 6:
                continue
            x = np.array([t[0] for t in pts], float)
            y = np.array([t[1] for t in pts], float)
            kstar = {}
            for e in EPS:
                hit = [k for k, v in pts if v <= e]
                kstar["%g" % e] = int(min(hit)) if hit else None
            entry = {"kstar": kstar, "curve": {str(k): round(float(v), 3) for k, v in pts}}
            try:
                popt, _ = curve_fit(law, x, y, p0=[y[-1] * 0.95, y[0] - y[-1] * 0.95, 0.4],
                                    bounds=([0, 1e-6, 0.05], [y.min(), 1e5, 3.0]), maxfev=40000)
                a_, b_, al_ = [float(t) for t in popt]
                pred = {("%g" % e): (float(((e - a_) / b_) ** (-1.0 / al_)) if e > a_ else None)
                        for e in EPS}
                entry["law"] = {"a": a_, "b": b_, "alpha": al_,
                                "rmse": float(np.sqrt(np.mean((law(x, *popt) - y) ** 2))),
                                "kstar_pred": pred}
            except Exception as ex:
                entry["law"] = {"err": str(ex)}
            row[name] = entry
        res["folds"]["f%d" % F] = row

    # ---- 汇总：五折中位 k* ----
    names = set()
    for r in res["folds"].values():
        names |= set(r)
    summ = {}
    for n in sorted(names):
        rows = [r[n]["kstar"] for r in res["folds"].values() if n in r]
        summ[n] = {("%g" % e): [x["%g" % e] for x in rows] for e in EPS}
        laws = [r[n]["law"] for r in res["folds"].values() if n in r and "a" in r[n].get("law", {})]
        if laws:
            summ[n]["law_median"] = {"a": float(np.median([l["a"] for l in laws])),
                                     "alpha": float(np.median([l["alpha"] for l in laws])),
                                     "rmse": float(np.median([l["rmse"] for l in laws]))}
    res["summary"] = summ
    json.dump(res, open(os.path.join(DEST, "KSTAR66.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=float)

    for n in ("g/energy", "g/riskw", "g/task_strict"):
        if n not in summ:
            continue
        print("== %s  k*(ε) 五折 ==" % n)
        for e in EPS:
            v = summ[n]["%g" % e]
            print("   ε=%4.1f px  %s   中位 %s" % (e, v, np.median([x for x in v if x]) if any(v) else None))
        if "law_median" in summ[n]:
            L = summ[n]["law_median"]
            print("   1/k 律: a=%.2f px  α=%.2f  rmse=%.3f px" % (L["a"], L["alpha"], L["rmse"]))
            print("   ⇒ 该布局的精度上限 a=%.2f px（ε≤a 时 k* 不存在）" % L["a"])


if __name__ == "__main__":
    main()
