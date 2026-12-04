# -*- coding: utf-8 -*-
r"""R72 · 显著性口径纠正（针对 R71 两处问题）。

审计发现（见 AUDIT72.json §C）：
1. **`ALG71F` 的 m 用了 5**（方法数），而该家族实际有 4 个非参照方法 × 3 条轴 = **12** 次比较。
   m 取小 ⇒ MDD 变小 ⇒ 更容易"过线"。按 m=12 重算后，`failrob3|fail1` 的 +0.232 **不再过线**
   （MDD 0.244）⇒ R71 §2.4"failrob3 在单片脱落上显著变差"这句**撤回**。
2. **`ALG71` 的通过列表里混进了 3 条退化自比较**（`nomopt|nom/fail/fail1`，Δ=0、se=0、MDD=0）
   ——它们没有信息量，只应作为参照行存在。

本脚本不重算原始对比（数据在 ALG71/ALG71F 里），只做**口径纠正**：
  * 剔除退化行；
  * `ALG71` 用 m=40（8 方法 × 5 轴）、`ALG71F` 用 m=12（4 方法 × 3 轴）；
  * 三分法：过 MDD 且 CI 不含 0 ⇒ 显著；CI 在 ±0.25 内 ⇒ 实质等效；否则未定。
  * `ALG71F` 没有逐受试者向量（只有折均值），因此只能给"过 MDD / 不过 MDD"，无区间。

输出 RESTAT72.json
"""
import json
import os

import numpy as np

import r70_sig as SG

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
EPS_EQ = 0.25


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def verdict(mu, mdd, ci):
    if mu is None or mdd is None:
        return "无"
    sig = abs(mu) >= mdd and (ci is None or ci[0] > 0 or ci[1] < 0)
    eq = ci is not None and ci[0] > -EPS_EQ and ci[1] < EPS_EQ
    if sig:
        return "显著变差" if mu > 0 else "显著变好"
    if eq:
        return "实质等效"
    return "未定（欠功效）"


def main():
    A = jl(os.path.join(DEST, "ALG71.json"))
    AF = jl(os.path.join(DEST, "ALG71F.json"))
    out = {"eps_equiv": EPS_EQ, "ALG71": {}, "ALG71F": {}, "changes": []}

    print("== ALG71（m=40，保留退化行标注）==")
    print("  %-18s %8s %8s %16s %-12s" % ("对比", "Δ", "MDD_re", "CI95", "判定"))
    for lab, c in A["sig"].items():
        if c.get("se_re") is None:
            continue
        degen = abs(c["mu"]) < 1e-12 and c["se_re"] < 1e-12
        mdd = SG.mdd_of(c["se_re"], 40)
        ci = c.get("ci_cluster")
        v = "退化自比较（参照行）" if degen else verdict(c["mu"], mdd, ci)
        out["ALG71"][lab] = {"mu": c["mu"], "mdd_re_m40": mdd, "ci": ci,
                             "verdict": v, "degenerate": bool(degen)}
        if not degen and (c["mu"] != 0 or mdd > 0):
            print("  %-18s %+8.3f %8.3f  [%+0.2f,%+0.2f]  %-12s"
                  % (lab, c["mu"], mdd, ci[0], ci[1], v))

    print("\n== ALG71F（m=12 重算；原产物用的是 m=5）==")
    print("  %-18s %8s %8s %8s %-10s %-10s" % ("对比", "Δ", "MDD_m5", "MDD_m12", "原判", "新判"))
    for lab, c in AF["sig"].items():
        if c.get("se_re") is None:
            continue
        if abs(c["mu"]) < 1e-12 and c["se_re"] < 1e-12:
            out["ALG71F"][lab] = {"mu": 0.0, "verdict": "退化自比较（参照行）", "degenerate": True}
            continue
        m5 = SG.mdd_of(c["se_re"], 5)
        m12 = SG.mdd_of(c["se_re"], 12)
        old = "过" if abs(c["mu"]) >= m5 else "不过"
        new = "过" if abs(c["mu"]) >= m12 else "不过"
        v = verdict(c["mu"], m12, None)
        out["ALG71F"][lab] = {"mu": c["mu"], "se_re": c["se_re"], "mdd_re_m5": m5,
                              "mdd_re_m12": m12, "old_pass_m5": old, "new_pass_m12": new,
                              "verdict": v, "has_ci": False, "degenerate": False}
        if old != new:
            out["changes"].append({"label": lab, "mu": c["mu"], "mdd_m5": m5, "mdd_m12": m12,
                                   "note": "m 取 5 时过线，正式口径 m=12 未过线 ⇒ 撤回"})
        print("  %-18s %+8.3f %8.3f %8.3f %-10s %-10s%s"
              % (lab, c["mu"], m5, m12, old, new, "  ← 撤回" if old != new else ""))

    print("\n== 净结论 ==")
    good = [k for k, v in out["ALG71"].items() if v.get("verdict") == "显著变好"]
    bad = [k for k, v in out["ALG71"].items() if v.get("verdict") == "显著变差"]
    badF = [k for k, v in out["ALG71F"].items() if v.get("verdict") == "显著变差"]
    eq = [k for k, v in out["ALG71"].items() if v.get("verdict") == "实质等效"]
    print("  ALG71 显著变差 %d 条：%s" % (len(bad), "、".join(bad)))
    print("  ALG71 显著变好 %d 条：%s" % (len(good), "、".join(good) or "无"))
    print("  ALG71 实质等效 %d 条：%s" % (len(eq), "、".join(eq) or "无"))
    print("  ALG71F 过 MDD(12) 且为变差 %d 条：%s" % (len(badF), "、".join(badF)))
    print("  ⇒ 全部方法级显著结论的方向仍然是**负面**（鲁棒重排有害/无益）")
    tmp = os.path.join(DEST, "RESTAT72.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(DEST, "RESTAT72.json"))
    print("\nsaved RESTAT72.json")


if __name__ == "__main__":
    main()
