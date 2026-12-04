# -*- coding: utf-8 -*-
r"""R69 · 可加性重算（修正 MECH69 的分母错配）。

问题：`MECH69.json[additivity]` 的两个量用了不同分母——
  · sum_single_region：每个区各自的 k=1 标称（约 20.5 px）为分母
  · sum_inlayout    ：参考布局的 k=12 标称（约 12.6 px）为分母
两者百分比不可直接比较（§3.6）。本脚本统一到**绝对 px**，再除以**同一布局标称**：

  A 孤立Σ   = Σ_r (regions[r].D.tag − regions[r].D.nom) / layout_nom × 100
  B 布局内Σ = Σ_r (refs.D.per_region[r].tag − layout_nom) / layout_nom × 100
  C 共模实测 = (E69[k12].full[该布局].T[sh-1_+0].err − nom) / nom × 100

A vs B 分离"上下文效应"（孤立测量 vs 布局内测量）；B vs C 是真正的可加性检验。

输出 r62_out/ADD69.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
TAGS = (("up", "sh-1_+0", "足向"), ("dn", "sh+1_+0", "头向"))


def jl(p):
    return json.load(open(p, encoding="utf-8"))


def main():
    E = {F: jl(os.path.join(DEST, "E69_f%d.json" % F)) for F in range(5)}
    rows = []
    for F in range(5):
        RG = jl(os.path.join(DEST, "REG69_f%d.json" % F))
        feats, full = RG["regions"], E[F]["k"]["k12"]["full"]
        for ref in RG["refs"]:
            lay = [int(x) for x in ref["layout"]]
            nom = ref["D"]["nom"]
            A = {"up": 0.0, "dn": 0.0}
            B = {"up": 0.0, "dn": 0.0}
            for r in lay:
                i, _ = divmod(r, 6)
                g, pr = feats[str(r)], ref["D"]["per_region"][str(r)]
                for tag, _, _ in TAGS:
                    ok = (i - 1 >= 0) if tag == "up" else (i + 1 < 12)
                    if not ok or g["D"].get(tag) is None or pr.get(tag) is None:
                        continue
                    A[tag] += g["D"][tag] - g["D"]["nom"]
                    B[tag] += pr[tag] - nom
            c = next((x["T"] for x in full
                      if [int(v) for v in x["layout"]] == lay), None)
            if c is None:
                continue
            C = {tag: (c[cond]["err"] - c["nom"]["err"]) / c["nom"]["err"] * 100
                 for tag, cond, _ in TAGS}
            rows.append({"fold": F, "layout": lay, "nom": nom,
                         "A": {k: v / nom * 100 for k, v in A.items()},
                         "B": {k: v / nom * 100 for k, v in B.items()},
                         "C": C})

    out = {"n_layout": len(rows), "rows": rows, "dir": {}}
    print("== 可加性重算（统一到布局标称，单位 %%；n=%d 个布局）==" % len(rows))
    print("方向   A 孤立Σ   B 布局内Σ   C 共模实测   A/C   B/C   corr(A,C) corr(B,C) corr(A,B)")
    for tag, _, name in TAGS:
        a = np.array([r["A"][tag] for r in rows], float)
        b = np.array([r["B"][tag] for r in rows], float)
        c = np.array([r["C"][tag] for r in rows], float)
        d = {"A_mean": float(a.mean()), "B_mean": float(b.mean()), "C_mean": float(c.mean()),
             "ratio_A_over_C": float(a.mean() / c.mean()),
             "ratio_B_over_C": float(b.mean() / c.mean()),
             "corr_A_C": float(np.corrcoef(a, c)[0, 1]),
             "corr_B_C": float(np.corrcoef(b, c)[0, 1]),
             "corr_A_B": float(np.corrcoef(a, b)[0, 1]),
             "slope_C_on_A": float(np.polyfit(a, c, 1)[0]),
             "slope_C_on_B": float(np.polyfit(b, c, 1)[0])}
        out["dir"][tag] = d
        print("%s  %+8.2f  %+9.2f  %+9.2f  %5.2f %5.2f  %+9.3f %+9.3f %+9.3f"
              % (name, d["A_mean"], d["B_mean"], d["C_mean"],
                 d["ratio_A_over_C"], d["ratio_B_over_C"],
                 d["corr_A_C"], d["corr_B_C"], d["corr_A_B"]))
    print("\n解读：A→B 的落差 = 上下文效应（孤立测 vs 布局内测）；B→C 的落差 = 真正的不可加性。")
    json.dump(out, open(os.path.join(DEST, "ADD69.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("saved ADD69.json")


if __name__ == "__main__":
    main()
