# -*- coding: utf-8 -*-
r"""R67 · 选点决策级可辨识性（gap / se）

每个贪心步记录 margin、runner_up、se（逐受试者边际的均值标准误）。
定义决策裕度 z = gap / se：z 小说明"这一步选谁"本身不可辨识
——与 §2.5 的像素级下限（0.25 px）互补：一个是"值差多少"，一个是"决策稳不稳"。

产物：r62_out/SELDIAG67.json
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")


def main():
    out = {"folds": {}, "by_step": {}, "by_obj": {}}
    rec = []
    for F in range(5):
        p = os.path.join(DEST, "ORD67_f%d.json" % F)
        if not os.path.exists(p):
            continue
        o = json.load(open(p, encoding="utf-8"))
        out["folds"]["f%d" % F] = {}
        for nm, steps in o["diag"].items():
            z = [s["gap"] / s["se"] for s in steps if s.get("se")]
            out["folds"]["f%d" % F][nm] = {
                "n_steps": len(steps), "calls": o["meta"]["calls"],
                "z_median": float(np.median(z)) if z else None,
                "z_min": float(np.min(z)) if z else None,
                "n_z_lt2": int(sum(1 for x in z if x < 2)),
                "n_z_lt1": int(sum(1 for x in z if x < 1)),
                "gap_mean": float(np.mean([s["gap"] for s in steps])) if steps else None,
                "se_mean": float(np.mean([s["se"] for s in steps])) if steps else None,
            }
            for s in steps:
                if s.get("se"):
                    rec.append((F, nm, s["step"], s["gap"], s["se"], s["gap"] / s["se"],
                                s.get("from_seed", False)))
    if not rec:
        raise SystemExit("没有 diag：先跑 r67_sel.py")

    # 按步聚合（跨折、只取非种子步）
    for nm in ("plain", "lcb"):
        rows = [r for r in rec if r[1] == nm and not r[6]]
        if not rows:
            continue
        steps = sorted({r[2] for r in rows})
        ent = {}
        for st in steps:
            z = [r[5] for r in rows if r[2] == st]
            g = [r[3] for r in rows if r[2] == st]
            ent["s%d" % st] = {"z_median": float(np.median(z)), "z_min": float(np.min(z)),
                               "gap_mean": float(np.mean(g)), "n": len(z)}
        out["by_step"][nm] = ent

    # 汇总
    for nm in ("plain", "lcb", "seeded_lcb"):
        rows = [r for r in rec if r[1] == nm]
        if not rows:
            continue
        z = np.array([r[5] for r in rows])
        out["by_obj"][nm] = {"n_steps": len(z), "z_median": float(np.median(z)),
                             "frac_z_lt2": float((z < 2).mean()),
                             "frac_z_lt1": float((z < 1).mean()),
                             "gap_mean": float(np.mean([r[3] for r in rows])),
                             "se_mean": float(np.mean([r[4] for r in rows]))}

    json.dump(out, open(os.path.join(DEST, "SELDIAG67.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("== 决策裕度 z = gap/se（跨折）==")
    print("%-12s %8s %8s %10s %10s" % ("objective", "z中位", "z最小", "gap均(px)", "se均(px)"))
    for nm, v in out["by_obj"].items():
        print("%-12s %8.2f %8.2f %10.3f %10.3f"
              % (nm, v["z_median"], 0, v["gap_mean"], v["se_mean"]))
    print("\n 不可辨识步占比： " + "  ".join(
        "%s z<2: %.0f%% / z<1: %.0f%%" % (nm, 100 * v["frac_z_lt2"], 100 * v["frac_z_lt1"])
        for nm, v in out["by_obj"].items()))
    print("\n== plain 逐步 z（五折中位）==")
    for st, v in out["by_step"].get("plain", {}).items():
        print("  %-4s z=%.2f (min %.2f) gap=%.2f px  n=%d"
              % (st, v["z_median"], v["z_min"], v["gap_mean"], v["n"]))
    print("\nsaved SELDIAG67.json")


if __name__ == "__main__":
    main()
