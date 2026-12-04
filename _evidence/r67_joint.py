# -*- coding: utf-8 -*-
r"""R67 · 逐关节信息分配诊断

问题（R67-3）：选点若只优化"平均关节误差"，可能把某些关节"饿死"。
本节用既有评估产物（含 per_joint 字段）量化：
  · 同一 k 下，各序列的逐关节误差 → 相对 energy 的比值
  · 关节间离散度（max/mean、Q90/median）——"均衡性"
  · 最差关节是哪些（数据集通道标签，见 REGION67.json 的一致性告警）

产物：r62_out/JOINT67.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r65_layout as LY                 # noqa: E402
from r55_data import JOINT_NAMES, NJ     # noqa: E402

DEST = LY.DEST


def jload(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main():
    names = ["energy", "task_strict", "task_p16", "riskw", "task_plain", "task_lcb"]
    ks = [1, 4, 8, 12]
    res = {"joint_names": JOINT_NAMES, "ks": ks, "per_k": {}}
    for k in ks:
        tab = {}
        for nm in names:
            rows = []
            for F in range(5):
                b = jload(os.path.join(DEST, "XEVAL66_f%d.json" % F))
                if not b:
                    continue
                key = "k%d" % k
                kk = "g/" + nm
                if key not in b["eval"] or kk not in b["eval"][key]:
                    continue
                if b["eval"][key][kk]["union"] != k:
                    continue
                rows.append(np.array(b["eval"][key][kk]["per_joint"], float))
            if rows:
                tab[nm] = np.mean(rows, 0).tolist()
        if "energy" in tab and len(tab) > 1:
            e = np.array(tab["energy"])
            for nm in list(tab):
                v = np.array(tab[nm])
                tab[nm + "__ratio"] = (v / np.maximum(e, 1e-9)).tolist()
            res["per_k"]["k%d" % k] = tab
            print("== k=%d ==" % k)
            print("  %-12s %7s %7s %7s %7s %7s" % ("order", "mean", "max", "Q90", "max/mean", "worst"))
            for nm in names:
                if nm not in tab:
                    continue
                v = np.array(tab[nm])
                j = int(np.argmax(v))
                print("  %-12s %7.2f %7.2f %7.2f %9.2f  %s(%.1f)"
                      % (nm, v.mean(), v.max(), np.percentile(v, 90), v.max() / v.mean(),
                         JOINT_NAMES[j], v[j]))
            # 谁把哪些关节做得更差
            print("  相对 energy 的最大恶化关节：", end="")
            parts = []
            for nm in names:
                if nm + "__ratio" not in tab:
                    continue
                r = np.array(tab[nm + "__ratio"])
                j = int(np.argmax(r))
                parts.append("%s %s×%.2f" % (nm, JOINT_NAMES[j], r[j]))
            print(" | ".join(parts))

    json.dump(res, open(os.path.join(DEST, "JOINT67.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("saved JOINT67.json")


if __name__ == "__main__":
    main()
