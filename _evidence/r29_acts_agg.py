"""R29｜ACTS 多随机种子聚合（修正不可复现种子的后果）。

背景：r29_acts.py 首版用 `abs(hash(str(fold_key))) % 97` 派生种子。Python 对 str 的
hash 在**每个进程间随机化**（PYTHONHASHSEED），所以同一配置每次运行得到不同的字典
初始化，产物不可复现。已改为 `(seed*1000 + 折序号) % 997`，并用 --seed 显式暴露。

本脚本读取 `R29A_ACTS_<DB>_b18_s<k>.json`（每种子一组），输出各模式的
跨种子 mean ± sd，并给出该库的最优模式。单种子数值不再作为 SOTA 表证据。
"""
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = ["regular", "random", "binary", "adaptive"]


def main():
    out = {}
    for db in ["EGO", "D1", "STAG"]:
        files = sorted(glob.glob(os.path.join(HERE, f"R29A_ACTS_{db}_b18_s*.json")))
        if not files:
            continue
        per = {}
        for f in files:
            m = re.search(r"_s(\d+)\.json$", f)
            if not m:
                continue
            d = json.load(open(f, encoding="utf-8"))
            per[int(m.group(1))] = d
        if not per:
            continue
        seeds = sorted(per)
        rec = {"db": db, "seeds": seeds, "T": per[seeds[0]].get("T"),
               "K": per[seeds[0]].get("K"), "budget": per[seeds[0]].get("budget"),
               "files": [os.path.basename(f) for f in files]}
        for mode in MODES:
            v = np.array([per[s][mode]["mean"] for s in seeds])
            r = np.array([per[s][mode]["rel"] for s in seeds])
            rec[mode] = {
                "mean": round(float(v.mean()), 5),
                "sd": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 5),
                "min": round(float(v.min()), 5),
                "max": round(float(v.max()), 5),
                "rel_mean": round(float(r.mean()), 4),
                "rel_sd": round(float(r.std(ddof=1)) if len(r) > 1 else 0.0, 4),
            }
        best = min(MODES, key=lambda m: rec[m]["mean"])
        rec["best_mode"] = best
        rec["best"] = rec[best]
        # 跨种子稳定性：最优模式在每种子的值
        rec["best_per_seed"] = {str(s): round(float(per[s][best]["mean"]), 5)
                               for s in seeds}
        out[db] = rec
        print(f"== {db}  T={rec['T']} K={rec['K']} B={rec['budget']} seeds={seeds}")
        for mode in MODES:
            e = rec[mode]
            print(f"   {mode:<9} {e['mean']:.5f} ± {e['sd']:.5f}  "
                  f"[{e['min']:.5f},{e['max']:.5f}]  rel {e['rel_mean']:+.3f}±{e['rel_sd']:.3f}")
        print(f"   best={best}  {rec['best']['mean']:.5f} ± {rec['best']['sd']:.5f}")

    p = os.path.join(HERE, "R29A_ACTS_SEEDAVG.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # JSON 往返断言
    assert json.load(open(p, encoding="utf-8")) == out
    print("\nwrote", p, "keys", list(out))


if __name__ == "__main__":
    main()
