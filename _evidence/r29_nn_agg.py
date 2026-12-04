# -*- coding: utf-8 -*-
"""R29｜ReLACS 适配实现的多随机种子聚合。

与 r29_acts_agg.py 同因：首版种子用 `abs(hash(str(fold_key)))`，进程间随机化 ⇒ 不可复现。
本脚本读取 `R29NN_<DB>_b<B>_s<k>.json`，输出各臂在**跨种子**上的均值±标准差，
并保持与 R28 解析基线**同折配对**（不做跨折平均后再比）。
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ["joint_fix", "joint_lrn"]


def r28_perfold(tag, budget=18):
    f = os.path.join(HERE, f"R28E_{tag}_b{budget}.json")
    if not os.path.exists(f):
        return {}
    d = json.load(open(f, encoding="utf-8"))
    return {str(r["fold"]): float(r["outer"])
            for r in d["selected"].get("log", [])}


def base_perfold(tag):
    d = json.load(open(os.path.join(HERE, "R28_BASE_PERFOLD.json"),
                       encoding="utf-8"))[tag]
    return {str(k): min(a, b) for k, a, b in
            zip(d["folds"], d["half2_mean"], d["half2_ucb"])}


def load_seeds(db, budget):
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, f"R29NN_{db}_b{budget}_*s[0-9].json"))):
        m = re.search(r"s(\d+)\.json$", f)
        if m:
            out[int(m.group(1))] = json.load(open(f, encoding="utf-8"))
    return out


def main():
    res = {}
    for db, tag in [("STAG", "stag"), ("EGO", "ego"), ("D1", "d1")]:
        for budget in (18, 9):
            seeds = load_seeds(db, budget)
            if not seeds:
                continue
            ref = r28_perfold(tag, budget)
            base = base_perfold(db)
            ks = sorted(set.intersection(*[set(seeds[s]["perfold"]) for s in seeds]),
                        key=lambda x: (len(x), x))
            ks = [k for k in ks if k in ref]
            if not ks:
                continue
            rec = {"db": db, "budget": budget, "folds": len(ks),
                   "seeds": sorted(seeds), "r28_ref": round(float(np.mean(
                       [ref[k] for k in ks])), 5),
                   "base_ref": round(float(np.mean([base[k] for k in ks])), 5)}
            for arm in ARMS:
                per_seed_mean, per_seed_rel, per_seed_win = [], [], []
                for s in sorted(seeds):
                    v = np.array([seeds[s]["perfold"][k][arm] for k in ks])
                    b = np.array([ref[k] for k in ks])
                    per_seed_mean.append(v.mean())
                    per_seed_rel.append((v - b).mean() / b.mean())
                    per_seed_win.append(int((v < b).sum()))
                pm = np.array(per_seed_mean)
                pr = np.array(per_seed_rel)
                rec[arm] = {
                    "mean": round(float(pm.mean()), 5),
                    "sd": round(float(pm.std(ddof=1)) if len(pm) > 1 else 0.0, 5),
                    "rel": round(float(pr.mean()), 4),
                    "rel_sd": round(float(pr.std(ddof=1)) if len(pr) > 1 else 0.0, 4),
                    "win": (f"{per_seed_win[0]}/{len(ks)}"
                            if min(per_seed_win) == max(per_seed_win)
                            else f"{min(per_seed_win)}-{max(per_seed_win)}/{len(ks)}"),
                    "per_seed_mean": [round(float(x), 5) for x in pm],
                }
                # 相对基线（half2 强基线）的方向
                bs = np.array([base[k] for k in ks])
                rec[arm]["rel_base"] = round(
                    float((np.array(per_seed_mean).mean() - bs.mean()) / bs.mean()), 4)
            res[f"{db}_b{budget}"] = rec
            print(f"== {db} B={budget} folds={len(ks)} seeds={sorted(seeds)}")
            print(f"   R28 解析 {rec['r28_ref']:.5f} | 基线 {rec['base_ref']:.5f}")
            for arm in ARMS:
                e = rec[arm]
                print(f"   {arm:<10} {e['mean']:.5f} ± {e['sd']:.5f}  "
                      f"vs R28 {e['rel']:+.3f}±{e['rel_sd']:.3f}  "
                      f"vs 基线 {e['rel_base']:+.3f}  胜 {e['win']}")

    p = os.path.join(HERE, "R29NN_SEEDAVG.json")
    json.dump(res, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    assert json.load(open(p, encoding="utf-8")) == res
    print("\nwrote", p, "keys", list(res))


if __name__ == "__main__":
    main()
