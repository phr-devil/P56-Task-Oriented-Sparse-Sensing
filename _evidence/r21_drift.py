"""R21 / 附加：接触位置的帧间漂移量（路线 1 的前置判据）。

只统计、不建模：逐帧求最受载 sensel，映射到解剖区，统计
① 相邻帧区标签一致率（接触是否在动）；② 每条记录经历的不同区数；
③ 每 500 ms 窗口内的标签切换次数。只读；不写 56-data。
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "p_b"))
import exp_core as EC          # noqa: E402

act, region_pos, ns, na = EC.load_geom()
lab = np.full(EC.DIM, -1, int)
for r, idx in enumerate(region_pos):
    for i in idx:
        lab[i] = r
agr, chg, spans = [], [], []
for s in range(ns):
    for j, xa, _ in EC.iter_subject(s, act):
        if xa.shape[1] < 200:
            continue
        X = np.maximum(xa, 0.0)
        L = lab[np.argmax(X, axis=0)]
        live = X.max(axis=0) > 1e-9
        if live.sum() < 100:
            continue
        L = L[live]
        agr.append(float((L[1:] == L[:-1]).mean()))
        w = 25; k = 0; tot = 0
        for a in range(0, len(L) - w, w):
            seg = L[a:a + w]; k += int((seg[1:] != seg[:-1]).sum()); tot += 1
        if tot:
            chg.append(k / tot)
        spans.append(int(len(np.unique(L))))
out = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
       "n_records": len(agr),
       "adjacent_region_agreement": {"mean": float(np.mean(agr)),
                                     "p5": float(np.percentile(agr, 5)),
                                     "p95": float(np.percentile(agr, 95))},
       "switches_per_500ms": {"mean": float(np.mean(chg)),
                              "p5": float(np.percentile(chg, 5)),
                              "p95": float(np.percentile(chg, 95))},
       "distinct_regions_per_record": {"mean": float(np.mean(spans)),
                                       "median": float(np.median(spans)),
                                       "max": int(max(spans))}}
(HERE / "R21G_DRIFT.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
