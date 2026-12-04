"""R8 反例与热度口径实测（合成数据；不读 dataset.mat、不拟合）

产出 `R8_COUNTEREXAMPLE_2026-11-23.json`。所有数字都由 `p_b/protocol.py` 的真实算子算出，
与单测断言同一批值；目的不是"再测一次"，而是留下**可复核的数值**，避免结论只存在于
测试的断言里。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p_b"))

import protocol as P  # noqa: E402


def order_pair(n_bad: int, n_good: int, v_bad: float = 1.0) -> dict:
    """两个活动的单区反例：差活动 n_bad 帧、好活动 n_good 帧（全 0）。"""
    bad = np.full((1, n_bad), v_bad)
    good = np.zeros((1, n_good))
    act = P.cvar_region_activity({0: bad, 1: good})["primary"]
    pool = P.cvar_pooled(np.hstack([bad, good]))["primary"]
    return {"n_bad": n_bad, "n_good": n_good, "acteq": act, "pooled": pool,
            "pooled_minus_acteq": pool - act,
            "direction": "POOLED>ACT-EQ" if pool > act else ("POOLED<ACT-EQ" if pool < act else "EQUAL"),
            "bad_share": n_bad / (n_bad + n_good), "tail_k": P.tail_size(n_bad + n_good)}


cases = {
    "A_dilution_short_bad": order_pair(100, 5000),
    "B_domination_long_bad": order_pair(900, 100),
    "C_equal_length_not_equal": order_pair(200, 200),
    "D_mid_share_100_vs_1000": order_pair(100, 1000),
}

# 热度口径：同一批记录，两种口径给出不同的"最热"节点
n = 20
prof = 0.30 - 0.01 * np.arange(n)
long_rec = np.tile(prof[:, None], (1, 1000)); long_rec[1, :] = 1.0
short_rec = np.tile(prof[:, None], (1, 100)); short_rec[0, :] = 1.0
cells = [long_rec, short_rec]
h_act = P.train_hotness(cells, mode=P.HOTNESS_PRIMARY, normalize=False)
h_fw = P.train_hotness(cells, mode=P.HOTNESS_SENSITIVITY, normalize=False)
h_norm = P.train_hotness(cells, mode=P.HOTNESS_PRIMARY, normalize=True)

region_pos = [np.arange(0, 4), np.arange(4, 10), np.arange(10, 20)]
arms = ("region1", "freq", "freq_matched")
lay, lay_fw = {}, {}
for arm in arms:
    lay[arm] = (P.layout_region1(h_act, region_pos) if arm == "region1" else
                P.layout_freq(h_act) if arm == "freq" else
                P.layout_freq_matched(h_act, region_pos,
                                      P.counts_per_region(lay["freq"], region_pos)))
for arm in arms:
    lay_fw[arm] = (P.layout_region1(h_fw, region_pos) if arm == "region1" else
                   P.layout_freq(h_fw) if arm == "freq" else
                   P.layout_freq_matched(h_fw, region_pos,
                                         P.counts_per_region(lay_fw["freq"], region_pos)))

payload = {
    "produced_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
    "kind": "SYNTHETIC_ONLY / NO_DATA / NO_FIT",
    "population_counterexamples": cases,
    "population_summary": {
        "universal_ordering": False,
        "both_directions_realized": sorted({c["direction"] for c in cases.values()}),
        "note": ("R7 的 'POOLED ≥ ACT-EQ 恒成立，与帧数无关' 由 A 直接推翻；"
                 "C 说明等长也不保证相等；D 说明方向翻转不是发生在 10% 份额处"),
    },
    "hotness": {
        "sensel0": {"acteq": float(h_act[0]), "frame_weighted": float(h_fw[0]),
                    "acteq_normalized": float(h_norm[0])},
        "sensel1": {"acteq": float(h_act[1]), "frame_weighted": float(h_fw[1]),
                    "acteq_normalized": float(h_norm[1])},
        "argmax_region0": {"acteq": int(lay["region1"][0]), "frame_weighted": int(lay_fw["region1"][0])},
        "jaccard": {a: P.layout_jaccard(lay[a], lay_fw[a]) for a in arms},
        "normalization_mean": float(h_norm.mean()),
        "note": "两种口径选出不同节点（区 0：0 号 vs 1 号），故热度口径是设计选择，不是表示细节",
    },
}
out = ROOT / "_evidence" / "R8_COUNTEREXAMPLE_2026-11-23.json"
out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

for k, v in cases.items():
    print(f"{k:<26} ACT-EQ={v['acteq']:.4f}  POOLED={v['pooled']:.4f}  {v['direction']}  "
          f"(bad_share={v['bad_share']:.3f}, k={v['tail_k']})")
print("hotness  region0 argmax:", lay["region1"][0], "vs", lay_fw["region1"][0],
      "| jaccard:", {a: round(v, 3) for a, v in payload["hotness"]["jaccard"].items()})
print("→", out.name)
