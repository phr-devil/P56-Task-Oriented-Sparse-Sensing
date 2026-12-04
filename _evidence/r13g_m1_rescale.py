"""R13-G：M1 的可解释重表达（不重跑、不改合同）。

`M1 = RMSE(kPa) / max(p95_train, 1e-9)`，实测 p95_train 在**全部 22 折**为 0，
故 `M1 ≡ RMSE(kPa) × 1e9`。本脚本用落盘的 `sse` / `n_scalar` 精确复原 RMSE(kPa)，
并给出与 summary 完全一致的配对统计（仅差常数因子 1e-9）。

因此"M1 量纲失效"是**报告层**问题，不是结果层问题：
  - 配对差的符号、显著性、同号计数**完全不变**（正数缩放）；
  - 绝对量可无损换算回 kPa，无需重跑、无需改协议。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p_b"))
import protocol as P  # noqa: E402

RUN = ROOT / "_runs" / "PB_S0_20261123"
ps = json.loads((RUN / "per_subject.json").read_text(encoding="utf-8"))
su = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
ARMS = ["region1", "freq", "freq_matched"]

rmse = {a: [] for a in ARMS}
chk = []
for row in ps:
    for a in ARMS:
        sse = sum(r["sse"] for r in row["per_record"][a])
        n = sum(r["n_scalar"] for r in row["per_record"][a])
        v = float(np.sqrt(sse / n))
        rmse[a].append(v)
        chk.append(abs(v * 1e9 - row["aggregate"][a]["M1"]) / max(abs(v * 1e9), 1e-12))

out = {"identity_max_rel_err": float(max(chk)),
       "rmse_kpa": {a: {"mean": float(np.mean(rmse[a])), "median": float(np.median(rmse[a])),
                        "min": float(np.min(rmse[a])), "max": float(np.max(rmse[a]))}
                    for a in ARMS},
       "paired_kpa": {}}
for a, b in (("region1", "freq"), ("freq", "freq_matched"), ("region1", "freq_matched")):
    d = np.array(rmse[a]) - np.array(rmse[b])
    st = P.paired_stats(d)
    out["paired_kpa"][f"{a}-{b}"] = {
        **st,
        "n_same_sign_neg": int((d < 0).sum()), "n_same_sign_pos": int((d > 0).sum()),
        "legacy_M1_mean": su[f"{a}_minus_{b}_M1"]["mean"],
        "ratio_check": float(st["mean"] * 1e9 / su[f"{a}_minus_{b}_M1"]["mean"]),
    }
    # 相对量：以两臂均值中较小者为分母
    out["paired_kpa"][f"{a}-{b}"]["rel_to_smaller_arm"] = float(
        st["mean"] / min(np.mean(rmse[a]), np.mean(rmse[b])))

p = Path(__file__).resolve().parent / "R13G_M1_RESCALE.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
print("WROTE", p)
