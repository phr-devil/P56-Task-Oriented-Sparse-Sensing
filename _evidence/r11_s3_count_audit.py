"""R11：S3 剔帧逻辑 ↔ 真实数据计数一致性核查（只读，无模型、无标签、无拟合）

目的不是再审计一次数据，而是回答一个更窄的问题：
**S3 说"会剔掉触顶帧"，真实数据里到底会剔掉多少帧、多少条记录？**
若这个数字为 0，S3 就是又一个"看起来做了稳健性检验"的空壳（R10 修的是"代码没接线"，
本次要排除"接线了但没有帧可剔"这一种更隐蔽的失效）。

做法：直接调用生产函数 `protocol.frames_within_cap`（不重写逻辑，避免"审计通过但代码不同"），
逐记录算掩码，再与已冻结的 P-A 审计 `AUDIT_MAT_2026-11-23_d.json` 交叉核对：
  1) 有触顶帧的记录数  ==  n_records_with_values_ge_cap（两者是同一集合：有值触顶 ⇔ 该帧触顶）
  2) 逐记录 frac_frames_any_ge_cap（审计保留 4 位小数）与本次精确值一致
  3) (14,0) 全帧触顶 → 掩码全 False
输出 _evidence/R11_S3_COUNT_2026-11-23.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p_b"))
import protocol as P  # noqa: E402

MAT = ROOT / "_DATA_STAGING" / "D1_ZENODO_4607289" / "dataset.mat"
AUDIT = ROOT / "_evidence" / "AUDIT_MAT_2026-11-23_d.json"
OUT = ROOT / "_evidence" / "R11_S3_COUNT_2026-11-23.json"


def main() -> int:
    f = h5py.File(MAT, "r")
    g = f["dataset"]
    ns, na = g["presRaw"].shape

    X0 = np.array(f[g["presRaw"][0, 0]]).astype(np.float64)
    act = np.where(~np.all(X0 == -1, axis=1))[0]      # 361 个有效 sensel 行

    rows = []
    tot_in = tot_kept = 0
    for i in range(ns):
        for j in range(na):
            X = np.array(f[g["presRaw"][i, j]]).astype(np.float64)[act, :]   # (361, N)
            mask = P.frames_within_cap(X)                                    # 生产函数
            n = int(X.shape[1])
            kept = int(mask.sum())
            rows.append({"s": int(i), "a": int(j), "N": n, "kept": kept,
                         "dropped": n - kept,
                         "frac_dropped": round((n - kept) / max(n, 1), 6),
                         "record_dropped": kept < P.CVAR_MIN_N})
            tot_in += n
            tot_kept += kept
    f.close()

    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    n_any_drop = sum(1 for r in rows if r["dropped"] > 0)
    n_record_drop = sum(1 for r in rows if r["record_dropped"])

    # ---- 交叉核对 1：受影响记录集合是否与冻结审计一致 ----
    c1 = (n_any_drop == audit["n_records_with_values_ge_cap"])
    # ---- 交叉核对 2：逐记录触顶帧比例（审计保留 4 位小数，容差 5e-5）----
    by_key = {(r["s"], r["a"]): r for r in rows}
    worst = []
    c2 = True
    for w in audit["worst_records"]:
        r = by_key[(w["s"], w["a"])]
        diff = abs(r["frac_dropped"] - w["frac_frames_any_ge_cap"])
        ok = diff <= 5e-5
        c2 = c2 and ok
        worst.append({"s": w["s"], "a": w["a"], "N": r["N"],
                      "audit_frac": w["frac_frames_any_ge_cap"],
                      "recomputed_frac": r["frac_dropped"],
                      "abs_diff": round(diff, 9), "ok": bool(ok)})
    # ---- 交叉核对 3：(14,0) 是否真的全帧触顶 ----
    r140 = by_key[P.FULLY_CLIPPED_RECORD]
    c3 = (r140["kept"] == 0)
    # ---- 交叉核对 4：S3 实际会改变结果（kept < in）----
    c4 = tot_kept < tot_in

    out = {
        "generated_by": "_evidence/r11_s3_count_audit.py",
        "purpose": "S3 剔帧逻辑与真实帧计数的—致性核查（只读，无拟合）",
        "cap_kPa": P.CAP_KPA,
        "cvar_min_n": P.CVAR_MIN_N,
        "n_records": len(rows),
        "frames_in": tot_in,
        "frames_kept": tot_kept,
        "frames_dropped": tot_in - tot_kept,
        "frac_frames_dropped": round((tot_in - tot_kept) / max(tot_in, 1), 6),
        "records_with_any_dropped_frame": n_any_drop,
        "records_fully_dropped": n_record_drop,
        "fully_clipped_record": {"s": r140["s"], "a": r140["a"], "N": r140["N"],
                                 "kept": r140["kept"]},
        "cross_checks": {
            "C1_records_match_frozen_audit": bool(c1),
            "C1_frozen_value": audit["n_records_with_values_ge_cap"],
            "C2_worst_records_frac_match": bool(c2),
            "C3_fully_clipped_record_all_frames_dropped": bool(c3),
            "C4_s3_actually_changes_input": bool(c4),
        },
        "worst_records": worst,
        "verdict": ("S3_LOGIC_CONSISTENT_WITH_DATA" if all([c1, c2, c3, c4])
                    else "S3_LOGIC_INCONSISTENT"),
        "note": ("本核查只读 presRaw 并统计帧数，不计算任何指标、不接触标签、不拟合。"
                 "布局热度不在 S3 中被筛（TASKSPEC §7 只要求重算 M2–M4）。"),
        "all_records": rows,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"verdict = {out['verdict']}")
    print(f"frames {tot_in} -> {tot_kept} (dropped {tot_in - tot_kept}, "
          f"{out['frac_frames_dropped']:.2%})")
    print(f"records with any dropped frame = {n_any_drop} (frozen audit "
          f"{audit['n_records_with_values_ge_cap']}), fully dropped = {n_record_drop}")
    for k, v in out["cross_checks"].items():
        print(f"  {k} = {v}")
    return 0 if out["verdict"] == "S3_LOGIC_CONSISTENT_WITH_DATA" else 1


if __name__ == "__main__":
    sys.exit(main())
