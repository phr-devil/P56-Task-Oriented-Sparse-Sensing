"""R15 B：把"评价错配"从定性解释升级为可测量的定量关系（只读 + 仅描述统计）。

## 要检验的一句话

`M4a` 在**区域轴**上是等权平均（1/18 每区）。但"份额误差"是一个**归一化**量：
一个区如果只占 0.3% 的接触质量，它的份额误差上界也接近 0.3%，无论你给它多少节点。
因此如果各区的**相对**误差大致同阶，那么 `err_r ≈ c · w_r`（`w_r` = 该区帧均份额），
等权平均就等于**按质量加权**——"18 区等权"几乎是个空操作。

这不是修辞：`err_r ≈ c·w_r` 是一个可拟合、可证伪的关系（R² 与斜率 `c` 都能报），
并且它同时解释三件已实测的事：

1. `freq`/`dopt` 让 8 个冷区**零节点**却几乎不付代价（它们的 `w_r` 太小）；
2. `freq_matched` 硬塞 1 个节点进每个冷区，反而更差（预算从热区被拿走）；
3. 区域尾部（最差 2 区）恒为 {17, 8}，即质量最大的两个区 ⇒ 区域尾部 ≈ 质量加权。

## 边界声明

- 只用**真值统计量** `w_r`（逐帧区域份额的均值）与**已落盘的** `per_region_M4a`。
- **不拟合任何预测模型**、不产生新 Run、不写 `_runs/`。
- `w_r` 是数据集的描述性属性（与 `CS_r` 同一认识论层级），不是模型输入；
  即便按最严口径要求"训练侧"，它也只被用于**解释**已完成的评价，不参与任何选点或拟合。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "p_b"))

import protocol as P  # noqa: E402
import exp_core as EC  # noqa: E402

ARMS = ["region1", "freq", "freq_matched", "dopt"]


def _d(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def rank_avg(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(a, b):
    ra, rb = rank_avg(a), rank_avg(b)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def linfit(x, y):
    """y = a + b x，返回 b, a, R²。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    b, a = np.polyfit(x, y, 1)
    yh = a + b * x
    ss_res = ((y - yh) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return float(b), float(a), float(1 - ss_res / ss_tot if ss_tot > 0 else float("nan"))


def region_weight_shares():
    """逐受试者的帧均区域份额 w_r（仅真值统计量）。"""
    act, region_pos, ns, na = EC.load_geom()
    W = np.zeros((ns, len(region_pos)))
    for s in range(ns):
        acc = np.zeros(len(region_pos))
        n_ok = 0
        for j, xa, keep in EC.iter_subject(s, act):
            xa = xa[:, keep]
            if xa.shape[1] == 0:
                continue
            cs = P.region_shares(xa, region_pos)          # (18,T)，全零帧为 NaN
            ok = np.all(np.isfinite(cs), axis=0)
            if ok.sum() == 0:
                continue
            acc += cs[:, ok].mean(axis=1)
            n_ok += 1
        W[s] = acc / max(n_ok, 1)
    return W


def main():
    with open(HERE / "R15A_TAIL_AXES.json", encoding="utf-8") as f:
        A = json.load(f)
    _, region_pos, ns, na = EC.load_geom()
    n_reg = len(region_pos)
    sizes = np.array([len(r) for r in region_pos], dtype=float)

    W = region_weight_shares()
    w_mean = W.mean(axis=0)
    out = {
        "kind": "READ_ONLY_DESCRIPTIVE_NO_FIT",
        "produced_by": "R15B",
        "source": "_evidence/R15A_TAIL_AXES.json + 真值区域份额（描述统计）",
        "region_weight_share": {
            "mean": w_mean.tolist(),
            "sd_over_subjects": W.std(axis=0, ddof=1).tolist(),
            "min_over_subjects": W.min(axis=0).tolist(),
            "max_over_subjects": W.max(axis=0).tolist(),
            "sensels": sizes.tolist(),
            "top2_regions": np.argsort(-w_mean)[:2].tolist(),
            "top2_share": float(np.sort(w_mean)[::-1][:2].sum()),
            "zero_node_regions_mass_sum_freq": float(
                w_mean[A["coverage"]["freq"]["zero_covered_regions"]].sum()),
            "note": "w_r = 每条记录内逐帧区域份额的均值，再对 21 个活动平均；全零帧已剔除。",
        },
        "law_err_vs_mass": {},
        "contribution_to_M4a": {},
        "per_subject_weight": W.tolist(),
    }

    # ---- 1) err_r ≈ a + b·w_r 的拟合与秩相关（逐臂） ----
    for a in ARMS:
        E = np.array(A["coverage"][a]["region_error_mean"], dtype=float)
        b, c0, r2 = linfit(w_mean, E)
        ratio = E / np.maximum(w_mean, 1e-12)
        out["law_err_vs_mass"][a] = {
            "slope_b": b,
            "intercept_a": c0,
            "r2": r2,
            "spearman": spearman(w_mean, E),
            "relative_error_err_over_w": {
                "mean": float(np.mean(ratio)),
                "sd": float(np.std(ratio, ddof=1)),
                "cv": float(np.std(ratio, ddof=1) / np.mean(ratio)),
                "per_region": ratio.tolist(),
            },
            "zero_node_mass_sum": float(w_mean[[i for i in A["coverage"][a]["zero_covered_regions"]]].sum())
            if A["coverage"][a]["zero_covered_regions"] else 0.0,
        }

    # ---- 2) 每区对 M4a 的贡献份额（等权 1/18 是名义权重） ----
    for a in ARMS:
        E = np.array(A["coverage"][a]["region_error_mean"], dtype=float)
        nominal = np.full(n_reg, 1.0 / n_reg)
        contrib = E / E.sum()                    # 实际贡献份额（因每区名义权重相同）
        order = np.argsort(-contrib)
        top2 = order[:2]
        zero = A["coverage"][a]["zero_covered_regions"]
        out["contribution_to_M4a"][a] = {
            "contrib_share": contrib.tolist(),
            "nominal_weight": float(1.0 / n_reg),
            "top2_regions": top2.tolist(),
            "top2_contrib": float(contrib[top2].sum()),
            "top2_nominal": float(2.0 / n_reg),
            "zero_node_regions": zero,
            "zero_node_contrib": float(contrib[zero].sum()) if zero else 0.0,
            "zero_node_nominal": float(len(zero) / n_reg),
        }

    with open(HERE / "R15B_MISMATCH_LAW.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=_d)
    print("wrote", HERE / "R15B_MISMATCH_LAW.json")

    print("\n区域质量份额 w_r（前 6）",
          [(int(i), round(float(w_mean[i]), 4)) for i in np.argsort(-w_mean)[:6]])
    print("top2 质量份额合计 %.3f（名义权重 %.3f）" % (out["region_weight_share"]["top2_share"], 2 / 18))
    print("\n% -14s %8s %8s %8s %10s" % ("arm", "slope", "R2", "rho", "CV(err/w)"))
    for a in ARMS:
        L = out["law_err_vs_mass"][a]
        print("  %-14s %8.3f %8.3f %8.3f %10.3f"
              % (a, L["slope_b"], L["r2"], L["spearman"], L["relative_error_err_over_w"]["cv"]))
    print("\n对 M4a 的贡献份额")
    for a in ARMS:
        C = out["contribution_to_M4a"][a]
        print("  %-14s top2=%s 贡献=%.3f（名义 %.3f）  零覆盖区贡献=%.4f（名义 %.3f）"
              % (a, C["top2_regions"], C["top2_contrib"], C["top2_nominal"],
                 C["zero_node_contrib"], C["zero_node_nominal"]))


if __name__ == "__main__":
    main()
