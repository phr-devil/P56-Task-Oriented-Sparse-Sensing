# -*- coding: utf-8 -*-
"""R77 · 统一多粒度测量算子 + 成本模型 + 三种比较口径（v2）。

R77-A 版本的四个实际缺陷（本轮修复）
--------------------------------
M1  `to_field` 对 `region_stats` 只广播均值，而向量模型拿到 (均值, 最大值, 标准差)
    三列 ⇒ 场模型与向量模型看到的**不是同一份信息**，"架构比较"无效。
v2：`to_field` 输出 (n, c, R, C) 多通道无损编码，c = 每区读数个数。
M2  `point` 在 `measure()` 里把 `coverage` 记成整区（224 px），在 `cost()` 里却记 1 px。
v2：分四本账，`point` 的名义覆盖与实际支持都是 **1 px/区**。
M3  `region_stats` 的 3 个输出被当成"3 次采样"。v2：显式区分
    `n_readouts`（独立标量读数）/ `n_samples_per_region`（底层像素采样数）/
    `n_derived`（由多样本聚合出的派生量）。
M4  `plan("C-S", B)` 用 `ceil(B/per)` ⇒ B=12 时 `region_stats` 取 k=4（12 个读数）
    刚好可行，但 `full` 用 `ceil(12/224)=1` 得到 k=1、实际要 224 个读数，
    却仍标 `feasible=True`。v2：用 `floor(B/per)` + 显式 `cost<=B` 判定。

另外两条口径纪律（写进 meta，供论文引用）
--------------------------------------
- **算子作用域**：`measure()` 作用于传入数组本身。R77-B 的规范域是
  `r77_prep` 的 log1p 标准化场 `xn`。因此 `region_mean` 是**标准化对数压力的均值**，
  **不是**物理平均压力；两者单调相关但不线性等值，**不可混引**（meta["source"]）。
- **聚合不可回读**：`to_field` 只把聚合值广播回区域；`assert_no_hidden_info`
  按粒度定义施加扰动验证输出逐位不变。

三种比较口径（不得混为一个实验）
------------------------------
- **C-R** 同区域数 k：标量预算随算子变。
- **C-S** 同标量预算 B：k = floor(B / per)，`feasible ⇔ k>=1 且 k*per<=B`。
- **C-A** 同覆盖像素：在**等面积固定分区**下 C-A 与 C-R 完全重合
  （同样 k 个区 ⇒ 同样覆盖），故本仓库不把 C-A 当作独立实验重复跑
  （`plan()` 会返回 `equivalent_to` 字段说明这一点）。
"""
import json

import numpy as np

R, C = 192, 84
NR, NC = 12, 6
NRG = NR * NC
RH, CW = R // NR, C // NC            # 16 × 14 = 224 px / 区
AREA = RH * CW
KINDS = ("point", "region_mean", "sub2x2", "region_stats", "full")

# 每区：独立标量读数个数 / 底层像素采样数 / 派生特征个数 / 实际空间支持 px
PER_READOUT = {"point": 1, "region_mean": 1, "sub2x2": 4, "region_stats": 3, "full": AREA}
PER_SAMPLES = {"point": 1, "region_mean": AREA, "sub2x2": AREA,
               "region_stats": AREA, "full": AREA}
PER_DERIVED = {"point": 0, "region_mean": 0, "sub2x2": 0, "region_stats": 3, "full": 0}
PER_SUPPORT = {"point": 1, "region_mean": AREA, "sub2x2": AREA,
               "region_stats": AREA, "full": AREA}
# 场的通道数（full 的 224 个读数是**像素**，不是 224 个通道）
PER_CHANNEL = {"point": 1, "region_mean": 1, "sub2x2": 4, "region_stats": 3, "full": 1}


def region_slices():
    """72 区的 (yslice, xslice)，区 id = row*6 + col。"""
    out = []
    for i in range(NR):
        for j in range(NC):
            out.append((slice(i * RH, (i + 1) * RH), slice(j * CW, (j + 1) * CW)))
    return out


RSLICES = region_slices()


def region_centers():
    """区中心像素坐标 (col, row) —— 与 r55_data.J 的 (x=col, y=row) 一致。"""
    out = []
    for (ys, xs) in RSLICES:
        out.append(((xs.start + xs.stop - 1) / 2.0, (ys.start + ys.stop - 1) / 2.0))
    return np.array(out, np.float32)


CENTERS = region_centers()


def _as_float(P):
    P = np.asarray(P)
    if P.ndim == 2:
        P = P[None]
    return P.astype(np.float32)


def measure(P, layout, kind="region_mean", fill=0.0, source="xn"):
    """对一批压力帧按 `kind` 测量。

    `P` 可以是原始压力（source="raw"）或标准化对数场（source="xn"，R77-B 规范域）。
    `source` 只写进 meta，不做任何变换——算子作用域必须由调用方保证一致。

    返回 (X, meta)：X (n,d) float32；meta 含四本账 + 位置 + 覆盖掩码。
    """
    if kind not in KINDS:
        raise ValueError("unknown measurement kind %r; expected %r" % (kind, KINDS))
    P = _as_float(P)
    n = P.shape[0]
    lay = [int(r) for r in layout]
    if len(set(lay)) != len(lay):
        raise ValueError("layout has duplicate regions: %r" % (lay,))
    feats, pos = [], []
    nomin = np.zeros((R, C), bool)          # 名义区域足迹（用于名义覆盖）
    supp = np.zeros((R, C), bool)           # 实际物理支持（point 只有 1 px）
    P64 = P.astype(np.float64)              # float64 累加，避免求和顺序噪声
    for r in lay:
        ys, xs = RSLICES[r]
        blk = P64[:, ys, xs]
        nomin[ys, xs] = True
        if kind == "point":
            cy, cx = int((ys.start + ys.stop - 1) // 2), int((xs.start + xs.stop - 1) // 2)
            feats.append(blk[:, cy - ys.start, cx - xs.start][:, None])
            pos.append((cx, cy))
            supp[cy, cx] = True
        elif kind == "region_mean":
            feats.append(blk.reshape(n, -1).mean(1)[:, None])
            pos.append(tuple(CENTERS[r]))
            supp[ys, xs] = True
        elif kind == "sub2x2":
            h2, w2 = RH // 2, CW // 2
            quad = [blk[:, :h2, :w2], blk[:, :h2, w2:], blk[:, h2:, :w2], blk[:, h2:, w2:]]
            feats.append(np.stack([q.reshape(n, -1).mean(1) for q in quad], 1))
            pos.append(tuple(CENTERS[r]))
            supp[ys, xs] = True
        elif kind == "region_stats":
            f = blk.reshape(n, -1)
            feats.append(np.stack([f.mean(1), f.max(1), f.std(1)], 1))
            pos.append(tuple(CENTERS[r]))
            supp[ys, xs] = True
        else:  # full
            feats.append(blk.reshape(n, -1))
            pos.append(tuple(CENTERS[r]))
            supp[ys, xs] = True
    X = np.concatenate(feats, 1).astype(np.float32) if feats else np.zeros((n, 0), np.float32)
    per = PER_READOUT[kind]
    meta = {
        "kind": kind, "layout": lay, "source": source,
        "n_regions": len(lay),
        # --- 四本账：互不替代 ---
        "nominal_cover_px": int(nomin.sum()),              # 名义区域足迹
        "actual_support_px": int(supp.sum()),              # 实际被采样的像素
        "n_readouts": int(per * len(lay)),                 # 独立标量读数
        "n_samples_per_region": int(PER_SAMPLES[kind]),    # 底层像素采样
        "n_samples_total": int(PER_SAMPLES[kind] * len(lay)),
        "n_derived_per_region": int(PER_DERIVED[kind]),    # 由多样本聚合出的量
        "feature_dim": int(X.shape[1]),                    # 解码器输入维数
        # --- 位置与粒度 ---
        "nominal_positions_px_colrow": [list(map(float, p)) for p in pos],
        "spatial_granularity_px": (1 if kind == "point" else
                                   (RH // 2) * (CW // 2) if kind == "sub2x2" else AREA),
        "needs_position_input": kind == "point",
        "fill_value": float(fill),
        "units_note": ("标量读数≠传感器数≠硬件通道≠能耗；本表只描述数字测量"),
    }
    # 兼容旧字段名（R77-A 的 down-stream 代码用 n_scalars / coverage_px）
    meta["n_scalars"] = meta["n_readouts"]
    meta["coverage_px"] = meta["actual_support_px"]
    meta["coverage_frac"] = float(meta["actual_support_px"]) / (R * C)
    meta["_cover"] = nomin | supp
    meta["_support"] = supp
    meta["_X"] = X
    return X, meta


def to_grid(X, meta, fill=0.0):
    """把读数重排成**区域格**表示 (n, c+1, 12, 6)；末通道是观测掩码。

    适合"区域级"测量（point / region_mean / sub2x2 / region_stats）——
    这些算子的信息本来就落在 12×6 的区域格上，格表示是**无损**的。
    `full` 不能在区域格上无损表示（每区 224 个独立像素），故拒绝。
    """
    X = np.asarray(X, np.float32)
    if X.ndim == 1:
        X = X[None]
    kk = meta["kind"]
    if kk == "full":
        raise ValueError("full 不能在区域格上无损表示；请用 to_field")
    n = X.shape[0]
    c = PER_CHANNEL[kk]
    G = np.full((n, c + 1, NR, NC), float(fill), np.float32)
    for i, r in enumerate(meta["layout"]):
        row, col = divmod(int(r), NC)
        G[:, :c, row, col] = X[:, i * c:(i + 1) * c]
        G[:, c, row, col] = 1.0
    return G


def to_field(X, meta, fill=0.0):
    """把读数**无损**重编码成多通道场 (n, c, R, C) + 覆盖掩码。

    c = 每区读数个数。每个通道都是"区域常数广播"或"实际像素"，
    所以场模型能用的信息**恰好**等于 X，不多也不少。
    """
    X = np.asarray(X, np.float32)
    if X.ndim == 1:
        X = X[None]
    n = X.shape[0]
    kk = meta["kind"]
    lay = meta["layout"]
    c = PER_CHANNEL[kk]
    F = np.full((n, c, R, C), float(fill), np.float32)
    cover = np.zeros((R, C), bool)
    for i, r in enumerate(lay):
        ys, xs = RSLICES[int(r)]
        if kk == "point":
            cx, cy = meta["nominal_positions_px_colrow"][i]
            F[:, 0, int(cy), int(cx)] = X[:, i]
            cover[int(cy), int(cx)] = True
        elif kk == "region_mean":
            F[:, 0, ys, xs] = X[:, i][:, None, None]
            cover[ys, xs] = True
        elif kk == "sub2x2":
            h2, w2 = RH // 2, CW // 2
            F[:, 0, ys.start:ys.start + h2, xs.start:xs.start + w2] = X[:, 4 * i + 0][:, None, None]
            F[:, 1, ys.start:ys.start + h2, xs.start + w2:xs.stop] = X[:, 4 * i + 1][:, None, None]
            F[:, 2, ys.start + h2:ys.stop, xs.start:xs.start + w2] = X[:, 4 * i + 2][:, None, None]
            F[:, 3, ys.start + h2:ys.stop, xs.start + w2:xs.stop] = X[:, 4 * i + 3][:, None, None]
            cover[ys, xs] = True
        elif kk == "region_stats":
            # M1 修复：三通道分别广播 mean / max / std，信息不丢
            for ch in range(3):
                F[:, ch, ys, xs] = X[:, 3 * i + ch][:, None, None]
            cover[ys, xs] = True
        else:  # full
            F[:, 0, ys, xs] = X[:, AREA * i:AREA * (i + 1)].reshape(n, RH, CW)
            cover[ys, xs] = True
    mask = np.broadcast_to(cover[None], F.shape).astype(np.float32)
    return F, mask


# ------------------------------------------------------------------ 成本模型
def cost(kind, k):
    """四本账 + 标量预算。`k` = 区域数（必须为整数）。"""
    k = int(k)
    per = PER_READOUT[kind]
    d = {"kind": kind, "n_regions": k,
         "nominal_budget_regions": k,
         "n_readouts": per * k,
         "n_samples_per_region": PER_SAMPLES[kind],
         "n_samples_total": PER_SAMPLES[kind] * k,
         "n_derived_per_region": PER_DERIVED[kind],
         "nominal_cover_px": k * AREA,
         "actual_support_px": k * PER_SUPPORT[kind],
         "coverage_frac": float(k * PER_SUPPORT[kind]) / (R * C),
         "scalars_per_region": per,
         "note": "标量读数≠传感器数≠硬件通道≠能耗；本表只描述数字测量"}
    d["n_scalars"] = d["n_readouts"]          # 兼容别名
    d["coverage_px"] = d["actual_support_px"]  # 兼容别名（= 实际支持，不是名义足迹）
    return d


def min_k_for(kind, scalars):
    """达到 `scalars` 个读数所需的最小区域数（向上取整，仅用于下界查询）。"""
    per = PER_READOUT[kind]
    return int(-(-int(scalars) // per))


def max_k_within(kind, budget):
    """在**不超预算**前提下最多能取几个区（floor）——C-S 的唯一合法算法。"""
    per = PER_READOUT[kind]
    return int(int(budget) // per)


def plan(objective, value, kinds=KINDS, k_max=NRG):
    """三种口径的换算表。

    C-S 的铁律：`k = floor(B / per)`，`feasible ⇔ 1 <= k <= k_max 且 k*per <= B`。
    B 小于每区读数个数时该算子**不可行**（例如 B=12 的 full：需 224 个读数）。
    """
    obj = objective.upper().replace("_", "-")
    out = {}
    for kd in kinds:
        per = PER_READOUT[kd]
        if obj == "C-R":
            k = int(value)
            feasible = 1 <= k <= k_max
            reason = "ok" if feasible else "k 越界"
            budget = per * k
        elif obj == "C-S":
            budget = int(value)
            k = max_k_within(kd, budget)
            feasible = (1 <= k <= k_max) and (k * per <= budget)
            reason = ("ok" if feasible else
                      ("该算子每区需 %d 个读数 > 预算 %d" % (per, budget)
                       if per > budget else "k 越界"))
        elif obj == "C-A":
            px = int(value)
            # 同覆盖像素 ⇒ 每区实际支持不同，point 需要 px 个区（1 px/区）
            k = max(1, int(np.ceil(px / float(PER_SUPPORT[kd]))))
            feasible = 1 <= k <= k_max
            reason = "ok" if feasible else ("point 达到同覆盖需 k=%d > k_max=%d" % (k, k_max)
                                            if kd == "point" else "k 越界")
            budget = per * k
        else:
            raise ValueError("objective must be C-R / C-S / C-A, got %r" % (objective,))
        c = cost(kd, k)
        c.update({"k": k, "budget_scalars": budget, "feasible": bool(feasible),
                  "reason": reason})
        if obj == "C-A":
            c["equivalent_to"] = ("等面积固定分区下，非 point 算子的 C-A 与 C-R 重合"
                                  "（同 k 个区 ⇒ 同覆盖），不重复跑")
        if obj == "C-S" and kd == "point":
            c["caveat"] = ("point 每区只测 1 px，达到同覆盖需要 k=覆盖像素数，"
                           "标量预算与其它算子不可比")
        if obj == "C-A" and kd == "point":
            c["caveat"] = ("point 的实际支持 1 px/区：同覆盖像素需要 k=px 个区，"
                           "标量预算爆炸，不得与其它算子并列为同预算/同区域比较")
        out[kd] = c
    return out


def frontier(objective, kinds=KINDS, values=(4, 8, 12, 24, 48), k_max=NRG):
    """给定口径下，各算子的 (k, 读数, 支持 px) 前沿；不可行点显式留空。"""
    rows = []
    for v in values:
        pl = plan(objective, v, kinds, k_max)
        for kd, c in pl.items():
            rows.append({"objective": objective, "value": v, "kind": kd,
                         "k": c["k"], "n_readouts": c["n_readouts"],
                         "actual_support_px": c["actual_support_px"],
                         "feasible": c["feasible"], "reason": c["reason"]})
    return rows


# ------------------------------------------------------------------ 泄漏自检
def assert_no_hidden_info(P, layout, kind, seed=0, tol=1e-6):
    """在"聚合粒度以下"的扰动下读数必须不变 ⇒ 测量确实只暴露聚合后的信息。

    按粒度定义扰动：
      point        只保留中心像素，其余像素改成随机值
      sub2x2       每个子块内部重排
      region_mean  整区重排
      region_stats 整区重排（mean/max/std 均不变）
      full         本检验不适用（信息本就全量）
    """
    if kind == "full":
        return {"ok": True, "max_abs_diff": None,
                "note": "full 保留全部像素，聚合检验不适用（信息本就全量）"}
    P = _as_float(P)[:1]
    rng = np.random.RandomState(seed)
    Q = P.copy()
    for r in layout:
        ys, xs = RSLICES[int(r)]
        if kind == "point":
            cy, cx = int((ys.start + ys.stop - 1) // 2), int((xs.start + xs.stop - 1) // 2)
            keep = P[0, ys, xs][cy - ys.start, cx - xs.start]
            blk = Q[0, ys, xs]
            blk[:] = rng.uniform(0, 255, size=blk.shape)
            blk[cy - ys.start, cx - xs.start] = keep
        elif kind == "sub2x2":
            h2, w2 = RH // 2, CW // 2
            for (a, b), (c, d) in (((ys.start, ys.start + h2), (xs.start, xs.start + w2)),
                                   ((ys.start, ys.start + h2), (xs.start + w2, xs.stop)),
                                   ((ys.start + h2, ys.stop), (xs.start, xs.start + w2)),
                                   ((ys.start + h2, ys.stop), (xs.start + w2, xs.stop))):
                sub = Q[0, a:b, c:d]
                flat = sub.reshape(-1).copy()
                rng.shuffle(flat)
                Q[0, a:b, c:d] = flat.reshape(sub.shape)
        else:
            blk = Q[0, ys, xs].copy()
            flat = blk.reshape(-1)
            rng.shuffle(flat)
            Q[0, ys, xs] = flat.reshape(blk.shape)
    X1, _m1 = measure(P, layout, kind)
    X2, _m2 = measure(Q, layout, kind)
    d = float(np.abs(X1 - X2).max()) if X1.size else 0.0
    ok = d <= tol
    note = ("粒度以下的改动不影响读数 ⇒ 无隐藏高分辨率信息" if ok
            else "读数随粒度以下改动变化 ⇒ 测量未真正聚合")
    if kind == "region_stats":
        note += "；max/std 保留散布但不含位置信息"
    if kind == "point":
        note += "；单点测量无聚合，实际支持仅 1 px/区"
    return {"ok": bool(ok), "max_abs_diff": d, "kind": kind, "note": note}


def audit(P, layout, kinds=KINDS, seed=0):
    return {"version": "r77-measure-v2",
            "kinds": {kd: assert_no_hidden_info(P, layout, kd, seed) for kd in kinds},
            "cost": {kd: cost(kd, len(layout)) for kd in kinds},
            "plans": {"C-R": plan("C-R", len(layout)),
                      "C-S": plan("C-S", cost("region_mean", len(layout))["n_readouts"]),
                      "C-S@12": plan("C-S", 12),
                      "C-A": plan("C-A", len(layout) * AREA)}}


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import r56_lib as L

    ds = L.Data()
    lay = [38, 40, 9, 21]
    rep = audit(ds.xn[:8], lay)
    for kd in KINDS:
        a, c = rep["kinds"][kd], rep["cost"][kd]
        print("%-12s ok=%-5s readouts=%3d samples=%4d  support=%4d px  feat=%4d  max|Δ|=%.2e"
              % (kd, a["ok"], c["n_readouts"], c["n_samples_total"],
                 c["actual_support_px"], c["n_readouts"], a["max_abs_diff"] or 0.0))
    print("C-S@12:", {k: (v["k"], v["feasible"]) for k, v in rep["plans"]["C-S@12"].items()})
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out", "R77MEAS.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1,
                  default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))
    print("wrote", out)
