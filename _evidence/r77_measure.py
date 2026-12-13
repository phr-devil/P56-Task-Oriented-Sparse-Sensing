# -*- coding: utf-8 -*-
"""R77 · 统一多粒度测量算子 + 成本模型 + 三种比较口径。

动机
----
R55–R76 的"架构对照"不成立：JAPI 吃**被选区域内部的完整压力图**（192×84 场，
未读区填常数），岭回归吃**每区 1–3 个压缩标量**。两者的"测量信息"根本不同，
所以"JAPI 优于岭"不能读成"非线性解码器优于线性解码器"。

本模块把测量显式化：
    z_i = M_i(P) + ε_i
支持 5 种算子，并给出**名义预算 / 有效标量 / 覆盖像素 / 特征维**四本账。

铁律
----
1. 聚合后解码器不得访问被聚合删掉的内部信息。故 `to_field()` 只把聚合值
   **广播回区域**（区域内常数）；`assert_no_hidden_info()` 用"区域内像素重排"
   验证这一点。
2. 标量读出数 ≠ 实体传感器数 ≠ 硬件通道数 ≠ 能耗/成本。本模块只报"数字测量"，
   不做硬件推断。
3. 三种比较口径分开编号，不得混为一个实验：
   - C-R：同区域数（k 相同，标量数随算子变）
   - C-S：同标量预算（Σz 相同，区域数随算子变）
   - C-A：同覆盖面积（cover px 相同）

用法
----
>>> X, meta = measure(P, layout=[38,40,9,21], kind="region_mean")
>>> meta["n_scalars"], meta["coverage_px"], X.shape
>>> plan("C-S", 12)         # 12 个标量下各算子的区域数
"""
import itertools
import json

import numpy as np

R, C = 192, 84
NR, NC = 12, 6
NRG = NR * NC
RH, CW = R // NR, C // NC            # 16 × 14 = 224 px / 区
AREA = RH * CW
KINDS = ("point", "region_mean", "sub2x2", "region_stats", "full")


def region_slices():
    """72 区的 (rslice, cslice)，区 id = row*6 + col。"""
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


def measure(P, layout, kind="region_mean", fill=0.0):
    """对一批压力帧按 `kind` 测量。

    返回 (X, meta)：
      X    (n, d) float32 —— 按 layout 顺序拼接的标量读数
      meta dict —— 成本四本账 + 实际位置 + 覆盖掩码
    """
    if kind not in KINDS:
        raise ValueError("unknown measurement kind %r; expected %r" % (kind, KINDS))
    P = _as_float(P)
    n = P.shape[0]
    lay = [int(r) for r in layout]
    if len(set(lay)) != len(lay):
        raise ValueError("layout has duplicate regions: %r" % (lay,))
    feats, pos, cover = [], [], np.zeros((R, C), bool)
    P64 = P.astype(np.float64)                          # 累加用 float64，避免求和顺序噪声
    for r in lay:
        ys, xs = RSLICES[r]
        blk = P64[:, ys, xs]                            # (n,16,14)
        cover[ys, xs] = True
        if kind == "point":
            cy, cx = int((ys.start + ys.stop - 1) // 2), int((xs.start + xs.stop - 1) // 2)
            feats.append(blk[:, cy - ys.start, cx - xs.start][:, None])
            pos.append((cx, cy))
        elif kind == "region_mean":
            feats.append(blk.reshape(n, -1).mean(1)[:, None])
            pos.append(tuple(CENTERS[r]))
        elif kind == "sub2x2":
            h2, w2 = RH // 2, CW // 2
            quad = [blk[:, :h2, :w2], blk[:, :h2, w2:], blk[:, h2:, :w2], blk[:, h2:, w2:]]
            feats.append(np.stack([q.reshape(n, -1).mean(1) for q in quad], 1))
            pos.append(tuple(CENTERS[r]))
        elif kind == "region_stats":
            f = blk.reshape(n, -1)
            feats.append(np.stack([f.mean(1), f.max(1), f.std(1)], 1))
            pos.append(tuple(CENTERS[r]))
        else:  # full
            feats.append(blk.reshape(n, -1))
            pos.append(tuple(CENTERS[r]))
    X = np.concatenate(feats, 1).astype(np.float32) if feats else np.zeros((n, 0), np.float32)
    per_region = {"point": 1, "region_mean": 1, "sub2x2": 4,
                  "region_stats": 3, "full": AREA}[kind]
    meta = {
        "kind": kind,
        "layout": lay,
        "n_regions": len(lay),
        "nominal_budget_regions": len(lay),
        "n_scalars": int(per_region * len(lay)),
        "scalars_per_region": per_region,
        "coverage_px": int(cover.sum()),
        "coverage_frac": float(cover.sum()) / (R * C),
        "feature_dim": int(X.shape[1]),
        "nominal_positions_px_colrow": [list(map(float, p)) for p in pos],
        "needs_position_input": kind == "point",   # 单点需知道自己测了哪里（布局已知则否）
        "spatial_granularity_px": (1 if kind == "point" else
                                   56 if kind == "sub2x2" else AREA),
        "fill_value": float(fill),
    }
    meta["_cover"] = cover
    meta["_X"] = X
    return X, meta


def to_field(X, meta, fill=0.0):
    """把聚合读数**广播回区域**，得到 (n,192,84) 场 + 覆盖掩码。

    这是"信息不增"的重建：区域内为常数（point 只在中心像素）。
    任何下游解码器看这个场，能用的信息就等于 X。
    """
    X = np.asarray(X, np.float32)
    if X.ndim == 1:
        X = X[None]
    n = X.shape[0]
    F = np.full((n, R, C), float(fill), np.float32)
    kk = meta["kind"]
    lay = meta["layout"]
    for i, r in enumerate(lay):
        ys, xs = RSLICES[r]
        if kk == "point":
            cx, cy = meta["nominal_positions_px_colrow"][i]
            F[:, int(cy), int(cx)] = X[:, i]
        elif kk == "region_mean":
            F[:, ys, xs] = X[:, i][:, None, None]
        elif kk == "sub2x2":
            h2, w2 = RH // 2, CW // 2
            F[:, ys.start:ys.start + h2, xs.start:xs.start + w2] = X[:, 4 * i + 0][:, None, None]
            F[:, ys.start:ys.start + h2, xs.start + w2:xs.stop] = X[:, 4 * i + 1][:, None, None]
            F[:, ys.start + h2:ys.stop, xs.start:xs.start + w2] = X[:, 4 * i + 2][:, None, None]
            F[:, ys.start + h2:ys.stop, xs.start + w2:xs.stop] = X[:, 4 * i + 3][:, None, None]
        elif kk == "region_stats":
            # 只广播均值；max/std 无空间位置，不进像素场（并列在特征里）
            F[:, ys, xs] = X[:, 3 * i][:, None, None]
        else:
            F[:, ys, xs] = X[:, AREA * i:AREA * (i + 1)].reshape(n, RH, CW)
    return F, meta["_cover"]


# ------------------------------------------------------------------ 成本模型
def cost(kind, k):
    """名义/有效预算与覆盖。`k` = 区域数。"""
    per = {"point": 1, "region_mean": 1, "sub2x2": 4,
           "region_stats": 3, "full": AREA}[kind]
    cov = k * (1 if kind == "point" else AREA)
    return {"kind": kind, "n_regions": int(k), "nominal_budget_regions": int(k),
            "n_scalars": int(per * k), "coverage_px": int(cov),
            "coverage_frac": float(cov) / (R * C),
            "scalars_per_region": per,
            "note": "标量数≠传感器数≠硬件通道≠能耗；本表只描述数字测量"}


def min_k_for(kind, scalars):
    per = {"point": 1, "region_mean": 1, "sub2x2": 4,
           "region_stats": 3, "full": AREA}[kind]
    return int(np.ceil(scalars / float(per)))


def plan(objective, value, kinds=KINDS, k_max=72):
    """三种口径的换算表。

    objective:
      "C-R"：同区域数（value = k）
      "C-S"：同标量预算（value = Σz）
      "C-A"：同覆盖像素（value = px）

    返回 {kind: {"k":…, "feasible":…, ...}}
    """
    obj = objective.upper().replace("_", "-")
    out = {}
    for kd in kinds:
        if obj == "C-R":
            k = int(value)
            feasible = 1 <= k <= k_max
        elif obj == "C-S":
            k = min_k_for(kd, int(value))
            feasible = 1 <= k <= k_max
        elif obj == "C-A":
            per_px = 1 if kd == "point" else AREA
            k = int(np.ceil(int(value) / float(per_px)))
            # point 复现同样覆盖需要密集打点，标量数=像素数，实际不可视为"同预算"
            feasible = 1 <= k <= k_max
        else:
            raise ValueError("objective must be C-R / C-S / C-A, got %r" % (objective,))
        c = cost(kd, k)
        c["k"] = k
        c["feasible"] = bool(feasible)
        if obj == "C-A" and kd == "point":
            c["caveat"] = ("point 达到同覆盖需 k=覆盖像素数，标量预算远大于其它算子；"
                           "不得当成同预算比较")
        out[kd] = c
    return out


# ------------------------------------------------------------------ 泄漏自检
def assert_no_hidden_info(P, layout, kind, seed=0, tol=1e-6):
    """在"聚合粒度以下"的扰动下读数必须不变 ⇒ 测量确实只暴露聚合后的信息。

    检验按粒度定义：
      point        —— 改区内除中心像素外的全部像素，读数不变
      sub2x2       —— 在**每个子块内部**重排，读数不变
      region_mean  —— 整区重排，读数不变
      region_stats —— 整区重排（max/std 亦不变）
      full         —— 全量保留，本检验不适用

    返回 dict(ok, max_abs_diff, kind, note)。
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
            blk = Q[0, ys, xs]
            blk[:] = rng.uniform(0, 255, size=blk.shape)
            blk[cy - ys.start, cx - xs.start] = P[0, ys, xs][cy - ys.start, cx - xs.start]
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
        note += "；单点测量无聚合，覆盖仅 1 px/区"
    return {"ok": bool(ok), "max_abs_diff": d, "kind": kind, "note": note}


def audit(P, layout, kinds=KINDS, seed=0):
    return {"kinds": {kd: assert_no_hidden_info(P, layout, kd, seed) for kd in kinds},
            "cost": {kd: cost(kd, len(layout)) for kd in kinds},
            "plans": {"C-R": plan("C-R", len(layout)),
                      "C-S": plan("C-S", cost("region_mean", len(layout))["n_scalars"]),
                      "C-A": plan("C-A", len(layout) * AREA)}}


if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import r56_lib as L

    ds = L.Data()
    lay = [38, 40, 9, 21]
    rep = audit(ds.P[:8], lay)
    for kd in KINDS:
        a, c = rep["kinds"][kd], rep["cost"][kd]
        print("%-12s ok=%-5s  scalars=%3d  cover=%5d px  feat=%4d  max|Δ|=%.2e"
              % (kd, a["ok"], c["n_scalars"], c["coverage_px"],
                 c["n_scalars"], a["max_abs_diff"] or 0.0))
    print("C-S(12 scalars):", {k: v["k"] for k, v in rep["plans"]["C-S"].items()})
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out", "R77MEAS.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({k: v for k, v in rep.items()}, f, ensure_ascii=False, indent=1,
                  default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))
    print("wrote", out)
