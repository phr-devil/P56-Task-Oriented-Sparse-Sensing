# -*- coding: utf-8 -*-
"""R77-C/D · §5 外部验证：BedPress（压力垫 → 11 个压力质心）。

数据
----
`_data_staging/R55/bedpress_cfg.npz`（Zenodo 10.5281/zenodo.21714898, CC BY 4.0）
325 个静态配置 = 13 受试者 × 5 床垫 × 5 试次（已核对：无重复 (sid,matt,trial)、
无 NaN、无全零压力图、每受试者恰好 25 个配置）。压力图 26×64；标签 `C11` 是
11 个压力质心在**垫面像素坐标**下的位置（x∈[7.36,70.43]、y∈[0.09,25.20]）。

标签来源、单位与任务性质（如实标注）
------------------------------------
`C11` **直接取自源数据包自带的标签字段**：`{subject}/{trial}/label/centroid/*.pkl` 的
`"centroids"` 数组（见 `r56_bedcfg.py` 的读取路径），每个配置取 10 帧均值。因此：

- **来源**：数据集作者从压力场算出的 11 个压力质心，属**压力场派生量**，不是独立测量通道；
- **单位**：垫面像素坐标（26×64 网格的原生像素；x∈[7.36,70.43]、y∈[0.09,25.20]），
  未换算物理长度，跨记录不可比；
- **任务性质**：输入是同一压力场（标准化对数后降采样），标签是**同一模态派生**的空间描述量
  ⇒ 这是"压力场 → 压力场派生质心"的原生任务，**不是**从稀疏接触反推独立人体关节真值；
- **未用目标**：源包同时提供 SMPL 参数（`body_pose`/`global_orient`/`transl`/`betas`，
  本缓存存为 `aa`/`tr`/`betas`），但那**不是**本实验的预测目标，也未参与选择或评价。

缓存只保存了 11 个质心坐标，**没有保存质心到身体部位的映射**，因此本文只把它
当作"11 个空间量"处理，**不主张**解剖学对应（不称"头/肩/臀/足跟"）。原数据集的
质心定义（哪 11 个、如何聚类）需回原论文核对，属已知缺口，本轮不做推测。

R77-D 修复（§2.2）
-----------------
B1  **标准化尺度泄漏**。R77-C 用 `C[:,:,0].std() / C[:,:,1].std()`（**全体
    325 个配置，含外层测试受试者**）做目标标准化尺度。这是把测试集信息带进
    设计侧。本版尺度只由**设计训练主体** `dtr` 拟合；`--compare-scale` 会同时
    跑"全体尺度"作为对照，量化泄漏对原始单位误差与设计评分的影响。
B2  **聚合口径未声明**。R77-C 只报配置等权均值。本版同时报配置等权与主体等权
    （每受试者 25 个配置，两者接近但不等），并给主体级配对差与 CI。
B3  **搜索器与 SLP 不一致**。R77-C 的 BedPress 版是"6 轮、单起点、候选上限 12"
    的简化局部搜索，而 SLP 版是"3 起点 + 6 算子 + 6000 次评估"。本版对齐为
    3 起点 + 同算子集 + 同 6000 次评估上限（该数据集单次评估 ~1 ms，成本可忽略），
    并逐方法记录实际调用数。`realloc`（区间预算重分配）在全部解为 region_mean
    时等价于 `swap`，故未单独实现，此处显式声明。
B4  **不宣称跨数据集零样本迁移**。两数据集的任务、分辨率、标签空间、主体划分
    都不同，本文只做"方法论在同一结构上的原生任务复验"。

任务与 SLP 的关系
----------------
同一个"稀疏多粒度测量 → 空间量预测"结构，但**原生任务、原生分辨率、原生主体
划分**完全不同：SLP 是 14 关节（身体坐标），BedPress 是 11 个压力质心（垫面
坐标）。因此**不把两者像素误差直接比较**，只检验方法论层面的可复现性：

1. 同标量预算下，"空间覆盖（region_mean）"是否仍优于"区内细节（sub2x2/region_stats）"；
2. 任务导向布局是否仍优于能量序 / 均匀 / 随机；
3. 联合粒度—布局搜索是否仍有增益。

设计侧/评价侧同样分离：布局只在训练受试者内部的设计验证集上选，外层受试者
只用于冻结评价。
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r77c_common as CM           # noqa: E402

NPZ = os.path.join(HERE, "..", "_data_staging", "R55", "bedpress_cfg.npz")
NH, NW = 13, 8                     # 区域网格
RH, CW = 26 // NH, 64 // NW        # 2 × 8 = 16 px / 区
NRG = NH * NW
PER = {"point": 1, "region_mean": 1, "region_stats": 3, "sub2x2": 4}
LOW = ("region_mean", "region_stats", "sub2x2")
UP = {"region_mean": "region_stats", "region_stats": "sub2x2", "sub2x2": None}
DOWN = {"sub2x2": "region_stats", "region_stats": "region_mean", "region_mean": None}
MAX_CALLS = 6000                   # 与 SLP 版 r77c_joint 对齐


def load():
    z = np.load(NPZ, allow_pickle=True)
    return (np.asarray(z["P"], np.float32), np.asarray(z["C11"], np.float32),
            np.asarray(z["sid"]).astype(int), np.asarray(z["matt"]).astype(int),
            np.asarray(z["trial"]).astype(int))


def audit():
    """数据有效性核查（§2.2 要求逐项核对）。"""
    P, C, sid, matt, trial = load()
    flat = P.reshape(len(P), -1)
    keys = list(zip(sid.tolist(), matt.tolist(), trial.tolist()))
    return {
        "n_config": int(len(P)),
        "n_subject": int(len(np.unique(sid))),
        "n_mattress": int(len(np.unique(matt))),
        "n_trial": int(len(np.unique(trial))),
        "per_subject_n": {int(s): int((sid == s).sum()) for s in np.unique(sid)},
        "n_duplicate_key": int(len(keys) - len(set(keys))),
        "n_nan_P": int(np.isnan(P).sum()),
        "n_nan_C": int(np.isnan(C).sum()),
        "n_allzero_config": int((flat.max(1) <= 0).sum()),
        "P_range": [float(P.min()), float(P.max())],
        "C_range": {"x": [float(C[:, :, 0].min()), float(C[:, :, 0].max())],
                    "y": [float(C[:, :, 1].min()), float(C[:, :, 1].max())]},
        "label_semantics": ("11 个压力质心的垫面像素坐标；缓存未保存质心→身体部位映射，"
                            "故按 11 个空间量处理，不主张解剖学对应"),
        "unit": "垫面像素坐标（x 沿 64 列、y 沿 26 行）",
    }


def block(r):
    i, j = divmod(int(r), NW)
    return slice(i * RH, (i + 1) * RH), slice(j * CW, (j + 1) * CW)


def feats(P, layout, gran):
    """按逐区粒度测一批帧，返回 (n, sum per)。"""
    out = []
    for r, g in zip(layout, gran):
        ys, xs = block(r)
        blk = P[:, ys, xs].astype(np.float64)
        n = blk.shape[0]
        f = blk.reshape(n, -1)
        if g == "point":
            out.append(blk[:, RH // 2, CW // 2][:, None])
        elif g == "region_mean":
            out.append(f.mean(1)[:, None])
        elif g == "sub2x2":
            h2, w2 = RH // 2, CW // 2
            qs = [blk[:, :h2, :w2], blk[:, :h2, w2:], blk[:, h2:, :w2], blk[:, h2:, w2:]]
            out.append(np.stack([q.reshape(n, -1).mean(1) for q in qs], 1))
        elif g == "region_stats":
            out.append(np.stack([f.mean(1), f.max(1), f.std(1)], 1))
        else:
            raise ValueError(g)
    return np.concatenate(out, 1) if out else np.zeros((P.shape[0], 0))


def energy_order(P):
    x = P.reshape(len(P), NH, RH, NW, CW).mean((0, 2, 4)).reshape(-1)
    return np.argsort(-x)


def uniform_layout(k):
    pts = np.array([[i, j] for i in range(NH) for j in range(NW)], float)
    c = np.array([(NH - 1) / 2.0, (NW - 1) / 2.0])
    sel = [int(np.argmin(((pts - c) ** 2).sum(1)))]
    d = ((pts - pts[sel[0]]) ** 2).sum(1)
    while len(sel) < k:
        nxt = int(np.argmax(d))
        sel.append(nxt)
        d = np.minimum(d, ((pts - pts[nxt]) ** 2).sum(1))
    return sel


class Fit:
    """固定 α 的岭回归（目标已按设计训练侧尺度归一化）。"""

    def __init__(self, alpha=1.0):
        self.a = float(alpha)

    def fit(self, X, Y):
        self.mu = X.mean(0)
        sd = X.std(0)
        sd[sd < 1e-6] = 1.0          # 常数列（无接触区）不做标准化，避免数值爆炸
        self.sd = sd
        Z = np.hstack([(X - self.mu) / self.sd, np.ones((len(X), 1))])
        A = Z.T @ Z + self.a * np.eye(Z.shape[1])
        A[-1, -1] -= self.a
        self.W = np.linalg.solve(A, Z.T @ Y)
        return self

    def predict(self, X):
        Z = np.hstack([(X - self.mu) / self.sd, np.ones((len(X), 1))])
        return Z @ self.W


def err_raw(pred_raw, Y_raw):
    """pred/Y: (n,11,2) 原始单位。返回逐配置欧氏误差（原始单位，11 质心均值）。"""
    return np.linalg.norm(pred_raw - Y_raw, axis=-1).mean(1)


def cost(gran):
    return int(sum(PER[g] for g in gran))


def run_fold(fold, n_folds=5, budget=12, seed=0, scale_from="dtr", max_calls=MAX_CALLS):
    """`scale_from="dtr"` 为修正版（尺度只由设计训练主体拟合）；
    `scale_from="all"` 复现 R77-C 的泄漏版，仅用于量化影响。"""
    P, C, sid, _m, _t = load()
    subs = np.unique(sid)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(subs))
    te_s = set(subs[perm[fold::n_folds]].tolist())
    te_m = np.array([s in te_s for s in sid])
    tr_m = ~te_m
    tr_subs = np.unique(sid[tr_m])
    vs = np.random.RandomState(2026).permutation(len(tr_subs))
    n_val = max(1, int(round(len(tr_subs) * 0.25)))
    val_s = set(tr_subs[vs[:n_val]].tolist())
    dtr = tr_m & np.array([s not in val_s for s in sid])
    dva = tr_m & np.array([s in val_s for s in sid])

    # 主体隔离断言（§2.2）
    assert not (set(sid[dtr].tolist()) & te_s), "设计训练含外层测试主体"
    assert not (set(sid[dva].tolist()) & te_s), "设计验证含外层测试主体"
    assert not (set(sid[dtr].tolist()) & set(sid[dva].tolist())), "设计与验证主体重叠"

    x = np.log1p(P)
    mu, sd = x[dtr].mean(0), x[dtr].std(0) + 1e-9
    xn = (x - mu) / sd

    # --- B1：目标标准化尺度只由设计训练主体拟合
    src = C[dtr] if scale_from == "dtr" else C
    scale = np.array([src[:, :, 0].std(), src[:, :, 1].std()])
    cmu = C[dtr].reshape(-1, 2).mean(0)
    Yn = (C - cmu) / scale

    def mk(mask):
        return xn[mask], Yn[mask].reshape(-1, 11 * 2)

    Xd, Yd = mk(dtr)
    Xv, Yv = mk(dva)
    Xt, Yt = mk(te_m)
    Yva = Yn[dva]
    prior = np.zeros(2)
    zi = float(np.mean(np.linalg.norm(np.repeat(prior[None, None], 11, 1) - Yva,
                                      axis=-1).mean(1)) * np.mean(scale))

    cache = {}
    calls = [0]

    def score(lay, gran):
        key = (tuple(lay), tuple(gran))
        if key in cache:
            return cache[key]
        if cost(gran) > budget or not lay:
            cache[key] = np.inf
            return np.inf
        calls[0] += 1
        f = Fit(1.0).fit(feats(Xd, lay, gran), Yd)
        pred = f.predict(feats(Xv, lay, gran)).reshape(len(Yva), 11, 2)
        e = float(np.mean(err_raw(pred * scale + cmu, Yva * scale + cmu)))
        cache[key] = e
        return e

    # ---- 基线
    eo = energy_order(xn[dtr])
    lays = {"energy": (eo[:budget].tolist(), ["region_mean"] * budget),
            "uniform": (uniform_layout(budget), ["region_mean"] * budget)}
    lays["random"] = (np.random.RandomState(7).choice(NRG, budget, replace=False).tolist(),
                      ["region_mean"] * budget)

    # ---- 固定粒度贪心（与 SLP 版同算子：只加区）
    lay, gran = [], []
    while len(lay) < budget:
        best = None
        for r in range(NRG):
            if r in lay:
                continue
            e = score(lay + [r], gran + ["region_mean"])
            if best is None or e < best[0]:
                best = (e, r)
        lay.append(best[1])
        gran.append("region_mean")
    lays["greedy_fixed"] = (lay, gran)
    c_greedy = calls[0]

    # ---- JAGO（3 起点 + 5 算子 + 6000 次评估上限，与 SLP 版对齐）
    c0 = calls[0]
    best_overall = None
    starts = [list(lay),
              energy_order(xn[dtr])[:budget].tolist(),
              uniform_layout(budget)]
    for si, st in enumerate(starts):
        jl, jg, cur = list(st), ["region_mean"] * len(st), score(st, ["region_mean"] * len(st))
        improved = True
        while improved and calls[0] - c0 < max_calls:
            improved = False
            best = None
            pool = [r for r in range(NRG) if r not in jl]
            cand_r = np.random.RandomState(11 + si).choice(
                pool, size=min(16, len(pool)), replace=False) if pool else []
            for i in range(len(jl)):                       # swap
                for r in cand_r:
                    nl = list(jl)
                    nl[i] = int(r)
                    if len(set(nl)) != len(nl):
                        continue
                    e = score(nl, jg)
                    if best is None or e < best[0]:
                        best = (e, nl, list(jg))
            for i, g in enumerate(jg):                     # up / down
                for up in (UP[g], DOWN[g]):
                    if up is None:
                        continue
                    ng = list(jg)
                    ng[i] = up
                    if cost(ng) > budget:
                        continue
                    e = score(jl, ng)
                    if best is None or e < best[0]:
                        best = (e, list(jl), ng)
            if best is not None and best[0] < cur - 1e-12:
                jl, jg, cur = best[1], best[2], best[0]
                improved = True
        if best_overall is None or cur < best_overall[0]:
            best_overall = (cur, jl, jg)
    lays["jago"] = (best_overall[1], best_overall[2])
    c_jago = calls[0] - c0

    rows = {}
    for name, (l, g) in lays.items():
        f = Fit(1.0).fit(feats(Xd, l, g), Yd)
        pred = f.predict(feats(Xt, l, g)).reshape(len(Yt), 11, 2) * scale + cmu
        e = err_raw(pred, C[te_m])                         # 原始单位
        ps = {int(s): float(np.mean(e[sid[te_m] == s])) for s in sorted(te_s)}
        rows[name] = {"err_raw_config_equal": float(np.mean(e)),
                      "err_raw_subject_equal": float(np.mean(list(ps.values()))),
                      "err_sd_config": float(np.std(e, ddof=1)),
                      "per_subject": ps,
                      "design_err": float(score(l, g)),
                      "layout": l, "gran": g, "scalars": cost(g), "k": len(l),
                      "gran_mix": {gg: g.count(gg) for gg in sorted(set(g))}}
    return {"fold": fold, "n_train": int(tr_m.sum()), "n_test": int(te_m.sum()),
            "n_dtr": int(dtr.sum()), "n_dva": int(dva.sum()),
            "scale_from": scale_from, "scale": [float(v) for v in scale],
            "zero_info_raw": zi, "rows": rows,
            "test_subjects": sorted(int(s) for s in te_s),
            "calls": {"greedy": int(c_greedy), "jago": int(c_jago),
                      "jago_cap": int(max_calls), "total": int(calls[0])}}


def paired(rows_list, a, b):
    """跨折汇总后的主体级配对差（每个受试者恰好一次，13 个受试者）。"""
    pa, pb = {}, {}
    for c in rows_list:
        pa.update(c["rows"][a]["per_subject"])
        pb.update(c["rows"][b]["per_subject"])
    common = sorted(set(pa) & set(pb))
    d = np.array([pa[s] - pb[s] for s in common], float)
    return {"pair": "%s-%s" % (a, b), "n_subject": len(common),
            "mean": float(d.mean()), "sd": float(d.std(ddof=1)),
            "se": float(d.std(ddof=1) / np.sqrt(len(d))),
            "ci": _boot(d), "per_subject": {s: float(pa[s] - pb[s]) for s in common}}


def _boot(d, n=10000, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), size=(n, len(d)))
    m = d[idx].mean(1)
    return {"lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)),
            "n_boot": n, "note": "主体级 bootstrap；固定 OOF 预测，不含重训方差"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-calls", type=int, default=MAX_CALLS)
    ap.add_argument("--compare-scale", action="store_true",
                    help="同时跑泄漏版尺度（scale_from=all）以量化影响")
    ap.add_argument("--out", default="R77C_BEDPRESS_V2.json")
    a = ap.parse_args()

    cells = [run_fold(f, a.folds, a.budget, 0, "dtr", a.max_calls)
             for f in range(a.folds)]
    names = list(cells[0]["rows"])
    summ = {}
    for n in names:
        v = [c["rows"][n]["err_raw_config_equal"] for c in cells]
        # N02 修正：13 名受试者分布在不等大的折（3/3/3/2/2）里，"每折先主体等权、
        # 再对 5 折等权平均"得到的是**折等权**，不是主体等权。真正的主体等权必须
        # 把 13 个受试者拉平到同一层（每人 1/13），因此这里跨折池化 per_subject。
        ps = {}
        for c in cells:
            ps.update({int(s): float(x) for s, x in c["rows"][n]["per_subject"].items()})
        vals = [ps[s] for s in sorted(ps)]
        summ[n] = {"err_raw_config_equal": float(np.mean(v)),
                   "sd_fold": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                   "per_fold": v,
                   "err_raw_subject_equal": float(np.mean(vals)),
                   "sd_subject": (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0),
                   "n_subject": len(vals),
                   "scalars": cells[0]["rows"][n]["scalars"],
                   "k": cells[0]["rows"][n]["k"],
                   "gran_mix": cells[0]["rows"][n]["gran_mix"]}
    pairs = [paired(cells, "greedy_fixed", b)
             for b in ("energy", "uniform", "random", "jago")]

    res = {"version": "r77c-bedpress-v2",
           "task": "26x64 压力图 → 11 个压力质心（原始单位欧氏距离）",
           "source": "Zenodo 10.5281/zenodo.21714898 (CC BY 4.0), 325 静态配置",
           "grid": [NH, NW], "block_px": [RH, CW], "budget": a.budget,
           "audit": audit(),
           "fixes": [
               "B1 目标标准化尺度只由设计训练主体拟合（原版用了含测试受试者的全体尺度）",
               "B2 同时报配置等权与主体等权误差，并给主体级配对差与 bootstrap CI",
               "B3 搜索器对齐 SLP 版：3 起点 + 5 算子 + 6000 次评估上限；realloc 在全区 "
               "region_mean 时等价于 swap，未单独实现",
               "B4 只称原生任务方法验证，不称跨数据集零样本迁移",
               "B5（R77-Final-Patch，N02）主体等权改为跨折池化 13 名受试者再平均；"
               "旧版把'每折主体等权、再对 5 折等权平均'写进 err_raw_subject_equal，"
               "实际得到的是折等权（与 err_raw_config_equal 逐位相同）。"
               "折等权与 sd_fold 保留为描述统计，不再混充主体级统计量",
           ],
           "note": ("交叉任务不比较像素误差；只检验方法论可复现性。"
                    "搜索器为同一算子的独立实现，非代码共享，故称'方法一致'而非'实现相同'"),
           "zero_info_raw": float(np.mean([c["zero_info_raw"] for c in cells])),
           "summary": summ, "paired": pairs, "cells": cells}

    if a.compare_scale:
        alt = [run_fold(f, a.folds, a.budget, 0, "all", a.max_calls)
               for f in range(a.folds)]
        res["scale_leak_effect"] = {
            "note": "scale_from=all（R77-C 口径，含外层测试受试者）vs scale_from=dtr（修正）",
            "per_method": {n: {
                "dtr": float(np.mean([c["rows"][n]["err_raw_config_equal"] for c in cells])),
                "all": float(np.mean([c["rows"][n]["err_raw_config_equal"] for c in alt])),
                "delta": float(np.mean([c["rows"][n]["err_raw_config_equal"] for c in alt])
                               - np.mean([c["rows"][n]["err_raw_config_equal"] for c in cells])),
                "design_delta": float(np.mean([c["rows"][n]["design_err"] for c in alt])
                                      - np.mean([c["rows"][n]["design_err"] for c in cells])),
            } for n in names},
            "layout_identical": {n: bool(all(
                cells[i]["rows"][n]["layout"] == alt[i]["rows"][n]["layout"]
                for i in range(len(cells)))) for n in names},
        }

    CM.save_json(res, a.out)
    print("\n=== BedPress（13 受试者 5 折，主体隔离；原始单位误差）===")
    print("  %-14s %10s %10s %10s %8s" % ("method", "config-eq", "subj-eq", "sd(fold)", "scalars"))
    for n in names:
        s = summ[n]
        print("  %-14s %10.3f %10.3f %10.3f %8d  %s"
              % (n, s["err_raw_config_equal"], s["err_raw_subject_equal"],
                 s["sd_fold"], s["scalars"], s["gran_mix"]))
    print("\n  greedy_fixed 相对基线的主体级配对差（负=更好）：")
    for p in pairs:
        print("    %-22s %+0.3f  95%%CI[%+0.3f,%+0.3f]  n=%d"
              % (p["pair"], p["mean"], p["ci"]["lo"], p["ci"]["hi"], p["n_subject"]))
    print("\n  搜索调用（fold0）:", cells[0]["calls"])
    if a.compare_scale:
        print("\n  尺度泄漏影响（all - dtr，原始单位）:")
        for n, v in res["scale_leak_effect"]["per_method"].items():
            print("    %-14s %+0.4f  (design %+0.4f)  layout_identical=%s"
                  % (n, v["delta"], v["design_delta"],
                     res["scale_leak_effect"]["layout_identical"][n]))


if __name__ == "__main__":
    main()
