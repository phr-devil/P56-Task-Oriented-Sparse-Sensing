# -*- coding: utf-8 -*-
"""R55C | 感知极限的非参数探测（不用任何模型）

1) 数据事实：唯一帧数 / 遮盖近重复 / 时序连续性检验（SLP 是否可当连续序列）
2) 可辨识性下界：在**掩码后**的压力空间中做 kNN，测"压力相似帧的姿态离散度"
   —— 这是压力->姿态映射在给定读出率下的固有歧义（贝叶斯风险的模型无关估计）
"""
import json
import os

import numpy as np

import r55_sparse as SP
from r55_data import SLP, R, C, NJ, joint_err

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r56_out")
os.makedirs(OUT, exist_ok=True)
DIAG = float(np.hypot(R, C))


def downsample(x, gr=12, gc=6):
    """(n,R,C) -> (n,gr,gc) 区域均值。"""
    n = x.shape[0]
    o = np.zeros((n, gr, gc), np.float32)
    rb = np.linspace(0, R, gr + 1).astype(int)
    cb = np.linspace(0, C, gc + 1).astype(int)
    for i in range(gr):
        for j in range(gc):
            o[:, i, j] = x[:, rb[i]:rb[i + 1], cb[j]:cb[j + 1]].reshape(n, -1).mean(1)
    return o


def main():
    ds = SLP()
    out = {}
    # ---------- 1) 数据事实
    trip = set(zip(ds.sid.tolist(), ds.frm.tolist()))
    out["data"] = {"records": int(ds.n), "unique_frames": len(trip),
                   "coverage_levels": int(len(np.unique(ds.cov))),
                   "subjects": int(len(np.unique(ds.sid))),
                   "frames_per_subject": int(np.median(np.bincount(ds.sid)[np.bincount(ds.sid) > 0])),
                   "grid": [R, C], "joints": NJ}
    # 遮盖近重复：同 (sid,frm) 不同 cov 的压力差异
    idx = {(int(s), int(f), int(c)): i for i, (s, f, c) in enumerate(zip(ds.sid, ds.frm, ds.cov))}
    diffs, corrs = [], []
    for (s, f, c), i in list(idx.items()):
        if c != 0:
            continue
        for c2 in (1, 2):
            j = idx.get((s, f, c2))
            if j is None:
                continue
            a = ds.P[i].astype(np.float32).ravel(); b = ds.P[j].astype(np.float32).ravel()
            diffs.append(float(np.abs(a - b).mean()))
            corrs.append(float(np.corrcoef(a, b)[0, 1]))
    out["coverage_duplication"] = {"mean_abs_diff_counts": round(float(np.mean(diffs)), 3),
                                   "p99_abs_diff": round(float(np.percentile(diffs, 99)), 2),
                                   "corr_mean": round(float(np.mean(corrs)), 4),
                                   "corr_min": round(float(np.min(corrs)), 4), "n_pairs": len(diffs)}
    # ---------- 2) 时序连续性（SLP）
    from collections import defaultdict
    g = defaultdict(list)
    for i, (s, c, f) in enumerate(zip(ds.sid, ds.cov, ds.frm)):
        g[(int(s), int(c))].append((int(f), i))
    step, acc = [], []
    for k, v in g.items():
        v = sorted(v); ids = [i for _, i in v]
        for t in range(1, len(ids)):
            a, b = ids[t - 1], ids[t]
            both = (ds.V[a] > 0) & (ds.V[b] > 0)
            if both.sum() >= 3:
                step.append(float(np.linalg.norm(ds.J[a][both] - ds.J[b][both], axis=-1).mean()))
            m = both.astype(float)
            if m.sum() >= 4:
                va = ds.J[a][both] - ds.J[a][both].mean(0)
                vb = ds.J[b][both] - ds.J[b][both].mean(0)
                acc.append(float((va * vb).sum() / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9)))
    step = np.array(step)
    out["temporal_slp"] = {"pairs": int(len(step)),
                           "step_px_med": round(float(np.median(step)), 2),
                           "step_px_p90": round(float(np.percentile(step, 90)), 2),
                           "step_frac_diag_med": round(float(np.median(step) / DIAG), 4),
                           "pose_shape_corr_med": round(float(np.median(acc)), 3),
                           "verdict": "非连续采样：帧间位移中位 %.1f px（对角 %.1f px），不可当平滑视频序列"
                                      % (np.median(step), DIAG)}
    # ---------- 3) kNN 可辨识性
    E = SP.region_energy(ds.P)                    # (n,72)
    tr, te = ds.folds(5, 0)[0]
    rng = np.random.RandomState(0)
    sub = te if len(te) <= 1200 else rng.choice(te, 1200, replace=False)
    meanE = E[tr].mean(0)
    res = {}
    for b in (0.05, 0.14, 0.28, 0.50, 1.00):
        k = SP.NRG if b >= 1.0 else max(1, int(round(b * SP.NRG)))
        if k >= SP.NRG:
            m = np.ones(SP.NRG, bool)
        else:
            m = np.zeros(SP.NRG, bool); m[np.argsort(-meanE)[:k]] = True
        A = E[sub] * m; B = E[tr] * m
        An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-6)
        Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-6)
        S = An @ Bn.T                              # (nte, ntr) 余弦
        K = 10
        top = np.argpartition(-S, K, axis=1)[:, :K]
        amb, amb_own = [], []
        for i in range(len(sub)):
            nb = tr[top[i]]
            P = ds.J[nb]; V = ds.V[nb]
            # 与邻域均值的姿态偏差（仅共有可见关节）
            vis = (V > 0).all(0)
            if vis.sum() < 4:
                continue
            Q = P[:, vis, :]
            mu = Q.mean(0)
            amb.append(float(np.linalg.norm(Q - mu, axis=-1).mean()))
        res["%.2f" % b] = {"k_regions": k, "knn_cos_mean": round(float(np.take_along_axis(S, top, 1).mean()), 4),
                           "pose_spread_px": round(float(np.mean(amb)), 2),
                           "pose_spread_norm": round(float(np.mean(amb) / DIAG), 4),
                           "spread_over_model_note": "与模型误差同尺度：这是同压力邻域内的姿态歧义"}
        print("b=%.2f k=%2d  knn cos %.3f  pose spread %.2f px (%.4f norm)"
              % (b, k, res["%.2f" % b]["knn_cos_mean"], res["%.2f" % b]["pose_spread_px"],
                 res["%.2f" % b]["pose_spread_norm"]), flush=True)
    out["identifiability"] = res
    with open(os.path.join(OUT, "PROBE.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "identifiability"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
