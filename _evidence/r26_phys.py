# -*- coding: utf-8 -*-
"""R26 Branch C：稀疏读数下的力/力矩估计（独立物理真值）。

TaF：12x12 = 144 压阻 taxel + ATI 六轴力/力矩（**独立传感器**）。
    目标：压缩法向力 Fz_c = max(0, -Fz)（主），以及 Fx/Fy/Tx/Ty/Tz（附）。
    读数预算按 **sensel/帧** 计：
        static_S    固定读最活跃的 S 个 taxel，每帧都读
        rot_S_P     S 个 taxel 一组、P 组轮转（S*P = 144），每帧读 S 个、其余沿用上次值
    评估：留一序列（24 折），训练侧标准化 + Ridge（内层留一选 lambda）。
RG：58 个力通道，18 区（共激活谱 k-means）；目标 = 58 通道重建（同源真值，标注为重建口径）。
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import r25_phys as P          # noqa: E402

TAF_ROOT = P.TAF_ROOT
RG_ROOT = P.RG_ROOT


# --------------------------------------------------------------- 基础
def ridge(X, Y, lam):
    n, d = X.shape
    A = X.T @ X + lam * np.eye(d)
    A[-1, -1] -= lam
    return np.linalg.solve(A, X.T @ Y)


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss = ((y - y.mean(0)) ** 2).sum(0)
    return 1.0 - ((y - p) ** 2).sum(0) / np.maximum(ss, 1e-12)


class Std:
    """训练侧标准化（只用训练折统计）。"""

    def __init__(self):
        self.mu = None
        self.sd = None

    def fit(self, X):
        self.mu = X.mean(0)
        sd = X.std(0)
        # 相对下限：近常量列不得被 1e-8 放大（R26 修正：此前导致 RG R2 出现 -1e18）
        floor = 1e-3 * max(float(np.mean(sd[sd > 0])) if np.any(sd > 0) else 1.0, 1e-12)
        self.sd = np.maximum(sd, floor)
        return self

    def __call__(self, X):
        return (X - self.mu) / self.sd

    def inv(self, Z):
        return Z * self.sd + self.mu


def _ridge_fit(A, B, lam):
    """A: 特征（已标准化，含常数列）；B: 目标（已标准化）。lam 相对 n 归一，避免病态。"""
    X = np.hstack([A, np.ones((A.shape[0], 1))])
    return ridge(X, B, lam * X.shape[0])


def _apply(A, W):
    return np.hstack([A, np.ones((A.shape[0], 1))]) @ W


def fit_std_ridge(f_tr, y_tr, f_te, lams=(1e-4, 1e-3, 1e-2), max_inner=4):
    """f_tr: list of (T_i,d)；内层留一序列选 lambda；返回测试预测（原始 y 尺度）。

    数值修正（R26）：y 侧也标准化；lambda 乘样本数（此前 lam 相对 n~3e4 可忽略，
    近共线特征导致 W 爆炸，R2 出现 -1e18 量级）。
    """
    y_all = np.vstack(y_tr)
    yst = Std().fit(y_all)

    def one(lams_):
        best = (np.inf, lams_[0])
        return best

    if len(f_tr) < 3:
        A = np.vstack(f_tr); st = Std().fit(A)
        W = _ridge_fit(st(A), yst(np.vstack(y_tr)), 1e-3)
        return yst.inv(_apply(st(f_te), W)), 1e-3
    best = (np.inf, lams[0])
    qs = list(range(len(f_tr)))[:max_inner]
    for lam in lams:
        errs = []
        for q in qs:
            A = np.vstack([f for j, f in enumerate(f_tr) if j != q])
            B = yst(np.vstack([y for j, y in enumerate(y_tr) if j != q]))
            st = Std().fit(A)
            W = _ridge_fit(st(A), B, lam)
            pred = yst.inv(_apply(st(f_tr[q]), W))
            errs.append(float(((pred - y_tr[q]) ** 2).mean()))
        e = float(np.mean(errs))
        if e < best[0]:
            best = (e, lam)
    A = np.vstack(f_tr); st = Std().fit(A)
    W = _ridge_fit(st(A), yst(np.vstack(y_tr)), best[1])
    return yst.inv(_apply(st(f_te), W)), best[1]


# --------------------------------------------------------------- TaF
def load_taf(n_seq=24, max_frames=1200, seed=0):
    dirs = sorted(glob.glob(str(TAF_ROOT / "*" / "*")))
    rng = np.random.default_rng(seed)
    pick = [dirs[i] for i in rng.choice(len(dirs), min(n_seq, len(dirs)), replace=False)]
    seqs = []
    for d in pick:
        for pf in sorted(glob.glob(d + "/data/chunk-*/*.parquet"))[:1]:
            t = P._read_parquet(pf)
            if t is None:
                continue
            pm, ft = t
            T = pm.shape[0]
            if T > max_frames:
                idx = np.linspace(0, T - 1, max_frames).astype(int)
                pm, ft = pm[idx], ft[idx]
            seqs.append({"name": d.split("/")[-1],
                         "X": pm.reshape(pm.shape[0], -1).astype(np.float64),
                         "ft": ft.astype(np.float64)})
    return seqs


def rot_feats(X, groups, Pn):
    """每组 S 个 taxel，Pn 组轮转；未读 taxel 用上次观测值（carry）。

    向量化：第 g 组的列在 t 时刻的最近观测时刻是 t - ((t-g) % Pn)。
    """
    T = X.shape[0]
    out = np.zeros_like(X)
    ar = np.arange(T)
    for g, grp in enumerate(groups):
        cols = np.asarray(grp, int)
        k = (ar - g) % Pn
        out[:, cols] = X[ar - k][:, cols]
    return out


def run_taf(n_seq=24, max_frames=1200, verbose=True):
    seqs = load_taf(n_seq=n_seq, max_frames=max_frames)
    if not seqs:
        return {"error": "no TaF sequences"}
    names = ["Fx", "Fy", "Fz_c", "Tx", "Ty", "Tz"]
    for s in seqs:
        ft = s["ft"]
        s["Y"] = np.column_stack([ft[:, 0], ft[:, 1], np.maximum(0.0, -ft[:, 2]),
                                  ft[:, 3], ft[:, 4], ft[:, 5]])

    Xall = np.vstack([s["X"] for s in seqs])
    act = np.abs(Xall).mean(0)
    order = np.argsort(-act)

    cfgs = ["static18", "static36", "static72", "static144", "rot18x8", "rot36x4", "rot72x2"]
    R2 = {c: [] for c in cfgs}          # 留一序列（跨序列泛化）
    R2w = {c: [] for c in cfgs}         # 序列内：前 50% 标定、后 50% 测试
    for i, te in enumerate(seqs):
        tr = [s for j, s in enumerate(seqs) if j != i]
        Ytr = [s["Y"] for s in tr]
        T = te["X"].shape[0]
        half = T // 2
        for c in cfgs:
            if c.startswith("static"):
                S = int(c.replace("static", ""))
                idx = order[:S]
                f_tr = [s["X"][:, idx] for s in tr]
                f_te = te["X"][:, idx]
                f_in, f_out = te["X"][:half][:, idx], te["X"][half:][:, idx]
            else:
                head, Pn = c.split("x")
                S, Pn = int(head.replace("rot", "")), int(Pn)
                groups = [order[g * S:(g + 1) * S] for g in range(Pn)]
                f_tr = [rot_feats(s["X"], groups, Pn) for s in tr]
                fall = rot_feats(te["X"], groups, Pn)
                f_te = fall
                f_in, f_out = fall[:half], fall[half:]
            pred, _lam = fit_std_ridge(f_tr, Ytr, f_te)
            R2[c].append(r2(te["Y"], pred))
            # 序列内：只用本序列前半标定
            pred_w, _ = fit_std_ridge([f_in], [te["Y"][:half]], f_out)
            R2w[c].append(r2(te["Y"][half:], pred_w))
        if verbose:
            print(f"  TaF {i+1}/{len(seqs)} " + " ".join(f"{c}:{R2[c][-1][2]:+.2f}/{R2w[c][-1][2]:+.2f}" for c in cfgs), flush=True)
    out = {"db": "TaF", "n_seq": len(seqs), "task": "6-axis wrench",
           "truth": "ATI force/torque（独立传感器）", "targets": names, "configs": cfgs,
           "protocol_note": "R2_* = 留一序列（跨序列泛化）；R2w_* = 序列内前 50% 标定、后 50% 测试",
           "R2w_mean": {c: np.mean(np.array(R2w[c]), 0).tolist() for c in cfgs},
           "R2w_median": {c: np.median(np.array(R2w[c]), 0).tolist() for c in cfgs},
           "R2w_q25": {c: np.percentile(np.array(R2w[c]), 25, axis=0).tolist() for c in cfgs},
           "n_seq_fz_r2w_gt_0p5": {c: int((np.array(R2w[c])[:, 2] > 0.5).sum()) for c in cfgs},
           "R2_mean": {c: np.mean(np.array(R2[c]), 0).tolist() for c in cfgs},
           "R2_median": {c: np.median(np.array(R2[c]), 0).tolist() for c in cfgs},
           "R2_q25": {c: np.percentile(np.array(R2[c]), 25, axis=0).tolist() for c in cfgs},
           "R2_sd": {c: np.std(np.array(R2[c]), 0).tolist() for c in cfgs},
           "n_seq_fz_r2_gt_0p5": {c: int((np.array(R2[c])[:, 2] > 0.5).sum()) for c in cfgs},
           "sensels": {"static18": 18, "static36": 36, "static72": 72, "static144": 144,
                       "rot18x8": 18, "rot36x4": 36, "rot72x2": 72}}
    return out


# --------------------------------------------------------------- RG
def pick_sparse(X, regs, k=1):
    score = np.abs(X).mean(axis=0)
    return [np.asarray(idx[np.argsort(-score[idx])[:k]], int) for idx in regs]


def run_rg_within(max_files=40, max_frames=900, split=0.5, verbose=True):
    """RG 序列内标定协议（与 TaF 的 R2w 对偶）：每个文件前 50% 训练、后 50% 测试。

    跨受试者（留一）在 RG 上数值发散（力的绝对标度随受试者漂移 2-3 个数量级），
    因此不把留一结果当作性能读数，只记录为「不可迁移」失败证据。
    """
    files = sorted(RG_ROOT.glob("sub-*_task-*_acq-tactileglove_tactile.csv"))[:max_files]
    recs = []
    for f in files:
        sub = f.name.split("_")[0].replace("sub-", "")
        d = np.loadtxt(f, delimiter=",", skiprows=0)
        X = np.maximum(d[:, 1:].astype(np.float64), 0.0)
        if X.shape[0] > max_frames:
            idx = np.linspace(0, X.shape[0] - 1, max_frames).astype(int)
            X = X[idx]
        if X.shape[0] < 40:
            continue
        recs.append({"sub": sub, "X": X})
    if not recs:
        return {"error": "no RG files"}
    nch = recs[0]["X"].shape[1]
    prof = np.vstack([r["X"] for r in recs])
    lab = P.kmeans(prof[:4000].T, 18, iters=25, seed=0)
    regs = [np.where(lab == k)[0] for k in range(18)]
    regs = [r for r in regs if len(r)]
    out = {"db": "ReachGrasp", "protocol": "within_file_calibration(前50%->后50%)",
           "n_files": len(recs), "nch": nch, "nreg": len(regs),
           "task": "58 通道力的稀疏重建", "truth": "同源通道（重建口径，非独立真值）",
           "region_sizes": [int(len(r)) for r in regs]}
    for k in (1, 2):
        R2s, per = [], []
        for r in recs:
            X = r["X"]
            n = int(X.shape[0] * split)
            if n < 20 or X.shape[0] - n < 20:
                continue
            sub = pick_sparse(X[:n], regs, k=k)
            mk = lambda Z, sub=sub: np.stack([Z[:, g].sum(1) for g in sub], 1)
            pred, lam = fit_std_ridge([mk(X[:n])], [X[:n]], mk(X[n:]))
            Yte = X[n:]
            ss = ((Yte - Yte.mean(0)) ** 2).sum(0)
            ok = ss > 1e-6 * max(float(ss.max()), 1e-12)   # 只评估有方差的通道
            v = np.full(Yte.shape[1], np.nan)
            if ok.sum() > 0:
                v[ok] = r2(Yte[:, ok], pred[:, ok])
            R2s.append(v)
            per.append({"sub": r["sub"], "R2_mean": float(np.nanmean(v)),
                        "n_ch_eval": int(np.isfinite(v).sum()), "lam": lam})
        A = np.array(R2s)
        out[f"sparse{18 * k}"] = {
            "R2_mean_over_files_channels": float(np.nanmean(A)),
            "R2_median_over_files_channels": float(np.nanmedian(A)),
            "R2_q25_files": float(np.nanpercentile(np.array([p["R2_mean"] for p in per]), 25)),
            "frac_channels_R2_gt_0p5": float(np.nanmean(A > 0.5)),
            "file_median_R2": float(np.nanmedian([p["R2_mean"] for p in per])),
            "n_files_R2_gt_0p5": int(np.nansum(np.array([p["R2_mean"] for p in per]) > 0.5)),
            "n_eval": len(R2s), "per_file": per}
    if verbose:
        for k in ("sparse18", "sparse36"):
            v = out.get(k, {})
            print(f"  RG {k}: ch_median={v.get('R2_median_over_files_channels'):.3f} "
                  f"file_median={v.get('file_median_R2'):.3f} "
                  f"q25_files={v.get('R2_q25_files'):.3f} "
                  f"frac_ch>0.5={v.get('frac_channels_R2_gt_0p5'):.3f} "
                  f"files>0.5={v.get('n_files_R2_gt_0p5')}/{v.get('n_eval')}", flush=True)
    return out


def run_rg(max_files=40, max_frames=900, verbose=True):
    files = sorted(RG_ROOT.glob("sub-*_task-*_acq-tactileglove_tactile.csv"))[:max_files]
    recs = []
    for f in files:
        sub = f.name.split("_")[0].replace("sub-", "")
        d = np.loadtxt(f, delimiter=",", skiprows=0)
        X = np.maximum(d[:, 1:].astype(np.float64), 0.0)
        if X.shape[0] > max_frames:
            idx = np.linspace(0, X.shape[0] - 1, max_frames).astype(int)
            X = X[idx]
        recs.append({"sub": sub, "X": X})
    if not recs:
        return {"error": "no RG files"}
    nch = recs[0]["X"].shape[1]
    prof = np.vstack([r["X"] for r in recs])
    lab = P.kmeans(prof[:4000].T, 18, iters=25, seed=0)  # 按通道聚类（行=通道）
    regs = [np.where(lab == k)[0] for k in range(18)]
    regs = [r for r in regs if len(r)]
    subs = sorted({r["sub"] for r in recs})
    out = {"db": "ReachGrasp", "n_files": len(recs), "nch": nch, "nreg": len(regs),
           "task": "58 通道力重建", "truth": "同源通道和（重建口径，非独立真值）"}
    for k in (1, 2):
        R2s = []
        for s in subs:
            tr = [r for r in recs if r["sub"] != s]
            te = [r for r in recs if r["sub"] == s]
            if not tr or not te:
                continue
            Xtr = np.vstack([r["X"] for r in tr])
            sub = pick_sparse(Xtr, regs, k=k)
            mk = lambda X, sub=sub: np.stack([X[:, g].sum(1) for g in sub], 1)
            f_tr = [mk(r["X"]) for r in tr]
            y_tr = [r["X"] for r in tr]
            for r in te:
                pred, _ = fit_std_ridge(f_tr, y_tr, mk(r["X"]))
                R2s.append(r2(r["X"], pred))
        out[f"sparse{18 * k}"] = {"R2_mean_over_channels": float(np.mean(np.array(R2s), 0).mean()),
                                  "R2_median_over_channels": float(np.median(np.array(R2s), 0).mean()),
                                  "n_eval": len(R2s)}
    if verbose:
        print("  RG " + " ".join(f"{k}={v['R2_mean_over_channels']:.3f}"
                                 for k, v in out.items()
                                 if isinstance(v, dict) and "R2_mean_over_channels" in v), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="both", choices=["taf", "rg", "both"])
    ap.add_argument("--n_seq", type=int, default=24)
    ap.add_argument("--max_frames", type=int, default=1200)
    ap.add_argument("--max_files", type=int, default=40)
    args = ap.parse_args()
    t0 = time.time()
    res = {"label": "R26F_PHYS"}
    if args.what in ("taf", "both"):
        res["TaF"] = run_taf(n_seq=args.n_seq, max_frames=args.max_frames)
    if args.what in ("rg", "both"):
        res["ReachGrasp"] = run_rg_within(max_files=args.max_files)
    res["runtime_s"] = round(time.time() - t0, 1)
    json.dump(res, open("R26F_PHYS.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    t = res.get("TaF")
    if t and "configs" in t:
        print("TaF R2(Fz_c): " + " ".join(f"{c}={t['R2_mean'][c][2]:+.3f}" for c in t["configs"]), flush=True)
    r = res.get("ReachGrasp")
    if r:
        print("RG: " + json.dumps({k: v for k, v in r.items() if isinstance(v, dict)}, ensure_ascii=False)[:300], flush=True)
    print(f"runtime {res['runtime_s']}s -> R26F_PHYS.json", flush=True)


if __name__ == "__main__":
    main()
