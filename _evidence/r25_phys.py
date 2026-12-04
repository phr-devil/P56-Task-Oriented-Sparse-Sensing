"""R25E：外部物理验证 —— Reach&Grasp（力手套）与 TaF（12x12 压阻 + 六轴力）。

只做**最小准入 + 判别实验**，不把 D1 的 18 区定义硬套过去：
  * Reach&Grasp：58 个力通道，区域由通道共激活谱做 k-means(18) 得到（数据驱动，不假造解剖）；
    帧上做 100 Hz 降采样；LOSO 按受试者（10）。
  * TaF：12x12 压阻，区 = 3x6 个 4x2 块（18 区），折 = 序列；
    外部真值 = 六轴力（ATI），用来检验 18 点读预算是否保留法向力信息。

判别问题
  Q1 归一化耦合恒等式在物理数据上是否仍逐位成立（max|resid|）。
  Q2 高频接触变化帧上耦合误差是否显著更大（这是"接触状态变化"的可干预性前提）。
  Q3 TaF：18 点读预算能否保留 Fz 的帧级排序（Spearman），以及耦合误差是否与 |dFz| 同向。
  Q4 RG：同一套解码器（mean / dual）在力手套上是否也给出份额增益。
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np

import r25_lib as Q
import r24_lib as R

RG_ROOT = Path("D:/workbuddy-work/56-data/accepted/ReachGrasp")
TAF_ROOT = Path("D:/workbuddy-work/56-data/accepted/TaF/taf_dataset")


# ------------------------------------------------------------------ 通用
def accum_records(recs, region_pos, nreg):
    st = R._empty_tot(nreg)
    for j, Rt, X in recs:
        X = X.astype(np.float64); Rt = Rt.astype(np.float64)
        st["N"] += Rt.shape[1]
        st["Sy"] += Rt.sum(1); st["Syy"] += (Rt * Rt).sum(1)
        for r, idx in enumerate(region_pos):
            if not len(idx):
                continue
            Xr = X[idx, :]
            c = Xr.sum(axis=1); xy = Xr @ Rt[r]; G = Xr @ Xr.T
            if st["Sxx"][r] is None:
                st["Sx"][r], st["Sxy"][r], st["Sxx"][r] = c, xy, G
            else:
                st["Sx"][r] += c; st["Sxy"][r] += xy; st["Sxx"][r] += G
    return st


def kmeans(X, k, iters=40, seed=0):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    C = X[rng.choice(n, k, replace=False)].copy()
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2)
        lab = d.argmin(1)
        for j in range(k):
            m = lab == j
            if m.any():
                C[j] = X[m].mean(0)
    return lab


def resid_and_bins(recs, regs, sub2, a2, b2, prior, nreg):
    """逐帧：优先级恒等式残差 + 按 |dshare| 分箱的损失。"""
    maxres = 0.0
    bins = {"q1": [], "q4": []}
    dsv, lsv = [], []
    for j, Rt, X in recs:
        Rtf = np.asarray(Rt, float)
        M = Rtf.sum(0)
        s = Rtf / np.maximum(M, 1e-12)[None, :]
        dv = np.abs(np.diff(s, axis=1)).sum(0) if s.shape[1] > 1 else np.zeros(0)
        # 逐帧用当帧观测
        pred = np.repeat(prior[:, None], Rtf.shape[1], axis=1)
        for rr in regs:
            ai = np.asarray(sub2[rr], int)
            pred[rr, :] = np.maximum(a2[rr] * X[ai, :].sum(0) + b2[rr], 0.0)
        Z = pred.sum(0)
        ok = (M > 0) & (Z > 1e-12)
        if not ok.any():
            continue
        sh = pred[:, ok] / Z[ok][None, :]
        st = Rtf[:, ok] / M[ok][None, :]
        L = np.abs(sh - st)
        e = pred[:, ok] - Rtf[:, ok]
        E = Z[ok] - M[ok]
        rhs = st + (e - st * E[None, :]) / Z[ok][None, :]
        maxres = max(maxres, float(np.max(np.abs(sh - rhs))))
        dv = np.abs(np.diff(st, axis=1)).sum(0)
        lf = L.mean(0)[1:]
        if dv.size and lf.size == dv.size and dv.size > 4:
            lo, hi = np.quantile(dv, 0.25), np.quantile(dv, 0.75)
            bins["q1"].append(lf[dv <= lo].mean() if (dv <= lo).any() else np.nan)
            bins["q4"].append(lf[dv >= hi].mean() if (dv >= hi).any() else np.nan)
        dsv.append(dv); lsv.append(lf)
    return {"max_abs_resid": maxres,
            "loss_low_dshare": float(np.nanmean(np.array(bins["q1"], float))) if bins["q1"] else None,
            "loss_high_dshare": float(np.nanmean(np.array(bins["q4"], float))) if bins["q4"] else None}


# ------------------------------------------------------------------ Reach&Grasp
def load_rg(max_frames=700, stride=None):
    files = sorted(RG_ROOT.glob("sub-*_task-*_acq-tactileglove_tactile.csv"))
    recs, groups = [], []
    nch = None
    for f in files:
        sub = f.name.split("_")[0].replace("sub-", "")
        d = np.loadtxt(f, delimiter=",", skiprows=0)
        X = d[:, 1:].astype(np.float32)
        X = np.maximum(X, 0.0)                     # 力通道有符号，此处整流（记录在案）
        nch = X.shape[1]
        T = X.shape[0]
        if T > max_frames:
            idx = np.linspace(0, T - 1, max_frames).astype(int)
            X = X[idx, :]
        recs.append((sub, f.name, X.T.copy()))
        groups.append(sub)
    return recs, groups, nch


def build_ds(name, recs, groups, region_pos, nreg, nch, unit):
    folds = {}
    for i, g in enumerate(groups):
        folds.setdefault(g, []).append(i)
    ds = R.DS(name, nreg, nch, region_pos, [r[2] for r in recs],
              [r[0] for r in recs], folds, unit)
    ds.stats = {k: accum_records(ds.recs(k), region_pos, nreg) for k in folds}
    ds.recs_override = None
    return ds


def regime_stats(ds):
    """训练侧可算的稀疏度：零质量单元占比与活动率（全体记录）。"""
    nzero, ncell, nact = 0, 0, 0
    for k in ds.folds:
        for _j, Rt, _X in ds.recs(k):
            Rtf = np.asarray(Rt, float)
            nzero += int((Rtf <= 0).sum()); ncell += int(Rtf.size)
            nact += int((Rtf > 0).sum())
    return (nzero / max(ncell, 1), nact / max(ncell, 1))


def run_db(ds, decoders=("mean", "b2", "zero", "mridge_log"), max_train=200, tag=""):
    nreg = ds.nreg
    fold_keys = sorted(ds.folds)
    per = {d: [] for d in decoders}
    per.update({f"{d}|ucb": [] for d in decoders})
    per["origin|zero|ucb"] = []
    per["origin|mean|ucb"] = []
    get = Q.getrec(ds)
    for fi, g in enumerate(fold_keys):
        tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
        _h, sd = R.region_sd(tot)
        sub2, a2, b2 = R.bank(tot, ds, ks=(2,))[2]
        prior = np.array([tot["Sy"][r] / max(tot["N"], 1.0) for r in range(nreg)])
        regs = Q.static_regions(b2)
        recs = get(g)
        Y, C = Q.train_frames(ds, g, sub2, n_per_rec=3, seed=300 + fi, max_frames=max_train)
        za = np.maximum(a2[:, None] * C + b2[:, None], 0.0)
        masks = Q.random_masks(nreg, max(Y.shape[1], 1), m=Q.M_REG, seed=5 + fi)
        fdesc = np.arange(Y.shape[1]) % max(len(fold_keys) - 1, 2) if Y.size else np.zeros(1, int)
        for dname in decoders:
            from r25_decoder import mk
            dec = mk(dname, prior, b2, sd, a2, b2)
            if dec.needs_fit and Y.size:
                dec.fit(Y, C, masks=masks, za=za, folds=fdesc)
            per[dname].append(float(Q.run_cfg(recs, Q.StaticPolicy(regs, sub2), dec, nreg, a2, b2)["M4a"]))
            dec2 = mk(dname, prior, b2, sd, a2, b2)
            if dec2.needs_fit and Y.size:
                dec2.fit(Y, C, masks=masks, za=za, folds=fdesc)
            per[f"{dname}|ucb"].append(
                float(Q.run_cfg(recs, Q.UCBPolicy(sub2, b2, sd, m=Q.M_REG, beta=0.5), dec2, nreg, a2, b2)["M4a"]))
        # R25F 预注册配置：过原点读数 + 零先验 + UCB（只在零率高时预期有效）
        import r25_origin as OZ
        a0 = OZ.origin_slope(tot, sub2, ds.locmap, nreg)
        b0 = np.zeros(nreg)
        z0 = np.zeros(nreg)
        per.setdefault("origin|zero|ucb", []).append(
            float(Q.run_cfg(recs, Q.UCBPolicy(sub2, z0, sd, m=Q.M_REG, beta=0.5),
                            Q.MeanPrior(z0, sd, a0, b0), nreg, a0, b0)["M4a"]))
        per.setdefault("origin|mean|ucb", []).append(
            float(Q.run_cfg(recs, Q.UCBPolicy(sub2, prior, sd, m=Q.M_REG, beta=0.5),
                            Q.MeanPrior(prior, sd, a0, b0), nreg, a0, b0)["M4a"]))
        if (fi + 1) % 5 == 0 or fi == len(fold_keys) - 1:
            print(f"  [{tag}] {fi+1}/{len(fold_keys)} t={time.time()-t0:.0f}s", flush=True)
    return {k: float(np.nanmean(v)) for k, v in per.items()}


# ------------------------------------------------------------------ TaF
def load_taf(n_seq=24, max_frames=500, seed=0):
    dirs = sorted(glob.glob(str(TAF_ROOT / "*" / "*")))
    rng = np.random.default_rng(seed)
    pick = [dirs[i] for i in rng.choice(len(dirs), min(n_seq, len(dirs)), replace=False)]
    recs, groups, fzs = [], [], []
    for d in pick:
        for pf in sorted(glob.glob(d + "/data/chunk-*/*.parquet"))[:1]:
            t = _read_parquet(pf)
            if t is None:
                continue
            pm, ft = t
            T = pm.shape[0]
            if T > max_frames:
                idx = np.linspace(0, T - 1, max_frames).astype(int)
                pm, ft = pm[idx], ft[idx]
            T = pm.shape[0]
            X = pm.reshape(T, -1).T.astype(np.float32)      # (144, T)
            recs.append((d.split("/")[-1], pf, X))
            groups.append(d.split("/")[-1])
            fzs.append(ft[:, 2].astype(np.float64))
    return recs, groups, fzs, len(pick)


def _read_parquet(pf):
    import pyarrow.parquet as pq
    try:
        t = pq.read_table(pf).to_pandas()
        pm = np.stack([np.stack(list(v)).astype(np.float32) for v in t["observation.pressure_matrix"].values])
        ft = np.stack([np.asarray(v, dtype=np.float32).ravel() for v in t["observation.force_torque"].values])
        return pm, ft
    except Exception:
        return None


def taf_regions(rows=12, cols=12, nrow=3):
    """3 行块 x 6 列块 = 18 区，每区 4x2=8 个 taxel（按行优先展平）。"""
    regs = []
    for bi in range(nrow):
        r0, r1 = bi * (rows // nrow), (bi + 1) * (rows // nrow)
        for bj in range(6):
            c0, c1 = bj * (cols // 6), (bj + 1) * (cols // 6)
            idx = [r * cols + c for r in range(r0, r1) for c in range(c0, c1)]
            regs.append(np.array(idx, int))
    return regs


def fz_checks(recs, fzs, ds, g, sub2, a2, b2, prior, regs, nreg):
    """18 点读预算下 Fz 的可保留性与耦合误差的关系。"""
    get = Q.getrec(ds)
    idxs = ds.folds[g]
    rho, dl, lss = [], [], []
    for k, j in enumerate(idxs):
        X = recs[j][2].astype(np.float64)
        fz = fzs[j]
        pred = np.repeat(prior[:, None], X.shape[1], axis=1)
        for rr in regs:
            ai = np.asarray(sub2[rr], int)
            pred[rr, :] = np.maximum(a2[rr] * X[ai, :].sum(0) + b2[rr], 0.0)
        est = pred.sum(0)          # 18 点读预算下的"总压力"代理
        if est.std() > 1e-9 and fz.std() > 1e-9:
            ra = np.argsort(np.argsort(est)); rb = np.argsort(np.argsort(np.abs(fz)))
            rho.append(float(np.corrcoef(ra, rb)[0, 1]))
        dfz = np.abs(np.diff(fz))
        if dfz.size > 4:
            # 与份额变化同步：用 pred 的份额 L1 变化
            s = pred / np.maximum(pred.sum(0), 1e-12)[None, :]
            dsh = np.abs(np.diff(s, axis=1)).sum(0)
            lo, hi = np.quantile(dfz, 0.25), np.quantile(dfz, 0.75)
            dl.append(float(dsh[dfz <= lo].mean()) if (dfz <= lo).any() else np.nan)
            lss.append(float(dsh[dfz >= hi].mean()) if (dfz >= hi).any() else np.nan)
    return {"fz_spearman_readbudget": float(np.nanmean(rho)) if rho else None,
            "dshare_low_dFz": float(np.nanmean(dl)) if dl else None,
            "dshare_high_dFz": float(np.nanmean(lss)) if lss else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="rg", choices=["rg", "taf", "both"])
    ap.add_argument("--seq", type=int, default=24)
    args = ap.parse_args()
    out = {}
    if args.which in ("rg", "both"):
        recs, groups, nch = load_rg()
        # 区域：通道共激活谱 k-means(18)
        Xs = np.hstack([r[2] for r in recs[:40]]).astype(np.float64)
        prof = Xs @ Xs.T
        prof = prof / (np.linalg.norm(prof, axis=1, keepdims=True) + 1e-12)
        lab = kmeans(prof, 18, seed=3)
        region_pos = [np.where(lab == c)[0] for c in range(18)]
        region_pos = [rp for rp in region_pos if len(rp)]
        ds = build_ds("ReachGrasp", recs, groups, region_pos, len(region_pos), nch, "subject")
        t0 = time.time()
        m = run_db(ds, tag="RG")
        # 恒等式与高频变化（用 static+mean 的预测）
        g = sorted(ds.folds)[0]
        tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
        sub2, a2, b2 = R.bank(tot, ds, ks=(2,))[2]
        prior = np.array([tot["Sy"][r] / max(tot["N"], 1.0) for r in range(ds.nreg)])
        regs = Q.static_regions(b2)
        idc = resid_and_bins(Q.getrec(ds)(g), regs, sub2, a2, b2, prior, ds.nreg)
        zr, ar = regime_stats(ds)
        out["ReachGrasp"] = {"admission": {"zero_true_rate": zr, "activity_rate": ar,"files": len(recs), "subjects": len(set(groups)),
                                           "channels": int(nch), "nreg": int(ds.nreg),
                                           "frames_per_file": int(recs[0][2].shape[1]),
                                           "region_sizes": [int(len(x)) for x in region_pos],
                                           "notes": "力通道有符号 -> 整流为 >=0；100 Hz 降采样到 <=700 帧/文件"},
                              "M4a": m, "identity": idc, "runtime_s": round(time.time() - t0, 1)}
        print(f"[RG] {m} identity={idc}", flush=True)
    if args.which in ("taf", "both"):
        recs, groups, fzs, npick = load_taf(n_seq=args.seq)
        regs = taf_regions()
        ds = build_ds("TaF", recs, groups, regs, 18, recs[0][2].shape[0], "sequence")
        t0 = time.time()
        m = run_db(ds, tag="TAF")
        g = sorted(ds.folds)[0]
        tot = R.merge_tot([ds.stats[x] for x in ds.stats if x != g])
        sub2, a2, b2 = R.bank(tot, ds, ks=(2,))[2]
        prior = np.array([tot["Sy"][r] / max(tot["N"], 1.0) for r in range(18)])
        st_regs = Q.static_regions(b2)
        idc = resid_and_bins(Q.getrec(ds)(g), st_regs, sub2, a2, b2, prior, 18)
        fzc = fz_checks(recs, fzs, ds, g, sub2, a2, b2, prior, st_regs, 18)
        zr, ar = regime_stats(ds)
        out["TaF"] = {"admission": {"zero_true_rate": zr, "activity_rate": ar,"sequences_available": npick, "sequences_used": len(recs),
                                    "taxels": int(recs[0][2].shape[0]), "nreg": 18,
                                    "frames_per_sequence": int(recs[0][2].shape[1]),
                                    "region_sizes": [int(len(x)) for x in regs],
                                    "notes": "12x12 压阻 -> 3x6 块 18 区（每区 8 taxel）；外部真值 = ATI 六轴力"},
                     "M4a": m, "identity": idc, "fz": fzc, "runtime_s": round(time.time() - t0, 1)}
        print(f"[TAF] {m} identity={idc} fz={fzc}", flush=True)
    fn = f"R25E_PHYS_{args.which.upper()}.json"
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("written", fn)


if __name__ == "__main__":
    t0 = time.time()
    main()
