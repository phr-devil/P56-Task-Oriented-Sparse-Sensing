"""R20：新数据准入后的**跨库复现**（EgoTactile / STAG），只读。

目的不是"跑出更好的模型"，而是检验 D1 上的三条结论能否在**不同传感器硬件**上复现：

1. 预算前沿：`obs` 早饱和而 `cap` 继续上升（R18C）；
2. 风险随 k 的下降形态，以及"低压力节点是否高价值"（R19：不存在）；
3. 时间错位律：M4a 随 lag 单调退化，且轨线可由目标自相关 `ρ_y(τ)` 预测（R20 主结果）。

**协议翻译（必须显式声明，否则数字不可比）**：

| 项 | D1 | EgoTactile | STAG |
|---|---|---|---|
| 原生通道 | 361 sensel（725 行中 364 空） | 256 raw → **137** 唯一 | **548** 有效 taxel（32×32） |
| 区 | 18 个解剖区（由 `iColRegion` 给出） | **11 个 functional_area**（官方映射） | **18 个 k-means 空间区**（本脚本自建，无官方分区） |
| 采样率 | 50 Hz | ~15 Hz | 7.33 Hz |
| 单位 | kPa（已截顶 517.11） | 数据卡称 N，原始 0–255 | int16 相对值 446–1000，无 N 标定 |
| 基线 | 0 | 0（8.5% 非零） | 逐 taxel 5% 分位（有效 taxel 静息约 510） |
| 交叉验证 | LOSO 22 | LOSO 11 | leave-one-object-out（27 物体） |

区数不同 ⇒ **M4a 的绝对值不可跨库比较**（份额空间维度不同、CVaR 单元不同）。
可比较的是**形状**：单调性、饱和点、相对降幅、lag 轨线的可预测性。

STAG 无 `subjectId`，只能做单受试者内的物体外推；EgoTactile 有 p001–p011，可做真 LOSO。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "p_b"))
DATA = Path("D:/workbuddy-work/56-data")

import exp_core as EC          # noqa: E402
import protocol as P           # noqa: E402

ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3)
K_DENSE = (1, 2, 4, 6, 8, 12, 18, 24, 36, 48, 72, 96, 128)
RAND_SEEDS = (7, 19, 31)


# --------------------------------------------------------------- M4a（通用区数）
def m4a_generic(Rt_list, Rh_list, min_n=100):
    """Rt_list/Rh_list: 每组一个 (R, T) 数组。ACT-EQ + 区内 CVaR90。

    与 `protocol.cvar_region_activity` 同式，但组是"记录"而非 D1 的"活动"。
    """
    Ms = []
    for Rt, Rh in zip(Rt_list, Rh_list):
        tot = Rt.sum(axis=0); ok = tot > 0
        if not ok.any():
            continue
        ct = Rt[:, ok] / tot[ok]
        th = Rh[:, ok].sum(axis=0)
        ch = np.zeros_like(ct)
        m = th > 0
        if m.any():
            ch[:, m] = Rh[:, ok][:, m] / th[m]
        L = np.abs(ch - ct)
        Ms.append(np.array([P.cvar_tail(L[r], min_n) for r in range(L.shape[0])]))
    if not Ms:
        return float("nan")
    per_act = np.array([np.nanmean(M) for M in Ms])
    f = per_act[np.isfinite(per_act)]
    return float(f.mean()) if f.size else float("nan")


def region_mass(X, reg_idx):
    """(C,N) → (R,N) 区质量。"""
    out = np.zeros((len(reg_idx), X.shape[1]))
    for r, idx in enumerate(reg_idx):
        if len(idx):
            out[r] = X[idx, :].sum(axis=0)
    return out


# --------------------------------------------------------------- 适配器
def load_egotactile(cache=True):
    """返回 records=[(subject, object, X(C,N))], reg_idx(11×变长), names。"""
    cpath = HERE / "_cache_egotactile.npz"
    base = DATA / "accepted" / "EgoTactile" / "raw_gloved_hand" / "Raw_data" / "gloved_hand"
    note = json.loads((DATA / "accepted" / "EgoTactile" / "official_docs" /
                       "supplementary_tactile_note.json").read_text(encoding="utf-8"))
    sd = note["EgoTactilePressureGlove"]["sensor_idx_description"]
    area, raw = [], []
    for k in sorted(sd, key=lambda s: int(s.split("_")[-1])):
        s = sd[k]
        a = int(re.search(r"functional_area_idx=(\d+)", s).group(1))
        m = int(re.search(r"raw pressure index=(\d+)", s).group(1))
        area.append(a); raw.append(m - 1)
    area = np.array(area); raw = np.array(raw)
    uniq, inv = np.unique(raw, return_inverse=True)
    area_of_chan = np.zeros(len(uniq), dtype=int)
    for ch, u in zip(inv, np.arange(len(inv))):
        pass
    # 每个唯一 raw 通道取其所服务功能区的众数
    for u_i, u in enumerate(uniq):
        vals = area[raw == u]
        area_of_chan[u_i] = int(np.bincount(vals).argmax())
    reg_idx = [np.where(area_of_chan == a)[0] for a in range(11)]

    if cache and cpath.exists():
        z = np.load(cpath, allow_pickle=True)
        recs = [(str(s), str(o), X) for s, o, X in zip(z["s"], z["o"], z["X"])]
        return recs, reg_idx

    subs = sorted([p for p in base.glob("p*") if p.is_dir()])
    recs = []
    t0 = time.time()
    for p in subs:
        for obj in sorted([q for q in p.glob("*") if q.is_dir()]):
            for rep in sorted([q for q in obj.glob("repeat*") if q.is_dir()]):
                fj = rep / "data.json"
                if not fj.exists():
                    continue
                d = json.loads(fj.read_text(encoding="utf-8"))
                if not d:
                    continue
                S = np.array([fr["RH"]["sensor_256"] for fr in d], dtype=np.float32)
                recs.append((p.name, obj.name, S[:, uniq].T.copy()))
        print(f"  [ego] {p.name} cum={len(recs)} {time.time()-t0:.0f}s", flush=True)
    if cache:
        try:
            np.savez_compressed(cpath, s=np.array([r[0] for r in recs]),
                                o=np.array([r[1] for r in recs]),
                                X=np.array([r[2] for r in recs], dtype=object))
        except Exception as e:
            print("cache warn:", e)
    return recs, reg_idx


def load_stag(nreg=18, seed=0):
    from scipy.io import loadmat
    p = DATA / "accepted" / "STAG" / "datasets" / "classification_lite.zip"
    z = zipfile.ZipFile(p)
    tmp = HERE / "_tmp_stag.mat"
    tmp.write_bytes(z.read("metadata.mat"))
    m = loadmat(str(tmp), squeeze_me=False, struct_as_record=False)
    # 必须用 float64：int16→float32 后 `std(axis=0)` 在 13.5 万样本上出现灾难性抵消，
    # 会把 476 个恒定通道（全 510）算成 std≈1.03，静默把"548 个有效 taxel"变成 1024 个。
    pr = m["pressure"].astype(np.float64)
    rid = m["recordingId"].ravel().astype(int)
    oid = m["objectId"].ravel().astype(int)
    P32 = pr.reshape(pr.shape[0], -1)
    varmask = P32.std(axis=0) > 0
    base = np.percentile(P32[:, varmask], 5, axis=0)
    S = np.maximum(P32[:, varmask] - base[None, :], 0.0)
    coords = np.array(np.unravel_index(np.where(varmask)[0], (32, 32))).T.astype(float)
    # 确定性 k-means
    rng = np.random.default_rng(seed)
    C = coords[rng.choice(len(coords), nreg, replace=False)]
    for _ in range(60):
        d = ((coords[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        lab = d.argmin(axis=1)
        for r in range(nreg):
            if (lab == r).any():
                C[r] = coords[lab == r].mean(axis=0)
    reg_idx = [np.where(lab == r)[0] for r in range(nreg)]
    recs = []
    for r in np.unique(rid):
        sel = (rid == r)
        recs.append((str(int(oid[sel][0])), str(int(r)), S[sel].T.copy()))
    tmp.unlink()
    return recs, reg_idx, int(varmask.sum())


# --------------------------------------------------------------- 统计与模型
def build(records, reg_idx):
    """按组（受试者/物体）累加 18 区统计量与交叉矩。"""
    Rt_all, keys = [], []
    for g, _rec, X in records:
        Rt_all.append(region_mass(X, reg_idx)); keys.append(g)
    return Rt_all, np.array(keys)


def scan(records, reg_idx, groups, group_names, lag_s, fps, tag):
    C = len(reg_idx)
    nG = len(group_names)
    gidx = {g: i for i, g in enumerate(group_names)}
    Rt_all, G_of = build(records, reg_idx)

    # 设计 Gram（全体，循环平移不变）
    D = records[0][2].shape[0]
    Aug = np.zeros((D + 1, D + 1)); XY = np.zeros((nG, D, C))
    Sy = np.zeros((nG, C)); YY = np.zeros((nG, C, C)); N = np.zeros(nG)
    for (g, _rec, X), Rt in zip(records, Rt_all):
        gi = gidx[g]
        A = np.zeros((D + 1, D + 1)); A[:D, :D] = X @ X.T
        s = X.sum(axis=1); A[:D, D] = s; A[D, :D] = s; A[D, D] = X.shape[1]
        Aug += A
        XY[gi] += X @ Rt.T
        Sy[gi] += Rt.sum(axis=1); YY[gi] += Rt @ Rt.T; N[gi] += Rt.shape[1]

    hot = np.array([np.maximum(records[i][2], 0).mean(axis=1).mean()
                    for i in range(len(records))])
    # 记录等权的热度
    hrec = np.zeros(D); cnt = np.zeros(D)
    for (g, _r, X) in records:
        hrec += np.maximum(X, 0).mean(axis=1); cnt += 1
    hot = hrec / np.maximum(cnt, 1.0)

    res = {"k": {}, "lag": {}}
    folds = sorted(set(group_names))
    for k in K_DENSE:
        if k > D:
            continue
        m4, ob, cp, idf = [], [], [], []
        sels = {"hot": [np.argsort(-hot)[:k]],
                "rand": [np.random.default_rng(s * 997 + k).choice(D, k, replace=False)
                         for s in RAND_SEEDS]}
        # reg：按"区内最高热度"给区排序，轮转分配（k=C 时每区一个）
        order = [np.argsort(-hot[r]) for r in reg_idx]
        rrank = np.argsort(-np.array([hot[r].max() for r in reg_idx]))
        cnt = np.zeros(C, dtype=int); selr = []
        while len(selr) < k:
            for r in rrank:
                if len(selr) >= k:
                    break
                if cnt[r] < len(order[r]):
                    selr.append(int(reg_idx[r][order[r][cnt[r]]])); cnt[r] += 1
        sels["reg"] = [np.array(selr[:k], dtype=int)]
        for rule, sl in sels.items():
            for sel in sl:
                sel = np.asarray(sorted(set(sel))[:k], int)
                if len(sel) < k:
                    continue
                m4f, obf, cpf, idff = [], [], [], []
                for fo in folds:
                    tr = [i for i, g in enumerate(group_names) if g != fo]
                    te = [i for i, g in enumerate(group_names) if g == fo]
                    G = Aug[np.ix_(np.append(sel, D), np.append(sel, D))]
                    B = np.zeros((k + 1, C))
                    B[:-1] = XY[tr][:, sel, :].sum(axis=0)
                    B[-1] = Sy[tr].sum(axis=0)
                    best, ba = np.inf, ALPHAS[0]
                    for al in ALPHAS:
                        Gf = G.copy(); dd = np.arange(k + 1); Gf[dd, dd] += al
                        Wt = np.linalg.solve(Gf, B)
                        e = -2 * float(np.trace(Wt.T @ B)) + float(np.trace(Wt.T @ G @ Wt))
                        if e < best:
                            best, ba = e, al
                    Gf = G.copy(); dd = np.arange(k + 1); Gf[dd, dd] += ba
                    Wt = np.linalg.solve(Gf, B)
                    Rtl, Rhl = [], []
                    for i in te:
                        X = records[i][2]
                        Rh = np.maximum(Wt[:-1].T @ X[sel, :] + Wt[-1][:, None], 0.0)
                        Rtl.append(Rt_all[i]); Rhl.append(Rh)
                    m4f.append(m4a_generic(Rtl, Rhl))
                    # obs/cap 在测试组上统计
                    nn = sum(Rt_all[i].shape[1] for i in te)
                    obf.append(float(np.mean([(records[i][2][sel, :] > 0).any(axis=0).mean()
                                              for i in te])))
                    cpn = cpd = 0.0
                    # 选点覆盖的区
                    cover = sorted({int(r) for r in range(C)
                                    if np.isin(reg_idx[r], sel).any()})
                    for i in te:
                        Rt = Rt_all[i]; tot = Rt.sum(axis=0); ok = tot > 0
                        cpn += float(Rt[np.ix_(cover, np.where(ok)[0])].sum())
                        cpd += float(tot[ok].sum())
                    cpf.append(cpn / max(cpd, 1e-12))
                    idff.append(_ident(Aug, sel, D))
                res["k"][f"{rule}|{k}"] = {
                    "M4a": float(np.nanmean(m4f)), "M4a_seed_sd":
                        float(np.nanstd(m4f, ddof=1)) if len(m4f) > 1 else 0.0,
                    "obs": float(np.mean(obf)), "cap": float(np.mean(cpf)),
                    "ident": float(np.mean(idff))}
        print(f"  [{tag}] k={k} hot={res['k'][f'hot|{k}']['M4a']:.4f} "
              f"reg={res['k'][f'reg|{k}']['M4a']:.4f} "
              f"rand={res['k'][f'rand|{k}']['M4a']:.4f}", flush=True)

    # lag 梯（B3 自重建 + B4 直接，训练与测试同时平移）
    for lab, tau in lag_s:
        d = int(round(tau * fps))
        m4_3, m4_4 = [], []
        for fo in folds:
            tr = [i for i, g in enumerate(group_names) if g != fo]
            te = [i for i, g in enumerate(group_names) if g == fo]
            # B3：全体 361→361 自重建（W 平移不变），只在测试端平移
            V = Aug[:D, :D].copy()
            V[np.diag_indices(D)] += 1.0
            Rtl, Rh3 = [], []
            for i in te:
                X = records[i][2]
                Xs = np.roll(X, d, axis=1) if d else X
                Rh = np.maximum(V @ Xs, 0.0)
                Rtl.append(Rt_all[i]); Rh3.append(region_mass(Rh, reg_idx))
            m4_3.append(m4a_generic(Rtl, Rh3))
        res["lag"][lab] = {"B3": float(np.nanmean(m4_3))}
        print(f"  [{tag}] lag {lab} ({d} 帧) B3={res['lag'][lab]['B3']:.4f}", flush=True)

    # 目标自相关
    ac = {}
    for lab, tau in lag_s:
        d = int(round(tau * fps))
        a_, b_ = [], []
        for Rt in Rt_all:
            if d == 0:
                a_.append(1.0); b_.append(1.0); continue
            if d >= Rt.shape[1]:
                continue
            A0 = Rt - Rt.mean(axis=1, keepdims=True)
            Bd = np.roll(Rt, d, axis=1) - Rt.mean(axis=1, keepdims=True)
            sa = np.sqrt((A0 ** 2).sum(axis=1)); sb = np.sqrt((Bd ** 2).sum(axis=1))
            ok = (sa > 1e-9) & (sb > 1e-9)
            if ok.any():
                cc = (A0[ok] * Bd[ok]).sum(axis=1) / (sa[ok] * sb[ok])
                a_.append(float(np.mean(cc)))
        ac[lab] = float(np.mean(a_)) if a_ else float("nan")
    res["autocorr"] = ac
    return res


def _ident(Aug, sel, D):
    sel = np.asarray(sel, int)
    un = np.setdiff1d(np.arange(D), sel)
    if un.size == 0:
        return 1.0
    Gss = Aug[np.ix_(sel, sel)].copy()
    dd = np.arange(Gss.shape[0])
    Gss[dd, dd] += 1e-6 * max(float(np.trace(Gss)) / max(len(sel), 1), 1e-9)
    Bsu = Aug[np.ix_(sel, un)]
    diag = Aug[np.ix_(un, un)][np.diag_indices(un.size)]
    sse = float(np.sum(diag - np.sum(Bsu * np.linalg.solve(Gss, Bsu), axis=0)))
    N = float(Aug[D, D]); mu = Aug[D, un] / max(N, 1.0)
    sse0 = float(np.sum(diag - N * mu * mu))
    return float(1.0 - sse / max(sse0, 1e-12))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ego", "stag"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    if a.dataset == "ego":
        recs, reg_idx = load_egotactile()
        groups = [r[0] for r in recs]
        fps = 15.0
        lag = [("L0", 0.0), ("L67m", 1 / 15), ("L250m", 0.25), ("L500m", 0.5),
               ("L1s", 1.0), ("L2s", 2.0), ("L5s", 5.0)]
        out = HERE / "R20E_EGOTACTILE.json"
        D = recs[0][2].shape[0]
        print(f"[ego] recs={len(recs)} channels={D} regions={len(reg_idx)} "
              f"frames={sum(r[2].shape[1] for r in recs)}", flush=True)
    else:
        recs, reg_idx, nvalid = load_stag()
        groups = [r[0] for r in recs]      # 物体 id = 组（leave-one-object-out）
        fps = 7.33
        lag = [("L0", 0.0), ("L136m", 1 / 7.33), ("L250m", 0.25), ("L500m", 0.5),
               ("L1s", 1.0), ("L2s", 2.0), ("L5s", 5.0)]
        out = HERE / "R20F_STAG.json"
        D = recs[0][2].shape[0]
        print(f"[stag] recs={len(recs)} channels={D} (valid {nvalid}) "
              f"regions={len(reg_idx)} frames={sum(r[2].shape[1] for r in recs)}", flush=True)

    names = sorted(set(groups))
    res = scan(recs, reg_idx, groups, names, lag, fps, a.dataset)
    res.update({"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
                "dataset": a.dataset, "n_records": len(recs), "channels": D,
                "n_regions": len(reg_idx), "groups": len(names),
                "frames": int(sum(r[2].shape[1] for r in recs)),
                "fps": fps, "elapsed_s": round(time.time() - t0, 1)})
    (a.out or out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {time.time()-t0:.0f}s -> {a.out or out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
