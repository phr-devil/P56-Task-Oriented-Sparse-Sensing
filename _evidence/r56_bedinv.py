# -*- coding: utf-8 -*-
"""R55C | BedPress 支撑面不变表征实验（325 个独立静态配置）

三件事:
 1. 方差分解: 压力场方差里有多少由「床垫」解释、多少由「受试者」解释、多少由「姿势/试次」解释。
 2. 域适应: 目标床垫的**无标注**压力场均值 μ_m / 标准差 σ_m 可从部署现场直接记录，
    因此 (P-μ_m) 与 (P-μ_m)/σ_m 是合法的 transductive 归一化。检验它能否恢复跨床垫泛化。
 3. 三种划分 (LOSO 跨人 / LOMO 跨床垫 / JOINT 联合) 下的 24 关节测地角误差，对照常数基线。

全部为闭式岭回归，CPU 秒级；每次划分内部用嵌套 LOSO 选 alpha。
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(ROOT, "_evidence", "r56_out")
NJ = 24
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


def load():
    z = np.load(os.path.join(ROOT, "_DATA_STAGING", "R55", "bedpress_cfg.npz"))
    P = z["P"].astype(np.float32)
    aa = z["aa"].astype(np.float32)
    sid = z["sid"].astype(np.int64)
    matt = z["matt"].astype(np.int64)
    trial = z["trial"].astype(np.int64)
    x = np.log1p(np.maximum(P, 0)) / np.log1p(max(1.0, float(np.percentile(P, 99.5))))
    ok = np.isfinite(aa).all(axis=(1, 2))
    # SMPL 输出缺失的配置（14/325）直接剔除，不做插补
    return dict(x=x[ok].reshape(int(ok.sum()), -1), aa=aa[ok], sid=sid[ok], matt=matt[ok],
                trial=trial[ok], n=int(ok.sum()), n_drop=int((~ok).sum()))


def aa2R(aa):
    th = np.linalg.norm(aa, axis=-1, keepdims=True) + 1e-9
    k = aa / th
    K = np.zeros(aa.shape[:-1] + (3, 3), np.float32)
    K[..., 0, 1] = -k[..., 2]; K[..., 0, 2] = k[..., 1]
    K[..., 1, 0] = k[..., 2]; K[..., 1, 2] = -k[..., 0]
    K[..., 2, 0] = -k[..., 1]; K[..., 2, 1] = k[..., 0]
    I = np.eye(3, dtype=np.float32)
    st = np.sin(th)[..., None]
    return I + st * K + (1 - np.cos(th))[..., None] * (K @ K)


def geo(A, B):
    """A,B: (n,NJ,3) axis-angle -> (n,NJ) 度"""
    R = aa2R(A) @ np.transpose(aa2R(B), (0, 1, 3, 2))
    tr = np.trace(R, axis1=-2, axis2=-1)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def r2(a, b):
    a, b = a.ravel(), b.ravel()
    return float(1 - ((a - b) ** 2).sum() / max(1e-9, ((a - a.mean()) ** 2).sum()))


def prep(x, g, mode, ref_group=None):
    """按 ref_group 分组估计无标注均值/尺度并做变换（部署时目标床垫的无标注场可直接取得）。"""
    if mode == "raw":
        return x
    gs = np.unique(g) if ref_group is None else np.unique(ref_group)
    mu = np.zeros_like(x); sd = np.ones_like(x)
    for m in gs:
        sel = g == m
        if sel.sum() < 2:
            continue
        mu[sel] = x[sel].mean(0, keepdims=True)
        s = x[sel].std(0, keepdims=True) + 1e-6
        sd[sel] = s
    if mode == "ctr":
        return x - mu
    if mode == "std":
        return (x - mu) / sd
    if mode == "l2":                      # 只去除总压力质量（标量增益）
        n = np.linalg.norm(x, axis=1, keepdims=True) + 1e-9
        return x / n
    raise ValueError(mode)


class RidgeSVD:
    """闭式岭回归（经济 SVD），对多个 alpha 复用同一分解。"""

    def __init__(self, alpha=1.0, center=True):
        self.alpha, self.center = float(alpha), center

    def fit(self, X, Y):
        X = np.asarray(X, np.float64); Y = np.asarray(Y, np.float64)
        self.mx = X.mean(0) if self.center else np.zeros(X.shape[1])
        self.my = Y.mean(0)
        Xc = X - self.mx
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.U, self.s, self.Vt, self.Yc = U, s, Vt, Y - self.my
        return self

    def coef(self, alpha):
        f = self.s / (self.s ** 2 + alpha)
        return self.Vt.T @ (f[:, None] * (self.U.T @ self.Yc))

    def predict(self, X, alpha=None):
        W = self.W if alpha is None else self.coef(alpha)
        return (np.asarray(X, np.float64) - self.mx) @ W + self.my


def fit_eval(X, Y, tr, te, alphas=ALPHAS):
    Ytr = Y[tr].reshape(len(tr), -1)
    Yte = Y[te].reshape(len(te), -1)
    mdl = RidgeSVD().fit(X[tr], Ytr)
    idx = np.arange(len(tr))
    best, best_a = None, alphas[0]
    for a in alphas:
        errs = []
        for f in range(3):
            hod = idx % 3 == f
            if hod.sum() < 5 or (~hod).sum() < 5:
                continue
            mm = RidgeSVD().fit(X[tr][~hod], Ytr[~hod])
            errs.append(geo(mm.predict(X[tr][hod], a).reshape(-1, NJ, 3), Y[tr][hod]).mean())
        s = float(np.mean(errs)) if errs else 1e9
        if best is None or s < best:
            best, best_a = s, a
    p = mdl.predict(X[te], best_a).reshape(-1, NJ, 3)
    E = geo(p, Y[te])
    cst = np.repeat(Ytr.mean(0)[None], len(te), 0).reshape(-1, NJ, 3)
    Ec = geo(cst, Y[te])
    return {"geo": round(float(E.mean()), 2), "geo_body": round(float(E[:, 1:].mean()), 2),
            "const": round(float(Ec.mean()), 2), "alpha": best_a, "n_te": int(len(te))}


def var_decomp(x, sid, matt, trial):
    """压力场方差的分组解释率（组均值预测的 R^2，留一法无偏化不必要，样本独立）"""
    out = {}
    for nm, g in (("subject", sid), ("mattress", matt), ("trial", trial)):
        pred = np.zeros_like(x)
        for k in np.unique(g):
            sel = g == k
            pred[sel] = x[sel].mean(0, keepdims=True)
        out[nm] = round(r2(pred, x), 4)
    # 加性联合模型：subject + mattress 的组均值可加拟合（两因子最小二乘）
    n = len(x)
    D = []
    for g, lvl in ((sid, np.unique(sid)), (matt, np.unique(matt)), (trial, np.unique(trial))):
        M = np.zeros((n, len(lvl)), np.float32)
        for j, k in enumerate(lvl):
            M[:, j] = (g == k).astype(np.float32)
        D.append(M)
    A = np.concatenate(D, 1)
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    out["subject+mattress+trial"] = round(r2(A @ coef, x), 4)
    A2 = np.concatenate(D[:2], 1)
    coef2, *_ = np.linalg.lstsq(A2, x, rcond=None)
    out["subject+mattress"] = round(r2(A2 @ coef2, x), 4)
    return out


def main():
    d = load()
    x, Y, sid, matt, trial = d["x"], d["aa"], d["sid"], d["matt"], d["trial"]
    res = {"n_cfg": d["n"], "n_drop": d["n_drop"], "n_sub": int(len(np.unique(sid))), "n_matt": int(len(np.unique(matt))),
           "var_decomp": var_decomp(x, sid, matt, trial), "splits": {}}
    print("var_decomp", res["var_decomp"], flush=True)

    # 变换族: raw / 只除总质量 / 去床垫均值 / 床垫标准化 / 去受试者均值（对照）
    for mode in ("raw", "l2", "ctr_m", "std_m", "ctr_s"):
        for kind in ("lomo", "loso"):
            g = matt if kind == "lomo" else sid
            grp = sid if mode.endswith("_s") else matt
            m2 = {"ctr_m": "ctr", "std_m": "std", "ctr_s": "ctr"}.get(mode, mode)
            X = prep(x, grp, m2, ref_group=grp)
            rows = []
            for h in np.unique(g):
                te = np.where(g == h)[0]; tr = np.where(g != h)[0]
                r = fit_eval(X, Y, tr, te)
                r["hold"] = int(h)
                rows.append(r)
            key = "%s|%s" % (kind, mode)
            res["splits"][key] = {
                "geo": round(float(np.mean([r["geo"] for r in rows])), 2),
                "geo_sd": round(float(np.std([r["geo"] for r in rows], ddof=1)), 2),
                "const": round(float(np.mean([r["const"] for r in rows])), 2),
                "rows": rows}
            print("%-12s geo %6.2f +- %5.2f   const %6.2f   rel %+.1f%%"
                  % (key, res["splits"][key]["geo"], res["splits"][key]["geo_sd"],
                     res["splits"][key]["const"],
                     100 * (res["splits"][key]["geo"] / res["splits"][key]["const"] - 1)), flush=True)
    with open(os.path.join(OUTD, "B_INV.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("saved B_INV.json")


if __name__ == "__main__":
    main()
