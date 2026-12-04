# -*- coding: utf-8 -*-
r"""R72 · 交叉解码器验证：换一个解码器，R71 的机制与算法否证还成立吗？

动机（R72 任务 2）
------------------
R71 的全部数字都出自 **JAPI**（72 token、4 级卷积、9.27e5 参数、注意力 + MoE + 链先验）。
读者会问：这些是"数据/物理的性质"，还是"这个网络的怪癖"？单一架构是 R71 自己列出的
第一条 limitation。本轮用一个**原则上不同**的解码器重做：

  **岭回归（闭式解）**：读 k 个区的压力统计量，线性映射到 14 关节坐标。
  没有表示学习、没有注意力、没有先验、没有随机初始化、没有训练轮次。

两个特征口径（都跑，互为对照）：
  `mean`：每区 1 个特征（区均值）——最简、最透明；
  `rich`：每区 3 个特征（均值 / 最大值 / 标准差）——把"区内峰值与展布"也给线性解码器。

三个问题
--------
Q1 机制：四类扰动（whole / partial / zeromean / failure）的量级序与配对方向是否复现？
        特别是 **failure ≫ partial**（R71 的 4.6×）与 **zeromean > partial**（净平移不是机制）。
Q2 排序：布局在"移位/丢失损伤"上的排序，跨解码器是否一致（ρ(JAPI, ridge)）？
        若一致 ⇒ 损伤是布局的性质，不是解码器的性质。
Q3 选择：`nomopt` 是否仍是 Pareto 最优？扰动感知重排（partial/whole/failure 三种口径）
        是否仍然净亏？外加 6 个**外部强基线**（energy/grid/fps/rand/QR-pivot/kmeans）。

协议
----
* 折：与 JAPI 完全相同的 5 折（`SLP.folds(5,0)`，受试者互斥）。
* 内层：与 JAPI 完全相同的 4 个内层组（`r69_lib.inner_groups`）⇒ 设计侧/评估侧分离。
* 条件：与 `r71_final.conditions` + `r71_fail.conds_fail` 同构（同一批规则、同一批方向）。
* 缺失槽（脱落）用**训练侧均值**填补：模型参数不动、只补输入 ⇒ 不把"重新拟合"混进损伤。
* alpha：训练受试者上的 4 折受试者级 CV（网格 1e-3…1e3）。
* 指标：逐帧可见关节平均欧氏误差 × 209.57 = px；先按受试者平均，再做配对。

输出 `XDEC72_{feats}.json`
"""
import argparse
import json
import os
import time

import numpy as np

import r70_lib as X70
import r71_lib as X

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
NR, NC, NRG = X.NR, X.NC, X.NRG
DIAG = X70.DIAG
DIRS3 = ((-1, 0, "up"), (1, 0, "dn"), (0, 1, "rt"))
ALPHAS = (0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
NJ = 14


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def jd(p, o):
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


# ---------------------------------------------------------------- 特征
def region_stats(xn):
    """(N,192,84) -> (mean, max, std) 三个 (N,72) 矩阵（每区 16x14）。

    区划分与 `r55_sparse.region_map` 逐位一致（linspace 切分 ⇒ 192/12=16、84/6=14）。
    """
    n = len(xn)
    b = xn.reshape(n, NR, 192 // NR, NC, 84 // NC)
    mean = b.mean(axis=(2, 4)).reshape(n, NRG)
    mx = b.max(axis=(2, 4)).reshape(n, NRG)
    sd = b.std(axis=(2, 4)).reshape(n, NRG)
    return mean, mx, sd


def feature_tensor(xn, feats):
    """返回 (N,72,p)：
       mean  p=1  区均值
       rich  p=3  均值/最大/标准差
       pool  p=8  区内 4x2 分块均值（保留区内空间结构，仍完全线性）
    """
    n = len(xn)
    if feats in ("mean", "rich"):
        mean, mx, sd = region_stats(xn)
        t = [mean] if feats == "mean" else [mean, mx, sd]
        return np.stack(t, -1)
    b = xn.reshape(n, NR, 192 // NR, NC, 84 // NC)          # (n,12,16,6,14)
    rb = [slice(i * 4, (i + 1) * 4) for i in range(4)]      # 4 段（每段 4 行）
    cb = [slice(0, 7), slice(7, 14)]                        # 2 段（每段 7 列）
    parts = [b[:, :, r, :, c].mean(axis=(2, 4)).reshape(n, NRG) for r in rb for c in cb]
    return np.stack(parts, -1)                              # (n,72,8)


def slots(lay, pert):
    """逐槽的实际读数位置（与 `r71_lib.resolve71` 语义逐条对齐）；None = 该槽丢失。

    与 resolve71 的差别只在于**保留槽位对齐**：resolve71 返回"实际读了哪些区"的列表
    （dropm 时长度缩短），线性解码器需要知道"第 i 个特征缺了"。
    """
    lay = [int(r) for r in lay]
    if pert is None:
        return list(lay)
    kind = pert[0]
    if kind == "dropm":
        S = set(int(r) for r in pert[1])
        return [None if r in S else r for r in lay]
    if kind == "shift":
        _, dr, dc = pert
        out = []
        for r in lay:
            i, j = divmod(r, NC)
            i2, j2 = i + int(dr), j + int(dc)
            out.append(i2 * NC + j2 if (0 <= i2 < NR and 0 <= j2 < NC) else None)
        return out
    if kind == "sshift":
        _, S, dr, dc = pert
        S = set(int(x) for x in S)
        out = []
        for r in lay:
            if r not in S:
                out.append(r)
                continue
            i, j = divmod(r, NC)
            i2, j2 = i + int(dr), j + int(dc)
            out.append(i2 * NC + j2 if (0 <= i2 < NR and 0 <= j2 < NC) else None)
        return out
    if kind == "mshift":
        d = {int(r): (int(dr), int(dc)) for r, dr, dc in pert[1]}
        out = []
        for r in lay:
            if r not in d:
                out.append(r)
                continue
            dr, dc = d[r]
            i, j = divmod(r, NC)
            i2, j2 = i + dr, j + dc
            out.append(i2 * NC + j2 if (0 <= i2 < NR and 0 <= j2 < NC) else None)
        return out
    raise ValueError(kind)


def feat(F3, idx, pos, wm=False):
    """返回 (Xf, miss)：Xf (len(idx), k*(p+wm))，miss 为缺失列掩码。

    F3: (N,72,p) 特征张量；`r71_lib.resolve71` 的语义在这里体现为"槽 → 实际区"的映射。
    `wm=True` 时每槽追加一个**读数指示位**（1=该槽真读到，0=丢失）——
    这是线性解码器版本的"掩码通道"，JAPI 天生就有。
    """
    p, k = F3.shape[2], len(pos)
    q = p + (1 if wm else 0)
    Xf = np.zeros((len(idx), k * q), np.float64)
    miss = np.zeros(k * q, bool)
    for s, r in enumerate(pos):
        if r is None:
            miss[s * q:(s + 1) * q] = True
            continue
        Xf[:, s * q:s * q + p] = F3[idx, r]
        if wm:
            Xf[:, s * q + p] = 1.0
    return Xf, miss


# ---------------------------------------------------------------- 岭
class Ridge:
    """中心化 + 标准化特征的闭式岭。alpha 作用在标准化尺度上。"""

    def __init__(self, alpha):
        self.a = float(alpha)

    def fit(self, Xf, Y):
        self.mu = Xf.mean(0)
        self.sd = Xf.std(0)
        self.sd[self.sd < 1e-8] = 1e-8
        Z = (Xf - self.mu) / self.sd
        self.ym = Y.mean(0)
        A = Z.T @ Z + self.a * np.eye(Z.shape[1])
        self.w = np.linalg.solve(A, Z.T @ (Y - self.ym))
        return self

    def predict(self, Xf):
        return ((Xf - self.mu) / self.sd) @ self.w + self.ym


def cv_alpha(mats, idx, sid, pos, Y, groups=4, seed=11):
    """受试者级 K 折 CV 选 alpha（只用该布局的标称特征）。"""
    Xf, _ = feat(mats, idx, pos)
    subs = np.unique(sid)
    perm = np.random.RandomState(seed).permutation(len(subs))
    folds = [set(subs[perm[i::groups]].tolist()) for i in range(groups)]
    best, ba = np.inf, ALPHAS[0]
    for a in ALPHAS:
        errs = []
        for g in folds:
            m = np.array([s in g for s in sid])
            if m.all() or (~m).all():
                continue
            r = Ridge(a).fit(Xf[~m], Y[idx][~m])
            d = np.linalg.norm((r.predict(Xf[m]) - Y[idx][m]).reshape(int(m.sum()), NJ, 2), axis=-1)
            errs.append(float(np.nanmean(d)))
        if errs and np.mean(errs) < best:
            best, ba = float(np.mean(errs)), a
    return ba


def per_frame_err(P, Yv, Vv):
    """P (n,28) / Yv (n,28) 归一化坐标；Vv (n,14) 可见性 -> 逐帧可见关节平均误差（px）。"""
    d = np.linalg.norm(P.reshape(len(P), NJ, 2) - Yv.reshape(len(Yv), NJ, 2), axis=-1) * DIAG
    d = np.where(Vv > 0, d, np.nan)
    return np.nanmean(d, axis=1)


# ---------------------------------------------------------------- 条件表
def conditions(lay):
    """与 R71 同构：nom / whole / sel(alt,blk) / unseen(tail,mix) / zm / fail(alt,blk,one)。"""
    out = [("nom", None, "nom", {})]
    for dr, dc, tg in DIRS3:
        out.append((X.pkey71(("shift", dr, dc)), ("shift", dr, dc), "whole", {"dir": tg}))
    for rule in ("alt", "blk"):
        S = X.subset_rule(lay, rule)
        for dr, dc, tg in DIRS3:
            out.append((X.pkey71(("sshift", S, dr, dc)), ("sshift", S, dr, dc),
                        "sel", {"rule": rule, "dir": tg}))
    S = X.subset_rule(lay, "tail")
    for dr, dc, tg in DIRS3:
        out.append((X.pkey71(("sshift", S, dr, dc)), ("sshift", S, dr, dc),
                    "unseen", {"rule": "tail", "dir": tg}))
    alt = set(X.subset_rule(lay, "alt"))
    tail = X.subset_rule(lay, "tail")
    pairs = [(r, -1, 0) for r in sorted(alt)] + [(r, 1, 0) for r in tail if r not in alt]
    out.append((X.pkey71(("mshift", pairs, "mx")), ("mshift", pairs, "mx"),
                "unseen", {"rule": "mix", "dir": "mix"}))
    pr, bad = X.valid_zeromean(lay, "alt")
    if bad == 0 and pr:
        out.append((X.pkey71(("mshift", pr, "zm")), ("mshift", pr, "zm"),
                    "zm", {"rule": "alt", "dir": "zm"}))
    for rule in ("alt", "blk"):
        S = X.subset_rule(lay, rule)
        out.append((X.pkey71(("dropm", S, "hidden")), ("dropm", S, "hidden"),
                    "fail", {"rule": rule, "m": len(S)}))
    S1 = X.subset_rule(lay, "blk", frac=0.25)[:1]
    if S1:
        out.append((X.pkey71(("dropm", S1, "hidden")), ("dropm", S1, "hidden"),
                    "fail", {"rule": "one", "m": 1}))
    return out


# ---------------------------------------------------------------- 外部强基线
def pick_energy(k, meanE):
    return sorted(np.argsort(-np.asarray(meanE))[:k].tolist())


def pick_grid(k):
    s = int(np.ceil(np.sqrt(k)))
    rows = [int(round(x)) for x in np.linspace(1.5, NR - 2.5, max(1, int(np.ceil(k / s))))]
    cols = [int(round(x)) for x in np.linspace(0.5, NC - 1.5, s)]
    out = []
    for i in rows:
        for j in cols:
            out.append(int(i) * NC + int(j))
            if len(out) == k:
                return sorted(out)
    return sorted(out[:k])


def pick_fps(k):
    pts = np.array([[i, j] for i in range(NR) for j in range(NC)], float)
    sel = [int(np.argmin(((pts - np.array([NR / 2 - .5, NC / 2 - .5])) ** 2).sum(1)))]
    d = ((pts - pts[sel[0]]) ** 2).sum(1)
    while len(sel) < k:
        i = int(np.argmax(d))
        sel.append(i)
        d = np.minimum(d, ((pts - pts[i]) ** 2).sum(1))
    return sorted(sel)


def pick_rand(k, seed):
    return sorted(np.random.default_rng(seed).permutation(NR * NC)[:k].tolist())


def pick_qr(k, Z):
    """经典传感器选点：列主元 QR（D-optimal 的贪心近似），只用训练侧特征、0 次模型前向。"""
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
    sel, R = [], Z.copy()
    for _ in range(k):
        nrm = (R ** 2).sum(0)
        nrm[sel] = -1
        j = int(np.argmax(nrm))
        sel.append(j)
        u = R[:, j] / (np.linalg.norm(R[:, j]) + 1e-12)
        R = R - np.outer(u, u @ R)
    return sorted(int(j) for j in sel)


def pick_km(k, meanE, seed=3):
    """在各区 [行, 列, log 能量] 上做 k-means，取每簇能量最高的区。"""
    pts = np.array([[divmod(r, NC)[0], divmod(r, NC)[1], np.log1p(meanE[r])]
                    for r in range(NRG)], float)
    pts = (pts - pts.mean(0)) / (pts.std(0) + 1e-9)
    rng = np.random.default_rng(seed)
    cen = pts[rng.choice(NRG, k, replace=False)]
    for _ in range(60):
        lab = np.argmin(((pts[:, None] - cen[None]) ** 2).sum(-1), 1)
        for c in range(k):
            if (lab == c).any():
                cen[c] = pts[lab == c].mean(0)
    out = set()
    for c in range(k):
        mem = np.where(lab == c)[0]
        if len(mem):
            out.add(int(mem[np.argmax(meanE[mem])]))
    while len(out) < k:
        cand = int(np.argmax(np.where(np.isin(np.arange(NRG), list(out)), -1, meanE)))
        out.add(cand)
    return sorted(out)


# ---------------------------------------------------------------- 单端
def fit_model(mats, idx, pos, Y, alpha, aug=0, seed=0, wm=False):
    """拟合岭。`aug>0` 时把训练集复制 aug 份、每份随机丢一半槽（用列均值填补），
    用来模拟"训练时见过缺失"的解码器——JAPI 就是用随机掩码训练的。
    目的：把「顺序反转是因为线性/均值填补」与「因为没训练过缺失」分开。
    """
    Xf, _ = feat(mats, idx, pos, wm)
    Ytr = Y[idx]
    if aug:
        rng = np.random.default_rng(seed)
        k = len(pos)
        m = max(1, k // 2)
        q = Xf.shape[1] // k
        colmu = Xf.mean(0)
        Xs, Ys = [Xf], [Ytr]
        for _ in range(aug):
            Z = Xf.copy()
            for i in range(len(Z)):
                js = rng.choice(k, m, replace=False)      # 同一批槽：值置为训练均值
                for s in js:
                    Z[i, s * q:s * q + q] = colmu[s * q:s * q + q]
                    if wm:
                        Z[i, s * q + q - 1] = 0.0         # 指示位置 0
            Xs.append(Z)
            Ys.append(Ytr)
        Xf, Ytr = np.vstack(Xs), np.vstack(Ys)
    return Ridge(alpha).fit(Xf, Ytr)


def side_errors(model, mats, idx, sid, pos_sets, Y, V, wm=False):
    """给定已拟合的岭，返回 {cond: {受试者号: 该受试者均值}}。

    缺失槽用**训练侧均值**填补（标准化前的 mu 即训练均值），模型参数不动。
    返回字典而非数组：4 个内层组受试者数不同（21/20/20/20），数组无法直接堆叠。
    """
    out = {}
    for name, pos in pos_sets:
        Xf, miss = feat(mats, idx, pos, wm)
        if miss.any():
            Xf[:, miss] = model.mu[miss]
            if wm:                                    # 指示位必须是 0（不是均值）
                q = Xf.shape[1] // len(pos)
                for s, r in enumerate(pos):
                    if r is None:
                        Xf[:, s * q + q - 1] = 0.0
        fe = per_frame_err(model.predict(Xf), Y[idx], V[idx])
        d = {}
        for s in np.unique(sid[idx]):
            m = sid[idx] == s
            if m.any():
                d[int(s)] = float(np.nanmean(fe[m]))
        out[name] = d
    return out


def run_fold(F, ks, ds, mats, Y, V, verbose=True, limit=0, aug=0, wm=False):
    import r69_lib as K
    tr, te = ds.folds(5, 0)[F]
    meanE = X70.SP.region_energy(ds.P[tr]).mean(0)
    inner = K.inner_groups(ds, F)
    res = {"fold": F, "k": {}}
    for k in ks:
        E = jl(os.path.join(DEST, "E69_f%d.json" % F))
        pool = [list(map(int, c["layout"])) for c in E["k"]["k%d" % k]["full"]]
        cand = [("pool%d" % i, lay) for i, lay in enumerate(pool)]
        Zall, _ = feat(mats, tr, list(range(NRG)))
        nf = mats.shape[2]
        qcol = pick_qr(k, Zall)                       # 列主元可能落在同区的不同统计量上
        qreg = []
        for j in qcol:                               # 列号 -> 区号，去重保序
            r = j // nf
            if r not in qreg:
                qreg.append(r)
        for r in np.argsort(-np.asarray(meanE)):      # 不足 k 个时按能量补齐
            if len(qreg) >= k:
                break
            r = int(r)
            if r not in qreg:
                qreg.append(r)
        ext = {"energy": pick_energy(k, meanE), "grid": pick_grid(k),
               "fps": pick_fps(k), "rand": pick_rand(k, 71 + F),
               "qr": sorted(qreg[:k]), "kmeans": pick_km(k, meanE)}
        cand += [(nm, sorted(lay)) for nm, lay in ext.items()]
        seen, uniq = set(), []
        for nm, lay in cand:
            key = tuple(sorted(lay))
            if key in seen:
                continue
            seen.add(key)
            uniq.append((nm, lay))
        if limit:
            uniq = uniq[:limit]
        if verbose:
            print("  [f%d k=%d] 池 %d + 外部 %d → 去重 %d（limit=%d）"
                  % (F, k, len(pool), len(ext), len(uniq), limit), flush=True)

        rows, t0 = [], time.time()
        for nm, lay in uniq:
            conds = conditions(lay)
            pos_sets = [(c[0], slots(lay, c[1])) for c in conds]
            a = cv_alpha(mats, tr, ds.sid[tr], slots(lay, None), Y)
            model = fit_model(mats, tr, slots(lay, None), Y, a, aug=aug, seed=17 + F, wm=wm)
            T = side_errors(model, mats, te, ds.sid, pos_sets, Y, V, wm)
            D = {}
            for itr, ite in inner:
                r2 = fit_model(mats, itr, slots(lay, None), Y, a, aug=aug, seed=31 + F, wm=wm)
                for cname, dd in side_errors(r2, mats, ite, ds.sid, pos_sets, Y, V, wm).items():
                    D.setdefault(cname, {}).update(dd)
            rows.append({
                "name": nm, "layout": lay, "alpha": a,
                "D": {c: {str(s): round(v, 5) for s, v in dd.items()} for c, dd in D.items()},
                "T": {c: {str(s): round(v, 5) for s, v in dd.items()} for c, dd in T.items()},
                "T_mean": {c: float(np.mean(list(dd.values()))) for c, dd in T.items()},
                "D_mean": {c: float(np.mean(list(dd.values()))) for c, dd in D.items()},
                "group": {c[0]: c[2] for c in conds},
                "rule": {c[0]: c[3].get("rule") for c in conds},
                "dir": {c[0]: c[3].get("dir") for c in conds}})
        res["k"]["k%d" % k] = {"rows": rows, "n_cand": len(uniq),
                               "externals": {nm: sorted(lay) for nm, lay in ext.items()}}
        if verbose:
            print("      %.0fs  alpha 中位 %.3g  nom(T) 中位 %.2f px"
                  % (time.time() - t0,
                     float(np.median([r["alpha"] for r in rows])),
                     float(np.median([r["T_mean"]["nom"] for r in rows]))), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--ks", default="4,8,12")
    ap.add_argument("--feats", default="mean", choices=("mean", "rich", "pool"))
    ap.add_argument("--limit", type=int, default=0, help="冒烟用：每折只跑前 N 个候选")
    ap.add_argument("--aug", type=int, default=0, help="训练期随机丢槽增广的份数（0=不增广）")
    ap.add_argument("--mask", action="store_true", help="每槽加读数指示位（需配合 --aug>0）")
    a = ap.parse_args()

    import r56_lib as L
    t0 = time.time()
    ds = L.Data()
    mats = feature_tensor(ds.xn, a.feats)
    Y = ds.J.reshape(len(ds.J), NJ * 2).astype(np.float64) / DIAG
    V = ds.V
    folds = [int(x) for x in a.folds.split(",")]
    ks = [int(x) for x in a.ks.split(",")]
    name = "XDEC72_%s%s%s.json" % (a.feats, "_aug%d" % a.aug if a.aug else "",
                                   "_mask" if a.mask else "")

    out = {"folds": folds, "ks": ks, "feats": a.feats, "alpha_grid": list(ALPHAS),
           "decoder": "ridge on k region stats (closed form); subject-wise alpha CV; "
                      "missing slots imputed with train mean",
           "n_feat_per_region": int(mats.shape[2]), "aug": a.aug, "mask": bool(a.mask),
           "fold": {}}
    for F in folds:
        out["fold"][str(F)] = run_fold(F, ks, ds, mats, Y, V, limit=a.limit, aug=a.aug,
                                        wm=a.mask)
        jd(os.path.join(DEST, name), out)          # 逐折落盘
    print("\nsaved %s  %.0fs" % (name, time.time() - t0))


if __name__ == "__main__":
    main()
