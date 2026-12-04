"""R20：**二维充分性面** R(k, T)——传感器数 × 观测时长的联合最优点。

R19/R20 已把两个轴分开测过：
- 传感器数 k：风险随 k 单调下降（预算扫描）；
- 观测时长 T：记录级先验随 T 上升，实时测量份额随 T 下降（温启动扫描，交叉点在 ~5 s）。

本脚本把两者放到**同一张表**上：固定 k，用前 T 段的读数均值做校准先验，
在同一批评估帧上同时报"仅预热先验"与"逐帧实时"。由此可读出：

- **等风险曲线**：达到同一 `M4a` 需要 (k, T) 的哪些组合 ⇒ 最小传感器预算；
- **可替代性**：多买 1 个传感器 vs 多看 1 s，哪个更便宜；
- **饱和点**：k 或 T 单独增加何时不再有收益（边际 < 1 MDD）。

预注册判据（避免事后挑数）：
- `S1` 若 R(k,T) 在 k 上单调且 T 上单调 ⇒ 面是良态的，可做预算预测；
- `S2` 若存在 (k1<k2, T1<T2) 使 R(k1,T2) ≤ R(k2,T1) ⇒ **存在替代关系**，
  最小预算不是唯一答案，必须报"预算–时延"前沿；
- `S3` 若某方向的边际收益 < 1 MDD 而另一方向仍显著 ⇒ 该方向已饱和。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "p_b"))

import exp_core as EC          # noqa: E402
import protocol as P           # noqa: E402
import r19_a0 as A0            # noqa: E402

NREG = 18
S0_RUN = ROOT / "_runs" / "PB_S0_20261123"
ALPHAS = (1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)
KS = (4, 8, 18, 36)
QS = (0.10, 0.25, 0.50, 1.00)


def ridge_fit(X, Y, alpha):
    Xa = np.hstack([X, np.ones((X.shape[0], 1))])
    G = Xa.T @ Xa
    d = np.arange(G.shape[0]); G[d, d] += alpha
    return np.linalg.solve(G, Xa.T @ Y)


def ridge_pred(W, X):
    return np.hstack([X, np.ones((X.shape[0], 1))]) @ W


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "R20G_GRID.json"))
    a = ap.parse_args()
    t0 = time.time()
    act, region_pos, ns, na = EC.load_geom()
    saved = json.loads((S0_RUN / "folds.json").read_text(encoding="utf-8"))
    G = EC.build_grams(); Gv, Nv = G["G_S0"], G["N_S0"]

    print("[data] 缓存记录…", flush=True)
    X, Rt, OK, NF = {}, {}, {}, {}
    for s in range(ns):
        for j, xa, _ in EC.iter_subject(s, act):
            r = P.region_mass(xa, region_pos)
            tot = r.sum(axis=0)
            X[(s, j)] = np.asarray(np.maximum(xa, 0.0), dtype=np.float64)
            Rt[(s, j)] = r; OK[(s, j)] = tot > 0; NF[(s, j)] = int(xa.shape[1])
    print(f"[data] {time.time()-t0:.0f}s", flush=True)

    # 训练侧热度（决定 k 个选点）
    hh = np.zeros((ns, na, EC.DIM))
    for (s, j) in X:
        hh[s, j] = X[(s, j)].mean(axis=1)

    rows = []
    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        tr = np.array(train)
        Aug = Gv[tr].sum(axis=0)
        chunks = EC.chunks_of(train, 5)
        nfr = [int(Nv[c].sum()) for c in chunks]
        h = hh[train].mean(axis=(0, 1)); h = h / h.max()

        num = np.zeros((na, NREG)); den = np.zeros(na)
        for s in train:
            for j in range(na):
                if (s, j) in Rt:
                    num[j] += Rt[(s, j)][:, OK[(s, j)]].sum(axis=1)
                    den[j] += OK[(s, j)].sum()
        m_act = num / np.maximum(den, 1.0)[:, None]

        for k in KS:
            sel = np.argsort(-h)[:k]
            # 实时臂：B3 自重建（与 R19 同一方程），与 k 无关地复用同一 α 选择
            alpha, _, _ = EC.select_hyper(Aug, np.array([Gv[c].sum(axis=0) for c in chunks]),
                                         sel, nfr, (1e-2, 1e-1, 1.0, 10.0, 100.0),
                                         mode="alpha", penalize_intercept=True)
            Wb = EC.fit_from_gram(Aug, sel, alpha, penalize_intercept=True)
            for q in QS:
                qev = 0.25 if q >= 1.0 else q
                kcut_is_full = q >= 1.0
                Xtr, Ytr, subj_of = [], [], []
                for s in train:
                    for j in range(na):
                        if (s, j) not in X:
                            continue
                        n = NF[(s, j)]
                        kc = n if kcut_is_full else max(1, int(round(q * n)))
                        ke = max(1, int(round(qev * n)))
                        if ke >= n:
                            continue
                        ev = OK[(s, j)].copy(); ev[:ke] = False
                        if not ev.any():
                            continue
                        Xtr.append(X[(s, j)][sel, :kc].mean(axis=1))
                        Ytr.append(Rt[(s, j)][:, ev].mean(axis=1))
                        subj_of.append(s)
                Xtr = np.array(Xtr); Ytr = np.array(Ytr); subj_of = np.array(subj_of)
                best, ba = np.inf, ALPHAS[0]
                for al in ALPHAS:
                    e = 0.0
                    for ch in chunks:
                        m = np.isin(subj_of, ch)
                        if m.sum() < 5 or (~m).sum() < 5:
                            continue
                        W = ridge_fit(Xtr[m], Ytr[m], al)
                        e += float(((ridge_pred(W, Xtr[~m]) - Ytr[~m]) ** 2).sum())
                    if e < best:
                        best, ba = e, al
                W = ridge_fit(Xtr, Ytr, ba)

                Rte, R1, R3, Xte, keys = {}, {}, {}, [], []
                for j in range(na):
                    if (s_star, j) not in X:
                        continue
                    n = NF[(s_star, j)]
                    ke = max(1, int(round(qev * n)))
                    if ke >= n:
                        continue
                    ev = OK[(s_star, j)].copy(); ev[:ke] = False
                    if not ev.any():
                        continue
                    Rte[j] = Rt[(s_star, j)][:, ev]
                    R1[j] = np.repeat(m_act[j][:, None], int(ev.sum()), 1)
                    R3[j] = P.region_mass(
                        EC.predict(Wb, sel, X[(s_star, j)][:, ev]), region_pos)
                    kc = n if kcut_is_full else max(1, int(round(q * n)))
                    Xte.append(X[(s_star, j)][sel, :kc].mean(axis=1))
                    keys.append(j)
                if not keys:
                    continue
                Pw = np.maximum(ridge_pred(W, np.array(Xte)), 0.0)
                Rw = {j: np.repeat(Pw[ii][:, None], Rte[j].shape[1], 1)
                      for ii, j in enumerate(keys)}
                rows.append({"subject": s_star, "k": k, "q": q,
                             "W": float(A0.m4a_of(Rte, Rw)["M4a"]),
                             "B3k": float(A0.m4a_of(Rte, R3)["M4a"]),
                             "B1": float(A0.m4a_of(Rte, R1)["M4a"]),
                             "alpha": alpha, "alpha_rec": ba})
        print(f"[fold {s_star:2d}] " + " ".join(
            f"k{r['k']}q{int(r['q']*100)}:W={r['W']:.3f}/B3={r['B3k']:.3f}"
            for r in rows[-len(KS) * len(QS):][::4]) + f"  {time.time()-t0:.0f}s", flush=True)

    cell = {}
    for k in KS:
        for q in QS:
            sub = [r for r in rows if r["k"] == k and r["q"] == q]
            cell[f"k{k}|q{int(q*100)}"] = {f: float(np.mean([s[f] for s in sub]))
                                           for f in ("W", "B3k", "B1")}
    out = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
           "authorization": "G20-2 (2D sufficiency surface)",
           "config": {"ks": KS, "qs": QS, "cv": f"LOSO {ns}",
                      "note": "qFull 用全记录均值，仅作泄漏上界；其余 q 为因果预热"},
           "cell": cell, "rows": rows, "elapsed_s": round(time.time() - t0, 1)}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {time.time()-t0:.0f}s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
