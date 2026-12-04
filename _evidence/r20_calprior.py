"""R20 / 可部署对照：**因果温启动先验** vs 实时测量（LOSO 22 折）。

动机：S4 的错位臂是单帧线性映射，无法利用"这条记录的握力水平"这类**记录级**统计量，
所以 `S4 ≈ B0` 只证明"单帧映射从错位数据提不出信息"。

本脚本给记录级先验一个**公平且可部署**的形式：只用记录**前 q 段**的读数均值预测
**后 (1−q) 段**的逐帧区质量。这是真实系统能做的事（抓握后先测一小段再给反馈），
而不是用整条记录的均值（那是泄漏）。

四档：
- `W_q`（q=0.10/0.25/0.50）：训练侧用**同样的前缀长度**，避免训练/测试噪声水平错配；
- `W_qFull`：用整条记录均值（**含被预测帧** ⇒ 泄漏，只用于量化"泄漏能虚增多少"）；
- `B1/B3`：在同一批评估帧上重算，保证帧集一致。

判定量（正号 = 前者更好，即后者误差更大）：
- `warmup_gain = M4a(B1) − M4a(W_q)`        一次短暂预热相对活动标签值多少
- `realtime_gain = M4a(W_q) − M4a(B3)`      在"已有预热先验"之上，逐帧测量还值多少
- `leak = M4a(W_q25) − M4a(W_qFull)`         泄漏虚增量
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
ALPHAS = (1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
QS = (0.10, 0.25, 0.50)


def ridge_fit(X, Y, alpha):
    Xa = np.hstack([X, np.ones((X.shape[0], 1))])
    G = Xa.T @ Xa
    d = np.arange(G.shape[0]); G[d, d] += alpha
    return np.linalg.solve(G, Xa.T @ Y)


def ridge_pred(W, X):
    return np.hstack([X, np.ones((X.shape[0], 1))]) @ W


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "R20C_CALPRIOR.json"))
    a = ap.parse_args()
    t0 = time.time()
    act, region_pos, ns, na = EC.load_geom()
    saved = json.loads((S0_RUN / "folds.json").read_text(encoding="utf-8"))
    G = EC.build_grams(); Gv, Nv = G["G_S0"], G["N_S0"]

    print("[data] 逐记录缓存…", flush=True)
    X, Rt, OK, NF = {}, {}, {}, {}
    for s in range(ns):
        for j, xa, _ in EC.iter_subject(s, act):
            r = P.region_mass(xa, region_pos)
            tot = r.sum(axis=0); ok = tot > 0
            X[(s, j)] = np.asarray(np.maximum(xa, 0.0), dtype=np.float64)
            Rt[(s, j)] = r; OK[(s, j)] = ok; NF[(s, j)] = int(xa.shape[1])
    print(f"[data] {time.time()-t0:.0f}s  recs={len(X)}", flush=True)

    per_subject = []
    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        tr = np.array(train)
        Aug = Gv[tr].sum(axis=0)
        chunks = EC.chunks_of(train, 5)
        nfr = [int(Nv[c].sum()) for c in chunks]

        num = np.zeros((na, NREG)); den = np.zeros(na)
        for s in train:
            for j in range(na):
                if (s, j) in Rt:
                    num[j] += Rt[(s, j)][:, OK[(s, j)]].sum(axis=1)
                    den[j] += OK[(s, j)].sum()
        m_act = num / np.maximum(den, 1.0)[:, None]

        sel = np.asarray(saved[s_star]["layouts"]["region1"], dtype=int)
        alpha3, _, _ = EC.select_hyper(Aug, np.array([Gv[c].sum(axis=0) for c in chunks]),
                                      sel, nfr, (1e-2, 1e-1, 1.0, 10.0, 100.0),
                                      mode="alpha", penalize_intercept=True)
        Wb = EC.fit_from_gram(Aug, sel, alpha3, penalize_intercept=True)

        row = {"subject": s_star, "alpha_B3": alpha3}
        # (特征前缀比例, 评估起点比例)：qFull 用全记录均值但只在 q25 的评估帧上打分，
        # 这样"泄漏"是在**同一批帧**上测得的，不会把帧集差异混进来
        for q, qev in [(q, q) for q in QS] + [(1.0, 0.25)]:
            Xtr, Ytr, subj_of = [], [], []
            for s in train:
                for j in range(na):
                    if (s, j) not in X:
                        continue
                    n = NF[(s, j)]
                    kcut = n if q >= 1.0 else max(1, int(round(q * n)))
                    kev = max(1, int(round(qev * n)))
                    if kev >= n:
                        continue
                    ev = OK[(s, j)].copy(); ev[:kev] = False
                    if not ev.any():
                        continue
                    Xtr.append(X[(s, j)][:, :kcut].mean(axis=1))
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

            Rt_ev, Rt1, Rh3, Xte, keys = {}, {}, {}, [], []
            for j in range(na):
                if (s_star, j) not in X:
                    continue
                n = NF[(s_star, j)]
                kcut = n if q >= 1.0 else max(1, int(round(q * n)))
                kev = max(1, int(round(qev * n)))
                if kev >= n:
                    continue
                ev = OK[(s_star, j)].copy(); ev[:kev] = False
                if not ev.any():
                    continue
                Rt_ev[j] = Rt[(s_star, j)][:, ev]
                Rt1[j] = np.repeat(m_act[j][:, None], int(ev.sum()), 1)
                Rh3[j] = P.region_mass(EC.predict(Wb, sel, X[(s_star, j)][:, ev]), region_pos)
                Xte.append(X[(s_star, j)][:, :kcut].mean(axis=1))
                keys.append(j)
            if not keys:
                continue
            Pw = np.maximum(ridge_pred(W, np.array(Xte)), 0.0)
            Rhw = {j: np.repeat(Pw[ii][:, None], Rt_ev[j].shape[1], 1)
                   for ii, j in enumerate(keys)}
            tag = f"q{int(q*100)}" if q < 1 else "qFull"
            row[f"B1|{tag}"] = float(A0.m4a_of(Rt_ev, Rt1)["M4a"])
            row[f"B3|{tag}"] = float(A0.m4a_of(Rt_ev, Rh3)["M4a"])
            row[f"W|{tag}"] = float(A0.m4a_of(Rt_ev, Rhw)["M4a"])
            row[f"alpha|{tag}"] = ba
            if q == 0.25:
                row["n_eval_frames"] = int(sum(v.shape[1] for v in Rt_ev.values()))

        per_subject.append(row)
        print(f"[fold {s_star:2d}] "
              + "  ".join(f"{t}: B1={row[f'B1|{t}']:.4f} B3={row[f'B3|{t}']:.4f} "
                          f"W={row[f'W|{t}']:.4f}" for t in ("q10", "q25", "q50"))
              + f"  {time.time()-t0:.0f}s", flush=True)

    keys = [k for k in per_subject[0] if not k.startswith("alpha") and k != "subject"]
    summ = {}
    for k in keys:
        v = np.array([r[k] for r in per_subject if k in r], float)
        v = v[np.isfinite(v)]
        if v.size:
            summ[k] = {"mean": float(v.mean()),
                       "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0, "n": int(v.size)}

    def dd(p, q_):
        v = np.array([r[p] - r[q_] for r in per_subject if p in r and q_ in r], float)
        return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                "n_pos": int((v > 0).sum()), "n": int(v.size)}

    deltas = {}
    for t in ("q10", "q25", "q50", "qFull"):
        deltas[f"warmup_gain|{t}"] = dd(f"B1|{t}", f"W|{t}")
        deltas[f"realtime_gain|{t}"] = dd(f"W|{t}", f"B3|{t}")

    out = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
           "authorization": "G19-1 companion (causal warm-up prior)",
           "config": {"cv": f"LOSO {ns}", "qs": list(QS), "alpha_grid": ALPHAS,
                      "note": "qFull 用整条记录均值（含被预测帧）⇒ 泄漏上界，仅用于量化虚增"},
           "table": summ, "deltas": deltas, "per_subject": per_subject,
           "elapsed_s": round(time.time() - t0, 1)}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {time.time()-t0:.0f}s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
