"""R17-A：接触歧义的经验扫描（纯描述统计，零拟合、零 Run、零新数据）。

**功能接触歧义 (functional contact ambiguity)**
  给定布局 S（|S|=18）、噪声半径 ε，两个接触 x, x' 是 (ε,δ)-歧义的，若
      ||P_S x − P_S x'||₂ ≤ 2ε    且    ||F(x) − F(x')||₁ ≥ δ
  其中 F = 18 区份额（协议冻结定义，尺度不变：F(λx)=F(x)）。

**为什么半径取 2ε**：观测带噪 y = P_S x + n, ||n||≤ε。若两点的投影相距 ≤ 2ε，
它们的噪声球相交 ⇒ **任何**解码器在其中一个上的误差必 ≥ δ/2。这是 Le Cam 两点法
在"功能泛函 + 线性观测算子"上的直接实例，结论对解码器与分布都无假设。

**为什么不用最坏情况**：k=18/361 时 max_{pairs} d_F = 2（单纯形直径），
½·max = 1.0 ⇒ 最坏情况界对四个臂**全部饱和、完全空洞**（本轮实测确认）。
有信息量的是**分位数形式**：p(δ) = P[d_y ≤ 2ε 且 d_F ≥ δ] ⇒ P[err ≥ δ/2] ≥ p(δ)。
本脚本测的就是这条 p(δ) 曲线。

量纲：
  d_y 是 18 维 L2，单位 kPa（**先按 protocol 的规则把负值截断为 0**）；
  ε = 5.0 kPa 视为"18 通道整体噪声半径"（≈ 每通道 1.2 kPa）；
  d_F 是份额 L1，范围 [0,2]，跨受试者/活动可比。
  盲判据 f = 3.0 kPa L2：低于此认为"该布局在此帧上什么也没看到"。

只做：逐帧真值 F（无参数）、成对距离（无参数）、计数与分位数（无参数）。
没有任何解码器被拟合。布局来自**训练折**，held-out 受试者从未参与选点。

输出 `_evidence/R17A_AMBIGUITY.json`。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "p_b"))
import protocol as P  # noqa: E402
import exp_core as EC  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NFOLD, N_PER_ACT = 22, 60
EPS_NOISE = 5.0          # kPa, L2 over 18 channels
BLIND_FLOOR = 3.0        # kPa, L2 over 18 channels
MIN_TOTAL = 20.0         # kPa, 帧总压力下限（布局无关的"确有接触"条件）
DELTAS = [0.2, 0.4, 0.6, 0.8, 1.0]
ARMS = ["region1", "freq", "freq_matched", "dopt"]


def load_layouts():
    s0 = json.load(open(ROOT / "_runs/PB_S0_20261123/folds.json", encoding="utf-8"))
    e1 = json.load(open(ROOT / "_runs/EXP_E1_DOPT_20261124/folds.json", encoding="utf-8"))
    out = []
    for a, b in zip(s0, e1):
        assert a["held_out"] == b["held_out"]
        lay = {k: np.asarray(a["layouts"][k], dtype=int) for k in ARMS[:3]}
        lay["dopt"] = np.asarray(b["layouts"]["dopt"], dtype=int)
        out.append({"held_out": int(a["held_out"]), "layout": lay})
    assert len(out) == NFOLD
    return out


def subject_frames(s, region_pos):
    """(X (361,T) 非负, F (18,T), act (T,))。等间隔抽样，零质量/弱接触帧剔除。"""
    act = EC.load_geom()[0]      # 修正：原始 725 行中只有 361 行有效且**非连续**
    Xs, Fs, As = [], [], []
    for j, xa, keep in EC.iter_subject(s, act):
        x = np.maximum(xa[:, keep], 0.0).astype(np.float64)   # 与 protocol.region_mass 一致
        if x.shape[1] == 0:
            continue
        tot = x.sum(axis=0)
        cs = P.region_shares(x, region_pos)
        ok = np.all(np.isfinite(cs), axis=0) & (tot >= MIN_TOTAL)
        if ok.sum() < 5:
            continue
        x, cs = x[:, ok], cs[:, ok]
        idx = np.unique(np.linspace(0, x.shape[1] - 1, min(N_PER_ACT, x.shape[1])).astype(int))
        Xs.append(x[:, idx]); Fs.append(cs[:, idx])
        As.append(np.full(idx.size, j, dtype=int))
    return np.concatenate(Xs, 1), np.concatenate(Fs, 1), np.concatenate(As)


def cross_pairs(A):
    iu, ju = np.triu_indices(A.size, k=1)
    m = A[iu] != A[ju]                    # 跨活动 ⇒ 时间远离
    return iu[m], ju[m]


def d_l2(Y, iu, ju, chunk=200_000):
    out = np.empty(iu.size)
    for a in range(0, iu.size, chunk):
        b = min(a + chunk, iu.size)
        d = Y[:, iu[a:b]] - Y[:, ju[a:b]]
        out[a:b] = np.sqrt((d * d).sum(axis=0))
    return out


def main():
    _, region_pos, ns, _ = EC.load_geom()
    assert ns == NFOLD and len(region_pos) == 18
    folds = load_layouts()

    arms_rows = {a: [] for a in ARMS}
    a2_rows = []
    cache = {}

    for s in range(ns):
        X, F, A = subject_frames(s, region_pos)
        iu, ju = cross_pairs(A)
        dF = np.abs(F[:, iu] - F[:, ju]).sum(axis=0)
        ny_i = np.sqrt((X[:, iu] ** 2).sum(axis=0))
        ny_j = np.sqrt((X[:, ju] ** 2).sum(axis=0))
        cache[s] = (X, F, A, iu, ju, dF)

        for a in ARMS:
            sel = folds[s]["layout"][a]
            Y = X[sel, :]
            dY = d_l2(Y, iu, ju)
            b_i = np.sqrt((Y[:, iu] ** 2).sum(axis=0))
            b_j = np.sqrt((Y[:, ju] ** 2).sum(axis=0))
            blind = (b_i < BLIND_FLOOR) | (b_j < BLIND_FLOOR)
            amb = (dY <= 2 * EPS_NOISE) & (~blind)
            row = {
                "subject": s, "n_pairs": int(iu.size),
                "blind_rate": float(blind.mean()),
                "amb_rate": float(amb.mean()),
                "amb_mean_dF": float(dF[amb].mean()) if amb.any() else 0.0,
                "invisible_share": float(dF[(dY <= 2 * EPS_NOISE)].sum() / dF.sum()),
                "p_delta": {str(d): float(((~blind) & (dY <= 2 * EPS_NOISE) & (dF >= d)).mean())
                            for d in DELTAS},
                "p_delta_blind_incl": {str(d): float(((dY <= 2 * EPS_NOISE) & (dF >= d)).mean())
                                       for d in DELTAS},
                "worst_case_bound": float(0.5 * dF[dY <= 2 * EPS_NOISE].max())
                if (dY <= 2 * EPS_NOISE).any() else 0.0,
            }
            arms_rows[a].append(row)
        print(f"  s{s:02d}: T={A.size} pairs={iu.size}", flush=True)

    out = {
        "meta": {
            "script": "_evidence/r17a_ambiguity_scan.py",
            "kind": "DESCRIPTIVE_ONLY_NO_FIT_NO_RUN",
            "eps_noise_kpa": EPS_NOISE, "radius_used_kpa": 2 * EPS_NOISE,
            "blind_floor_kpa": BLIND_FLOOR, "min_total_kpa": MIN_TOTAL,
            "frames_per_subject": "21 activities x <=60 evenly spaced informative frames",
            "pair_population": "cross-activity only (time-far by construction); both frames >= MIN_TOTAL",
            "layout_source": "training-fold layouts; held-out subject never used for selection",
            "dF_definition": "L1 between 18-dim region shares, [0,2], scale invariant",
            "p_delta_meaning": "P over frame pairs of (d_y<=2eps and dF>=delta) => any decoder errs >= delta/2",
        },
        "arms": arms_rows,
        "a2": {},
        "a4": {},
    }

    # ---------------- A1 汇总 ----------------
    summ = {}
    for a in ARMS:
        R = arms_rows[a]
        summ[a] = {
            "blind_rate": float(np.mean([r["blind_rate"] for r in R])),
            "amb_rate": float(np.mean([r["amb_rate"] for r in R])),
            "amb_mean_dF": float(np.mean([r["amb_mean_dF"] for r in R])),
            "invisible_share": float(np.mean([r["invisible_share"] for r in R])),
            "worst_case_bound": float(np.mean([r["worst_case_bound"] for r in R])),
            "p_delta": {str(d): float(np.mean([r["p_delta"][str(d)] for r in R])) for d in DELTAS},
            "p_delta_blind_incl": {str(d): float(np.mean([r["p_delta_blind_incl"][str(d)] for r in R]))
                                   for d in DELTAS},
        }
    out["a1_summary"] = summ

    # ---------------- A2 节点价值 ----------------
    for s in range(ns):
        X, F, A, iu, ju, dF = cache[s]
        sel_f = folds[s]["layout"]["freq"]
        Y = X[sel_f, :]
        dY = d_l2(Y, iu, ju)
        b_i = np.sqrt((Y[:, iu] ** 2).sum(axis=0))
        b_j = np.sqrt((Y[:, ju] ** 2).sum(axis=0))
        blind = (b_i < BLIND_FLOOR) | (b_j < BLIND_FLOOR)
        m = (~blind) & (dY <= 2 * EPS_NOISE) & (dF >= 0.4)
        if m.sum() < 30:
            continue
        ii, jj, w = iu[m], ju[m], dF[m]
        o = np.argsort(-w)[: min(2000, w.size)]
        ii, jj, w = ii[o], jj[o], w[o]
        w = w / w.sum()
        # 节点压力份额（组合量，尺度不变）
        share = X.sum(axis=1) / X.sum()
        # 相对间隔 ≥ 20% 记为该对"被分开"
        sc = X[:, ii].sum(0) + X[:, jj].sum(0) + 1e-9
        D = np.abs(X[:, ii] - X[:, jj]) / sc[None, :]
        val = (D >= 0.20) @ w
        rho = float(spearmanr(share, val).statistic)
        top = np.argsort(-val)[:20]
        seld = set(folds[s]["layout"]["dopt"].tolist())
        self_ = set(sel_f.tolist())
        a2_rows.append({
            "subject": s, "n_pairs": int(w.size), "rho_share_vs_value": rho,
            "share_median": float(np.median(share)),
            "share_of_top20": float(np.mean(share[top])),
            "ratio_top20_vs_median": float(np.mean(share[top]) / (np.median(share) + 1e-12)),
            "top20_share_rank_median": float(np.median([int((share > share[p]).sum()) + 1 for p in top])),
            "dopt_in_top20": int(sum(1 for p in top if p in seld)),
            "freq_in_top20": int(sum(1 for p in top if p in self_)),
            "top20": [int(p) for p in top],
            "top20_val": [float(val[p]) for p in top],
            "dopt_excluded_high_value": int(sum(1 for p in top if p not in seld and val[p] > 0)),
        })

    out["a2"] = {
        "rows": a2_rows,
        "summary": {
            "rho_mean": float(np.mean([r["rho_share_vs_value"] for r in a2_rows])),
            "rho_neg_frac": float(np.mean([r["rho_share_vs_value"] < 0 for r in a2_rows])),
            "ratio_top20_vs_median_mean": float(np.mean([r["ratio_top20_vs_median"] for r in a2_rows])),
            "top20_share_rank_median_mean": float(np.mean([r["top20_share_rank_median"] for r in a2_rows])),
            "dopt_in_top20_mean": float(np.mean([r["dopt_in_top20"] for r in a2_rows])),
            "freq_in_top20_mean": float(np.mean([r["freq_in_top20"] for r in a2_rows])),
            "n": len(a2_rows),
        },
    }

    # ---------------- A4 与既有指标的关系 ----------------
    pj = {}
    for run, tag in [("PB_S0_20261123", "S0"), ("EXP_E1_DOPT_20261124", "E1")]:
        d = json.load(open(ROOT / f"_runs/{run}/per_subject.json", encoding="utf-8"))
        for si, rec in enumerate(d):
            for a, ag in rec["aggregate"].items():
                pj[(tag, si, a)] = {"M4a": float(ag["M4a"]), "M1": float(ag["M1"])}
    rel = []
    for si in range(ns):
        for a in ARMS:
            k = ("E1" if a == "dopt" else "S0", si, a)
            if k not in pj:
                continue
            r = arms_rows[a][si] if len(arms_rows[a]) > si else None
            if r is None:
                continue
            rel.append({"subject": si, "arm": a, "M4a": pj[k]["M4a"], "M1": pj[k]["M1"],
                        "blind_rate": r["blind_rate"], "amb_rate": r["amb_rate"],
                        "invisible_share": r["invisible_share"],
                        "p04": r["p_delta"]["0.4"], "p06": r["p_delta"]["0.6"]})
    out["a4"] = {"rows": rel}
    if rel:
        m4 = np.array([r["M4a"] for r in rel]); m1 = np.array([r["M1"] for r in rel])
        corr = {}
        for key in ["blind_rate", "amb_rate", "invisible_share", "p04", "p06"]:
            v = np.array([r[key] for r in rel])
            corr[key] = {"vs_M4a": float(spearmanr(v, m4).statistic),
                         "vs_M1": float(spearmanr(v, m1).statistic), "n": int(v.size)}
        corr["M1_vs_M4a"] = {"rho": float(spearmanr(m1, m4).statistic), "n": int(m1.size)}
        within = []
        for si in range(ns):
            rs = [r for r in rel if r["subject"] == si]
            if len(rs) < 3:
                continue
            within.append(float(spearmanr([r["p04"] for r in rs], [r["M4a"] for r in rs]).statistic))
        corr["within_subject_rank_p04"] = {
            "mean": float(np.mean(within)), "n": len(within),
            "positive": int(sum(1 for x in within if x > 0)),
        }
        out["a4"]["corr"] = corr

    dst = ROOT / "_evidence/R17A_AMBIGUITY.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=_d), encoding="utf-8")
    print(f"\n写出 {dst}\n")

    print("== A1 ==")
    print(f"{'arm':14s} {'blind':>7s} {'amb':>7s} {'inv_share':>9s} {'p(0.4)':>8s} {'p(0.6)':>8s}")
    for a in ARMS:
        v = summ[a]
        print(f"{a:14s} {v['blind_rate']:7.4f} {v['amb_rate']:7.4f} {v['invisible_share']:9.4f} "
              f"{v['p_delta']['0.4']:8.4f} {v['p_delta']['0.6']:8.4f}")
    print("\n== A2 ==")
    print(json.dumps(out["a2"]["summary"], ensure_ascii=False))
    print("\n== A4 ==")
    print(json.dumps(out["a4"].get("corr", {}), ensure_ascii=False, indent=1))


def _d(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(type(o))


if __name__ == "__main__":
    main()
