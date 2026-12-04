"""R14-B：跨受试者尾部风险、排序稳定性、冗余度 —— 全部来自**已落盘结果**与训练侧 Gram。

不做新拟合、不评价新臂。三件事：
  1. 每条臂的**跨受试者风险剖面**：22 个受试者的 M4a 分布、最差 10%（k=3 人）的均值、
     以及"同一批受试者是否在每条臂上都差"（Spearman 相关 + 最差集合重合）。
     这决定"跨受试者鲁棒布局"能拿到多少可分配方差：若受试者难度主导、且与布局无关，
     那么布局层面的鲁棒优化只能改善很小一块。
  2. **冗余度**：由训练侧 Gram 精确恢复 361 个 sensel 的相关矩阵，报告每条布局内
     18 个节点的平均 |r|、最大 |r|、|r|>0.9 的对数、以及参与率（有效独立传感器数）。
     这直接量化"信息冗余"是否是一个可建模的自由度。
  3. **选点准则的跨受试者一致性**：把 D-最优集分别用"单个训练受试者的 Gram"与
     "全部训练受试者的 Gram"算出，看重叠多少。若很低，说明不同受试者对该选什么的
     意见不一致——这才是 minimax/鲁棒选点有空间的**前提**。
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p_b"))
import protocol as P          # noqa: E402
import exp_core as EC         # noqa: E402

RUNS = {
    "S0": ROOT / "_runs" / "PB_S0_20261123",
    "E2": ROOT / "_runs" / "EXP_E2_S3_20261124",
    "E1": ROOT / "_runs" / "EXP_E1_DOPT_20261124",
    "E3": ROOT / "_runs" / "EXP_E3_RHO_20261124",
}


def per_subject_matrix(run: Path, arms) -> dict:
    d = json.loads((run / "per_subject.json").read_text(encoding="utf-8"))
    return {a: np.array([r["aggregate"][a]["M4a"] for r in d], dtype=float) for a in arms}


def cvar_over_subjects(x: np.ndarray) -> float:
    """把受试者当作评价单元时的尾部风险：最差 k=ceil(n/10) 个受试者的均值。"""
    return P.cvar_tail(np.asarray(x, dtype=float), min_n=2)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> int:
    act, region_pos, ns, na = EC.load_geom()
    out = {"sources": {k: str(v.relative_to(ROOT)) for k, v in RUNS.items()}}

    # ---------------- 1. 跨受试者风险剖面 ----------------
    arms4 = ["region1", "freq", "freq_matched", "dopt"]
    M = per_subject_matrix(RUNS["E1"], arms4)          # S0 数据、四臂，同一 Run 内可直接比
    prof = {}
    for a in arms4:
        x = M[a]
        prof[a] = {
            "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
            "min": float(x.min()), "max": float(x.max()),
            "median": float(np.median(x)),
            "p90": float(np.quantile(x, 0.9)),
            "cvar10_over_subjects": cvar_over_subjects(x),
            "worst_subjects": [int(i) for i in np.argsort(-x)[:3]],
            "best_subjects": [int(i) for i in np.argsort(x)[:3]],
            "range_over_mean": float((x.max() - x.min()) / x.mean()),
        }
    base = M["freq"]
    prof["_sd_vs_effect"] = {
        "between_subject_sd_freq": float(base.std(ddof=1)),
        "max_abs_arm_gap": float(max(abs(M[a].mean() - base.mean()) for a in arms4)),
        "ratio_sd_to_gap": float(base.std(ddof=1) / max(
            abs(M["freq_matched"].mean() - base.mean()), 1e-12)),
        "note": "跨受试者离散度 >> 臂间差距 ⇒ 个别受试者的绝对水平不可由布局解释；"
                "配对比较仍有效（同一受试者内消掉了难度）。",
    }
    out["risk_profile"] = prof

    # ---------------- 2. 排序稳定性 ----------------
    pairs = {}
    for a, b in combinations(arms4, 2):
        d = M[a] - M[b]
        pairs[f"{a}_vs_{b}"] = {
            "spearman_subject_rank": spearman(M[a], M[b]),
            "wins": f"{int((d < 0).sum())}/{d.size}",
            "identical_worst3": len(set(np.argsort(-M[a])[:3]) & set(np.argsort(-M[b])[:3])),
            "delta_sd": float(d.std(ddof=1)),
        }
    out["rank_stability"] = pairs
    worst_freq = set(np.argsort(-M["freq"])[:3])
    out["worst3_union_across_arms"] = sorted(
        set().union(*[set(np.argsort(-M[a])[:3]) for a in arms4]))
    out["worst3_freq"] = sorted(int(i) for i in worst_freq)

    # ---------------- 3. 冗余度（训练侧 Gram → 相关矩阵） ----------------
    G = EC.build_grams()["G_S0"]
    folds = {k: json.loads((RUNS[k] / "folds.json").read_text(encoding="utf-8"))
             for k in ("E1",)}
    red = {a: [] for a in arms4}
    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        Aug = G[train].sum(axis=0)
        N = Aug[EC.DIM, EC.DIM]
        mu = Aug[:EC.DIM, EC.DIM] / N
        C = Aug[:EC.DIM, :EC.DIM] / N - np.outer(mu, mu)
        sd = np.sqrt(np.maximum(np.diag(C), 1e-30))
        R = C / np.outer(sd, sd)
        np.fill_diagonal(R, 0.0)
        for a in arms4:
            sel = np.array(folds["E1"][s_star]["layouts"][a])
            sub = R[np.ix_(sel, sel)]
            iu = np.triu_indices(len(sel), 1)
            v = np.abs(sub[iu])
            Gs = Aug[np.ix_(sel, sel)] - np.outer(Aug[sel, EC.DIM],
                                                  Aug[sel, EC.DIM]) / N
            w = np.linalg.eigvalsh(Gs)
            w = np.maximum(w, 0)
            red[a].append({
                "held_out": s_star,
                "mean_abs_r": float(v.mean()), "max_abs_r": float(v.max()),
                "n_pairs_gt_0.9": int((v > 0.9).sum()), "n_pairs": int(v.size),
                "participation_ratio": float((w.sum() ** 2) / max((w ** 2).sum(), 1e-30)),
                "cond": float(w[-1] / max(w[0], 1e-30)),
            })
    out["redundancy"] = {
        a: {k: float(np.mean([r[k] for r in v])) for k in
            ("mean_abs_r", "max_abs_r", "n_pairs_gt_0.9", "participation_ratio", "cond")}
        for a, v in red.items()}
    out["redundancy"]["_note"] = (
        "相关矩阵由训练侧增广 Gram 精确恢复（Cov = Σxxᵀ/N − μμᵀ），不含任何测试量。"
        "participation_ratio = (Σλ)²/Σλ²，18 为完全独立、1 为完全重复。")

    # ---------------- 4. 选点准则的跨受试者一致性 ----------------
    cons = []
    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        Aug_all = G[train].sum(axis=0)
        d_all = set(EC.greedy_dopt(Aug_all[:EC.DIM, :EC.DIM]).tolist())
        ov = []
        for s in train:
            d_s = EC.greedy_dopt(G[s][:EC.DIM, :EC.DIM])
            ov.append(len(d_all & set(d_s.tolist())))
        cons.append({"held_out": s_star, "overlap_single_subject_mean": float(np.mean(ov)),
                     "overlap_single_subject_min": int(min(ov)),
                     "overlap_single_subject_max": int(max(ov))})
    out["selection_consensus"] = {
        "mean": float(np.mean([c["overlap_single_subject_mean"] for c in cons])),
        "min": int(min(c["overlap_single_subject_min"] for c in cons)),
        "max": int(max(c["overlap_single_subject_max"] for c in cons)),
        "per_fold": cons,
        "note": ("用**单个训练受试者**的 Gram 做 D-最优选点，与用全部训练受试者相差多少。"
                 "低重叠 ⇒ 不同受试者对'哪些节点有信息'意见不一致 ⇒ 跨受试者鲁棒选点有真实空间。"),
    }

    p = ROOT / "_evidence" / "R14B_TAIL_ROBUST.json"
    def _d(o):
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o).__name__)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=_d), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("risk_profile", "rank_stability",
                                          "redundancy", "selection_consensus")
                      if k != "rank_stability"}, ensure_ascii=False, indent=1)[:4000])
    print("\nrank_stability:")
    for k, v in pairs.items():
        print(" ", k, v)
    print("WROTE", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
