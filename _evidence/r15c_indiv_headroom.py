"""R15 C：个体化路线的**先验可测台面**（只读 + 描述统计，不拟合任何模型）。

## 为什么这个数能决定 E7 该不该做

R14 留下一个不可采信的乐观数（29.4 = 每个受试者用自己的布局 + 自己的解码器，
样本内），而 E7 又要花一次真实执行去检验它。在花之前，可以先问一个**只读**问题：

> 全局布局对某个用户到底"错"在哪里？

由 R15B 已知 `err_r ≈ 2.0·w_r`（R²=0.92），即逐区份额误差几乎与**该区接触质量份额**成正比。
而 `freq` 布局让 8/18 个区**零节点**。于是有一个直接可测的量：

    U_s = 受试者 s 的接触质量中，落在"该折布局零覆盖区"的那一部分

`U_s` 大 ⇒ 这个用户的接触集中在全局布局根本不看的地方 ⇒ 他的尾部损失有明确机制，
而不是"这个人就是难"。这一条把 R14B 观察到的受试者级尾部（最差 {13,16,19}）
从现象升级为机制，并且**直接给出 E7 的预期效应量**：

- 若 `U_s` 在 22 人里几乎恒定且很小 ⇒ 个体化收益上限低，E7 大概率得到负结果；
- 若少数人 `U_s` 明显偏高且与 `M4a_s` 相关 ⇒ 个体化有明确的受益人群，E7 值得做。

## 泄漏纪律

布局一律取 `folds.json` 中**该折（不含该受试者）**的落盘布局；
`w_r^(s)` 只用**该受试者自己**的真值统计量（它是被评价对象，用于诊断其损失来源，
不进入任何选点/拟合）。不含任何测试量进入训练侧。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "p_b"))

import protocol as P  # noqa: E402
import exp_core as EC  # noqa: E402

ARMS = ["region1", "freq", "freq_matched", "dopt"]
RUN = ROOT / "_runs" / "EXP_E1_DOPT_20261124"


def _d(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def rank_avg(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a), dtype=float)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank_avg(a) - rank_avg(a).mean(), rank_avg(b) - rank_avg(b).mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def main():
    with open(HERE / "R15B_MISMATCH_LAW.json", encoding="utf-8") as f:
        B = json.load(f)
    W = np.array(B["per_subject_weight"], dtype=float)          # (22,18)
    w_pop = W.mean(axis=0)
    S, n_reg = W.shape

    with open(RUN / "per_subject.json", encoding="utf-8") as f:
        per = json.load(f)
    with open(RUN / "folds.json", encoding="utf-8") as f:
        folds = json.load(f)
    _, region_pos, ns, _ = EC.load_geom()
    assert ns == S

    # ---- 1) 每个受试者的质量剖面与总体剖面差多远 ----
    tv = 0.5 * np.abs(W - w_pop).sum(axis=1)
    rho = np.array([spearman(W[s], w_pop) for s in range(S)])
    top3_pop = set(np.argsort(-w_pop)[:3].tolist())
    top3_sub = [set(np.argsort(-W[s])[:3].tolist()) for s in range(S)]
    jac = np.array([len(top3_pop & t) / len(top3_pop | t) for t in top3_sub])

    # ---- 2) 逐受试者：落在"该折零覆盖区"的接触质量 U_s（布局不含本人） ----
    U = {}
    for a in ARMS:
        u = np.zeros(S)
        for fi, fo in enumerate(folds):
            s = int(fo["held_out"])
            sel = np.array(fo["layouts"][a], dtype=int)
            cnt = P.counts_per_region(sel, region_pos)
            zero = np.where(cnt == 0)[0]
            u[s] = float(W[s][zero].sum()) if len(zero) else 0.0
        U[a] = u

    # ---- 3) U_s 与 M4a_s 的关系（这是"机制 vs 个体难度"的判别） ----
    m4a = {a: np.array([per[s]["aggregate"][a]["M4a"] for s in range(S)]) for a in ARMS}
    worst3 = {a: sorted(range(S), key=lambda s: -m4a[a][s])[:3] for a in ARMS}
    best3 = {a: sorted(range(S), key=lambda s: m4a[a][s])[:3] for a in ARMS}

    analysis = {}
    for a in ARMS:
        u = U[a]
        analysis[a] = {
            "U_mean": float(u.mean()),
            "U_sd": float(u.std(ddof=1)),
            "U_min": float(u.min()),
            "U_max": float(u.max()),
            "U_p90": float(np.quantile(u, 0.90)),
            "U_per_subject": u.tolist(),
            "spearman_U_vs_M4a": spearman(u, m4a[a]),
            "pearson_U_vs_M4a": float(np.corrcoef(u, m4a[a])[0, 1]),
            "M4a_of_top3_U_subjects": float(np.mean([m4a[a][int(i)] for i in np.argsort(-u)[:3]])),
            "M4a_of_bottom3_U_subjects": float(np.mean([m4a[a][int(i)] for i in np.argsort(u)[:3]])),
            "M4a_overall": float(m4a[a].mean()),
            "worst3_subjects_by_M4a": worst3[a],
            "best3_subjects_by_M4a": best3[a],
            "U_of_worst3_subjects": [float(u[s]) for s in worst3[a]],
            "U_of_best3_subjects": [float(u[s]) for s in best3[a]],
        }

    out = {
        "kind": "READ_ONLY_DESCRIPTIVE_NO_FIT",
        "produced_by": "R15C",
        "source": ["_evidence/R15B_MISMATCH_LAW.json", "_runs/EXP_E1_DOPT20261124/{per_subject,folds}.json"],
        "mass_profile_mismatch": {
            "tv_per_subject": tv.tolist(),
            "tv_mean": float(tv.mean()),
            "tv_median": float(np.median(tv)),
            "tv_min": float(tv.min()),
            "tv_max": float(tv.max()),
            "spearman_subject_vs_population": rho.tolist(),
            "spearman_mean": float(rho.mean()),
            "spearman_min": float(rho.min()),
            "top3_population": sorted(top3_pop),
            "top3_jaccard_mean": float(jac.mean()),
            "top3_jaccard_min": float(jac.min()),
            "n_subjects_sharing_population_top3": int((jac == 1.0).sum()),
        },
        "uncovered_mass_per_subject": U,
        "U_vs_M4a": analysis,
    }
    with open(HERE / "R15C_INDIV_HEADROOM.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=_d)
    print("wrote", HERE / "R15C_INDIV_HEADROOM.json")

    M = out["mass_profile_mismatch"]
    print("\n质量剖面失配：TV 均值 %.3f（中位 %.3f，范围 %.3f–%.3f），rho(个体,总体) 均值 %.3f（最低 %.3f）"
          % (M["tv_mean"], M["tv_median"], M["tv_min"], M["tv_max"], M["spearman_mean"], M["spearman_min"]))
    print("总体 top3 区 =%s；与之完全一致的受试者 %d/%d" % (M["top3_population"], M["n_subjects_sharing_population_top3"], S))
    print("\n零覆盖区里的接触质量份额 U_s")
    for a in ARMS:
        A = analysis[a]
        print("  %-13s 均值=%.3f  P90=%.3f  max=%.3f  rho(U,M4a)=%+.3f  |  最差3人U=%s  最好3人U=%s"
              % (a, A["U_mean"], A["U_p90"], A["U_max"], A["spearman_U_vs_M4a"],
                 [round(x, 3) for x in A["U_of_worst3_subjects"]],
                 [round(x, 3) for x in A["U_of_best3_subjects"]]))


if __name__ == "__main__":
    main()
