"""R15 A：四种"尾部轴"的分解——严格只读，不做任何拟合。

## 为什么这个分析是合法且必要的

R14 只检验了**受试者轴**的尾部（把 22 个人的 M4a 当分布取 CVaR），结论是"尾 ≈ 均值"。
但 `M4a` 的定义是

    M4a = mean_{a=1..21} [ mean_{r=1..18} CVaR_90^{frames} ℓ_r,a(t) ]

也就是说，**唯一被当作尾部的轴是帧轴**；区域轴与活动轴都是**等权平均**，被试者轴也是等权平均。
因此"区域内/活动内的尾部风险"不是已经被测量过的东西，而是一个**尚未被评价的目标**。
本脚本用已落盘的 `per_region_M4a[18]` 与 `per_activity_M4a{21}` 边际分解，
在不重新拟合的前提下回答三个问题：

1. 把区域轴换成严格尾部（k=2/18）、或把活动轴换成严格尾部（k=3/21），**臂排序是否改变**？
2. 尾部区域的**身份**在 22 个受试者之间是否稳定？（稳定 ⇒ 静态重加权即可；不稳定 ⇒ 需要个体化）
3. 区域级误差与**该区节点数**的关系有多强？（这是"覆盖决定误差"的机制检验）

## 必须声明的方法边界

- `per_region_M4a` 与 `per_activity_M4a` 是**两个边际**，不是 21×18 的联合表。
  因此**无法**计算"区域尾部 ∧ 活动尾部"的双重尾部；本文件不报告该量，也不许外推。
- 所有尾部都用严格序位法（与 `protocol.tail_size` 同构）：`k = ceil(n*frac)`。
- 本文件不产生新 Run、不写入 `_runs/`、不改变任何冻结产物。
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

# 三臂与 S0 逐位相同（R14 已验证），故 E1 这一个 Run 即可提供四臂对照
RUN = ROOT / "_runs" / "EXP_E1_DOPT_20261124"
S0 = ROOT / "_runs" / "PB_S0_20261123"
ARMS = ["region1", "freq", "freq_matched", "dopt"]
FRAC_R = 0.10
FRAC_A = 0.10


def _d(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def strict_cvar(x, frac):
    """严格序位尾部均值：k = ceil(n*frac)，取最大的 k 个。"""
    v = np.sort(np.asarray(x, dtype=np.float64))[::-1]
    k = (len(v) * int(round(frac * 100)) + 99) // 100
    k = max(1, min(k, len(v)))
    return float(v[:k].mean()) if np.all(np.isfinite(v[:k])) else float("nan")


def rank_avg(a):
    """平均秩（并列取中位秩），避免依赖 scipy。"""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(a, b):
    ra, rb = rank_avg(a), rank_avg(b)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def load(run):
    with open(run / "per_subject.json", encoding="utf-8") as f:
        per = json.load(f)
    with open(run / "folds.json", encoding="utf-8") as f:
        folds = json.load(f)
    return per, folds


def main():
    per, folds = load(RUN)
    per0, folds0 = load(S0)
    # `EC.load_geom()` 的第 1 个返回值是**有效通道号**（361），不是活动数；
    # 活动数只能从落盘产物推导（21），不可从几何里读，这是一个易错点。
    _, region_pos, ns, na = EC.load_geom()
    n_reg = len(region_pos)
    n_act = len(per[0]["aggregate"][ARMS[1]]["per_activity_M4a"])
    assert n_reg == 18 and n_act == 21, (n_reg, n_act)
    sizes = np.array([len(r) for r in region_pos], dtype=float)

    # ---------- 0) 自检：边际均值必须还原 M4a，否则分解无效 ----------
    chk = []
    for s in per[:3]:
        for a in ARMS:
            ag = s["aggregate"][a]
            pr = np.array([v if v is not None else np.nan for v in ag["per_region_M4a"]])
            pa = np.array([v for v in ag["per_activity_M4a"].values()], dtype=float)
            chk.append(abs(np.nanmean(pr) - ag["M4a"]))
            chk.append(abs(np.nanmean(pa) - ag["M4a"]))
    assert max(chk) < 1e-12, f"边际无法还原 M4a，分解无效：max={max(chk):.3e}"

    # ---------- 1) 四臂 × 22 人 × 各轴聚合 ----------
    reg_err = {a: np.zeros((len(per), n_reg)) for a in ARMS}
    act_err = {a: np.zeros((len(per), n_act)) for a in ARMS}
    per_subject = {a: {} for a in ARMS}
    for si, s in enumerate(per):
        for a in ARMS:
            ag = s["aggregate"][a]
            pr = np.array([v if v is not None else np.nan for v in ag["per_region_M4a"]], dtype=float)
            pa = np.array([v for v in ag["per_activity_M4a"].values()], dtype=float)
            assert len(pr) == n_reg and len(pa) == n_act
            reg_err[a][si] = pr
            act_err[a][si] = pa
            per_subject[a][f"s{si}"] = {
                "M4a_region_mean": float(ag["M4a"]),
                "M4a_region_tail10": strict_cvar(pr, FRAC_R),
                "M4a_region_max": float(np.nanmax(pr)),
                "M4a_activity_tail10": strict_cvar(pa, FRAC_A),
                "M4a_activity_max": float(np.nanmax(pa)),
                "M4a": float(ag["M4a"]),
                "ZFR": float(ag["ZFR"]),
            }

    # 受试者级聚合 + 受试者轴尾部（R14B 已报，此处并列对照）
    axes = ["M4a_region_mean", "M4a_region_tail10", "M4a_region_max",
            "M4a_activity_tail10", "M4a_activity_max"]
    summary = {}
    for a in ARMS:
        cur = {k: np.array([per_subject[a][f"s{si}"][k] for si in range(len(per))]) for k in axes}
        summary[a] = {
            "per_axis": {
                k: {
                    "mean": float(cur[k].mean()),
                    "subject_tail10": strict_cvar(cur[k], 0.10),
                    "subject_max": float(cur[k].max()),
                    "sd": float(cur[k].std(ddof=1)),
                } for k in axes
            }
        }

    # 臂排序（按每个轴）
    def order(key, sub=None):
        vals = {a: (summary[a]["per_axis"][key]["mean"] if sub is None
                    else float(np.mean([per_subject[a][f"s{si}"][key] for si in range(len(per))])))
                for a in ARMS}
        return sorted(ARMS, key=lambda a: vals[a]), vals

    ranking = {}
    for key in axes:
        ranked, vals = order(key)
        ranking[key] = {"order_best_to_worst": ranked, "values": vals}

    # ---------- 2) 配对统计（不同轴下同一条对比是否仍显著） ----------
    pairs = [("region1", "freq"), ("freq", "freq_matched"), ("freq", "dopt"), ("region1", "dopt")]
    pair_stats = {}
    for x, y in pairs:
        pair_stats[f"{x}-{y}"] = {}
        for key in axes:
            dx = np.array([per_subject[x][f"s{si}"][key] - per_subject[y][f"s{si}"][key]
                           for si in range(len(per))])
            st = P.paired_stats(dx)
            st["same_sign"] = f"{int((dx < 0).sum())}/{len(dx)}"   # x<y 即 x 更好
            pair_stats[f"{x}-{y}"][key] = st

    # ---------- 3) 尾部身份稳定性（静态重加权能不能替代个体化） ----------
    def identity_stability(err, k, n_items, label):
        """err: (S, n_items)。返回尾部身份集中度与"固定保护集"的捕获率。"""
        S = err.shape[0]
        worst = np.argsort(-err, axis=1)[:, :k]            # (S,k)
        freq = np.bincount(worst.ravel(), minlength=n_items).astype(float)
        top = np.argsort(-err.mean(axis=0))[:k]            # 全样本固定前 k
        mass = np.sort(err, axis=1)[:, ::-1][:, :k].sum(axis=1)   # 每人自身尾部质量
        cap = err[:, top].sum(axis=1) / mass
        # 空对照：随机选 k 个的期望捕获率（穷举 C(n,k) 若不太大）
        from itertools import combinations
        combos = list(combinations(range(n_items), k))
        null = float(np.mean([err[:, list(c)].sum(axis=1).mean() / mass.mean() for c in combos[:4000]]))
        # 跨受试者难度剖面一致性
        rhos = []
        for i in range(S):
            for j in range(i + 1, S):
                r = spearman(err[i], err[j])
                if np.isfinite(r):
                    rhos.append(r)
        return {
            "k": k,
            "n_items": n_items,
            "distinct_items_in_any_worst_set": int((freq > 0).sum()),
            "frequency": freq.tolist(),
            "static_set": top.tolist(),
            "static_capture_mean": float(np.mean(cap)),
            "static_capture_min": float(np.min(cap)),
            "static_capture_p10": float(np.quantile(cap, 0.10)),
            "null_random_capture_mean": null,
            "cross_subject_profile_spearman_mean": float(np.mean(rhos)),
            "cross_subject_profile_spearman_min": float(np.min(rhos)),
            "note": label,
        }

    stability = {a: {
        "region": identity_stability(reg_err[a], 2, n_reg, "worst-2 of 18 regions, per subject"),
        "activity": identity_stability(act_err[a], 3, n_act, "worst-3 of 21 activities, per subject"),
    } for a in ARMS}

    # ---------- 4) 区域误差 vs 该区节点数（覆盖机制的定量检验） ----------
    node_counts = {}
    for a in ARMS:
        cnt = np.zeros((len(folds), n_reg))
        for fi, fo in enumerate(folds):
            sel = np.array(fo["layouts"][a], dtype=int)
            cnt[fi] = P.counts_per_region(sel, region_pos)
        node_counts[a] = cnt
    coverage = {}
    for a in ARMS:
        mc = node_counts[a].mean(axis=0)
        me = reg_err[a].mean(axis=0)
        coverage[a] = {
            "nodes_per_region_mean": mc.tolist(),
            "nodes_per_region_min": node_counts[a].min(axis=0).tolist(),
            "nodes_per_region_max": node_counts[a].max(axis=0).tolist(),
            "sensels_per_region": sizes.tolist(),
            "coverage_rate": (mc / sizes).tolist(),
            "region_error_mean": me.tolist(),
            "spearman_nodes_vs_error": spearman(mc, me),
            "spearman_coverage_rate_vs_error": spearman(mc / sizes, me),
            "zero_covered_regions": [int(i) for i in np.where(mc == 0)[0]],
        }

    out = {
        "kind": "READ_ONLY_ANALYSIS_NO_FIT",
        "produced_by": "R15A",
        "sources": [str(RUN.relative_to(ROOT)), str(S0.relative_to(ROOT))],
        "arms": ARMS,
        "n_subjects": len(per),
        "definitions": {
            "M4a": "mean_a mean_r CVaR90_frames  （区域轴与活动轴都是等权平均，只有帧轴是尾部）",
            "region_tail10": "k=ceil(18*0.10)=2，取最差 2 个区的均值",
            "activity_tail10": "k=ceil(21*0.10)=3，取最差 3 个活动的均值",
            "subject_tail10": "k=ceil(22*0.10)=3，取最差 3 个受试者的均值",
            "cannot_compute": "区域尾部 ∧ 活动尾部的联合尾部：两个边际表不含联合信息，不得外推",
        },
        "marginal_identity_check_max_abs": float(max(chk)),
        "summary": summary,
        "ranking": ranking,
        "pair_stats": pair_stats,
        "tail_identity": stability,
        "coverage": coverage,
        "per_subject": per_subject,
    }
    dst = HERE / "R15A_TAIL_AXES.json"
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=_d)
    print("wrote", dst)

    # ---------- 控制台摘要 ----------
    print("\n排名（最好 → 最差）")
    for key in axes:
        print(f"  {key:24s} {' < '.join(ranking[key]['order_best_to_worst'])}")
    print("\n各轴绝对水平（22 人均值）")
    hdr = f"  {'arm':14s}" + "".join(f"{k.replace('M4a_',''):>16s}" for k in axes)
    print(hdr)
    for a in ARMS:
        print(f"  {a:14s}" + "".join(f"{summary[a]['per_axis'][k]['mean']:16.4f}" for k in axes))
    print("\n尾部身份稳定性")
    for a in ARMS:
        r = stability[a]["region"]; ac = stability[a]["activity"]
        print(f"  {a:14s} region: static_cap={r['static_capture_mean']:.3f} "
              f"(null {r['null_random_capture_mean']:.3f}) rho_bar={r['cross_subject_profile_spearman_mean']:+.3f} "
              f"| act: static_cap={ac['static_capture_mean']:.3f} "
              f"(null {ac['null_random_capture_mean']:.3f}) rho_bar={ac['cross_subject_profile_spearman_mean']:+.3f}")
    print("\n覆盖 vs 误差")
    for a in ARMS:
        c = coverage[a]
        print(f"  {a:14s} rho(nodes,err)={c['spearman_nodes_vs_error']:+.3f}  "
              f"rho(coverage_rate,err)={c['spearman_coverage_rate_vs_error']:+.3f}  "
              f"zero_cov={c['zero_covered_regions']}")


if __name__ == "__main__":
    main()
