# -*- coding: utf-8 -*-
"""R77 · 统一统计模块（以主体级配对为主要分析基础）。

修的问题
--------
1. **百分比变化 vs 百分点差混用**：R72 `r72_xdec_ana.pctdiff(a,b)` 返回
   `100(a-b)/b`，却被命名为 `pair_*_minus_*_pp`（百分点）。以 partial 为分母
   会把"净零比部分移动多几个点"放大或缩小，且不可加。
   正确：`100(a-b)/nominal`（共同名义分母）。
2. **平均值的最大值 vs 最大值的平均**：JAPI 侧用 `max(条件)` 逐样本取最差，
   岭侧用 `aggmax` 逐受试者跨条件取最差。两者不是同一泛函。
   → 本模块把 `mean_of_max` 与 `max_of_mean` 分开命名，禁止隐式混用。
3. **MDD 当显著性检验**：MDD 是"最小可检测差"，属功效/精度量；
   `p_value` 与 `mdd` 分开返回，结论分歧时以 p/CI 为准并注明。
4. **5 折不是 5 次独立实验**：折间训练集重叠。主体级 bootstrap 只反映
   "固定 OOF 预测下的抽样不确定性"，**不含重训方差**，必须在输出里写明。

约定
----
- 一切以 `(sid, value)` 为主体级样本；帧级先聚合到主体（默认均值），
  再做配对/检验。
- 配对差值只在公共主体上计算；缺失主体不填零。
- 零分母：`ratio` 类指标返回 `None` 并计数，不静默替换。
"""
import json

import numpy as np

try:
    from scipy import stats as _st
except Exception:                                    # pragma: no cover
    _st = None


# ------------------------------------------------------------------ 聚合
def subject_mean(values, sid):
    """帧级值 -> 主体均值。返回 dict(sid -> mean) 与主体顺序。"""
    v = np.asarray(values, float)
    s = np.asarray(sid)
    out = {}
    for u in np.unique(s):
        m = s == u
        x = v[m]
        x = x[np.isfinite(x)]
        if len(x):
            out[int(u)] = float(x.mean())
    return out


def mean_of_max(per_condition, keys_order=None):
    """对每个主体先取**条件最大值**，再跨主体平均（"逐样本最差"的均值）。"""
    keys = keys_order or sorted(per_condition)
    out = {}
    for k in keys:
        for s, v in per_condition[k].items():
            out[s] = max(out.get(s, -np.inf), v)
    return {s: v for s, v in out.items() if np.isfinite(v)}


def max_of_mean(per_subject_by_condition):
    """先跨主体平均每个条件，再取条件最大值（"最差工况的均值"）。"""
    means = {k: float(np.mean(list(v.values()))) for k, v in per_subject_by_condition.items()
             if v}
    if not means:
        return None, None
    k = max(means, key=means.get)
    return k, means[k]


# ------------------------------------------------------------------ 配对
def paired(a, b, nominal=None, mode="diff"):
    """在公共主体上配对。

    mode:
      "diff"  —— a-b（与原单位一致）
      "pct"   —— 100(a-b)/b（相对变化；b 为分母，零则跳过）
      "pp"    —— 100(a-b)/nominal（百分点差；必须给 nominal）
    返回 dict(values, sids, n, n_skipped_zero_denom)
    """
    ks = sorted(set(a) & set(b))
    vals, used, skip = [], [], 0
    for s in ks:
        if mode == "diff":
            vals.append(a[s] - b[s])
        elif mode == "pct":
            if b[s] == 0:
                skip += 1
                continue
            vals.append(100.0 * (a[s] - b[s]) / b[s])
        elif mode == "pp":
            if nominal is None or s not in nominal or nominal[s] == 0:
                skip += 1
                continue
            vals.append(100.0 * (a[s] - b[s]) / nominal[s])
        else:
            raise ValueError("mode must be diff/pct/pp")
        used.append(s)
    return {"values": np.array(vals, float), "sids": used, "n": len(vals),
            "n_skipped_zero_denom": skip, "mode": mode}


def ratio(a, b):
    """主体级比值 a/b（零分母跳过并计数），返回 dict(median, mean, values, n_skipped)。"""
    ks = sorted(set(a) & set(b))
    v, skip = [], 0
    for s in ks:
        if b[s] == 0:
            skip += 1
            continue
        v.append(a[s] / b[s])
    v = np.array(v, float)
    return {"values": v, "n": len(v), "n_skipped_zero_denom": skip,
            "median": float(np.median(v)) if len(v) else None,
            "mean": float(v.mean()) if len(v) else None,
            "note": "均值比值 ≠ 比值均值；默认报 median 与 mean 两者"}


# ------------------------------------------------------------------ 不确定度
def bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=0, stat="mean"):
    """主体级 bootstrap 百分位 CI。**不含重训方差**（见模块 docstring）。"""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return {"lo": None, "hi": None, "n": int(len(v)), "note": "n<2，无法给 CI"}
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(v), size=(n_boot, len(v)))
    bs = v[idx]
    stat_fn = np.mean if stat == "mean" else np.median
    d = np.array([stat_fn(row) for row in bs])
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"lo": float(lo), "hi": float(hi), "n": int(len(v)), "n_boot": int(n_boot),
            "stat": stat, "seed": int(seed),
            "caveat": "固定 OOF 预测下的抽样不确定性；不含模型重训方差"}


def paired_test(values, mu=0.0, test="t"):
    """单样本配对检验（对差值）。

    test="t"     —— 双侧 t（n≥2）
    test="wilcox"—— Wilcoxon 符号秩（n≥6，否则退化为 t 并注明）
    返回 dict(stat, p, n, test, note)
    """
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        return {"stat": None, "p": None, "n": n, "test": test, "note": "n<2"}
    if test == "wilcox" and _st is not None and n >= 6:
        try:
            r = _st.wilcoxon(v - mu)
            return {"stat": float(r.statistic), "p": float(r.pvalue), "n": n,
                    "test": "wilcoxon", "note": "双侧符号秩"}
        except Exception as e:                        # pragma: no cover
            return {"stat": None, "p": None, "n": n, "test": "wilcoxon",
                    "note": "wilcoxon 失败：%s" % e}
    if _st is not None:
        r = _st.ttest_1samp(v, mu)
        return {"stat": float(r.statistic), "p": float(r.pvalue), "n": n, "test": "t",
                "note": "双侧 t（差值单样本）"}
    # 无 scipy：正态近似
    se = v.std(ddof=1) / np.sqrt(n)
    z = (v.mean() - mu) / se if se > 0 else np.nan
    from math import erfc, sqrt
    p = erfc(abs(z) / sqrt(2)) if np.isfinite(z) else None
    return {"stat": float(z), "p": p, "n": n, "test": "z-approx",
            "note": "scipy 不可用，正态近似"}


def holm(pvals):
    """Holm–Bonferroni。输入 list[(name, p)]，返回调整后 p 与拒绝标记。"""
    items = [(n, p) for n, p in pvals if p is not None and np.isfinite(p)]
    items.sort(key=lambda t: t[1])
    m = len(items)
    out, prev = {}, 0.0
    for i, (n, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        prev = adj
        out[n] = {"p": p, "p_holm": adj, "rank": i + 1, "m": m}
    return out


def mdd(values, alpha=0.05, power=0.80):
    """最小可检测差（功效口径）。MDD 不是显著性检验。"""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        return {"mdd": None, "n": n, "note": "n<2"}
    sd = float(v.std(ddof=1))
    se = sd / np.sqrt(n)
    z_a = 1.959963984540054
    z_b = {0.80: 0.8416212335729143, 0.90: 1.2815515655446004}.get(power, 0.8416)
    val = (z_a + z_b) * se
    return {"mdd": float(val), "sd": sd, "se": se, "n": n, "alpha": alpha,
            "power": power,
            "note": "MDD=功效/精度量，不作显著性判据；与 p 值冲突时以 CI/p 为准"}


def noninferiority(values, margin, direction="higher_is_worse"):
    """非劣效：差值相对 margin 的单侧检验。

    direction="higher_is_worse"：H0: diff >= margin（劣于 margin），备择 diff < margin。
    """
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2 or margin is None:
        return {"verdict": "UNDETERMINED", "n": n,
                "note": "n<2 或未预先给定 margin"}
    se = v.std(ddof=1) / np.sqrt(n)
    if se == 0:
        z = -np.inf if v.mean() < margin else np.inf
    else:
        z = (v.mean() - margin) / se
    from math import erf, sqrt
    p_one = 0.5 * (1 + erf(z / sqrt(2)))              # P(Z<=z) under H0
    return {"mean": float(v.mean()), "margin": float(margin), "se": float(se),
            "z": float(z), "p": float(p_one), "n": n,
            "verdict": "NONINFERIOR" if p_one < 0.05 else "NOT_SHOWN",
            "note": "margin 必须来自任务意义或预先冻结设计，不得按结果反挑"}


def equivalence(values, margin):
    """等效性：|均值| < margin 的双单侧（TOST 的简易版，假设正态）。"""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2 or margin is None:
        return {"verdict": "UNDETERMINED", "n": n}
    se = v.std(ddof=1) / np.sqrt(n)
    if se == 0:
        ok = abs(v.mean()) < margin
        return {"mean": float(v.mean()), "margin": float(margin), "n": n,
                "verdict": "EQUIVALENT" if ok else "NOT_SHOWN",
                "note": "se=0，仅作点估计判定"}
    z1 = (v.mean() + margin) / se
    z2 = (v.mean() - margin) / se
    from math import erf, sqrt
    p1 = 0.5 * (1 + erf(z1 / sqrt(2)))
    p2 = 1 - 0.5 * (1 + erf(z2 / sqrt(2)))
    p = max(p1, p2)
    return {"mean": float(v.mean()), "margin": float(margin), "se": float(se),
            "p": float(p), "n": n,
            "verdict": "EQUIVALENT" if p < 0.05 else "NOT_SHOWN",
            "note": "TOST 近似；margin 须预先给定"}


def summarize(values, label="", seed=0, test="t", margin=None, eq_margin=None):
    """一站式：均值/CI/配对检验/MDD/（可选）非劣效与等效。"""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    out = {"label": label, "n": int(len(v)),
           "mean": float(v.mean()) if len(v) else None,
           "median": float(np.median(v)) if len(v) else None,
           "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
           "ci95": bootstrap_ci(v, seed=seed),
           "test": paired_test(v, test=test),
           "mdd": mdd(v)}
    if margin is not None:
        out["noninferiority"] = noninferiority(v, margin)
    if eq_margin is not None:
        out["equivalence"] = equivalence(v, eq_margin)
    return out


def write_json(obj, path):
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1,
                  default=lambda o: (bool(o) if isinstance(o, np.bool_)
                                     else float(o) if isinstance(o, np.floating)
                                     else int(o) if isinstance(o, np.integer) else str(o)))
    return path


if __name__ == "__main__":
    rng = np.random.RandomState(0)
    a = rng.normal(1.0, 0.3, 40)
    b = a + rng.normal(0.12, 0.2, 40)
    d = paired({"s%d" % i: a[i] for i in range(40)},
               {"s%d" % i: b[i] for i in range(40)}, mode="diff")
    print("mean diff %.4f  n=%d" % (d["values"].mean(), d["n"]))
    s = summarize(d["values"], "demo")
    print("ci95", s["ci95"]["lo"], s["ci95"]["hi"], "p", s["test"]["p"],
          "mdd", s["mdd"]["mdd"])
    print("holm", holm([("A", 0.01), ("B", 0.04), ("C", 0.20)]))
