"""R18-C：布局的"命中率 × 命中质量"前沿（纯计数，零拟合、零 Run、零下载）。

R18-A 发现 18 节点布局在留出受试者上只在 7.6%–15.8% 的帧里读到非零压力，
质量捕获仅 2.1%–3.3%。若这是**任何**选点规则都逃不掉的约束，那它就是一个
预算设计规律；若某些规则能同时抬高两个量，那它只是现有四条规则的缺陷。

本脚本比较五种 **k 点排序规则**（全部只用训练侧统计量）：

  hot  : 每活动等权平均压力（= 协议主热度 `h_i`，即 `freq` 臂的母规则）
  prev : 帧激活频率 p_i = P(x_i > 0)（"这个点多久被碰到一次"）
  sum  : 总压力 Σ_t x_i,t（"总共吃到多少"）
  peak : 每帧最大值的均值（"最狠那一下有多狠"）
  rand : 固定种子随机（空对照）

在留出受试者上测三个量（分母全部写明）：

  obs      = P(‖y‖₂ > 0 | 帧)            分母 = 帧
  cap      = Σ‖y‖₁ / Σ‖x‖₁               分母 = 总压力
  U        = Σ_{r: A_r∩S=∅} w_r 的帧均值  分母 = 帧
  U0       = P(U > 0 | 帧)               分母 = 帧

并检验一个**可证伪的猜想**：`obs × cap` 是否近似与规则无关（即存在前沿而非单点优势）。
同时给出独立性预测 `1 − Π(1−p_i)` 与实测之比，量化接触的空间聚集。

输出 `_evidence/R18C_LAYOUT_FRONTIER.json`。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "p_b"))
import protocol as P  # noqa: E402
import exp_core as EC  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NFOLD = 22
N_PER_ACT = 60
MIN_TOTAL = 20.0
KS = [6, 12, 18, 24, 36]
RULES = ["hot", "prev", "sum", "peak", "rand"]


def subject_frames(s, region_pos):
    """返回 (X, F, A, stats) —— stats 为训练侧可算的四个 361 维统计量。"""
    act = EC.load_geom()[0]      # 修正：原始 725 行中只有 361 行有效且**非连续**
    Xs, Fs, As = [], [], []
    acc = {k: np.zeros(EC.DIM) for k in ("hot", "prev", "sum", "peak")}
    nrec = 0
    nfr = 0
    for j, xa, keep in EC.iter_subject(s, act):
        x = np.maximum(xa[:, keep], 0.0).astype(np.float64)
        if x.shape[1] == 0:
            continue
        acc["hot"] += x.mean(axis=1)                      # 记录内均值，再按记录平均
        acc["prev"] += (x > 0).sum(axis=1)
        acc["sum"] += x.sum(axis=1)
        acc["peak"] += x.max(axis=1)
        nrec += 1
        nfr += x.shape[1]
        tot = x.sum(axis=0)
        cs = P.region_shares(x, region_pos)
        ok = np.all(np.isfinite(cs), axis=0) & (tot >= MIN_TOTAL)
        if ok.sum() < 5:
            continue
        x, cs = x[:, ok], cs[:, ok]
        idx = np.unique(np.linspace(0, x.shape[1] - 1, min(N_PER_ACT, x.shape[1])).astype(int))
        Xs.append(x[:, idx])
        Fs.append(cs[:, idx])
        As.append(np.full(idx.size, j, dtype=int))
    st = {"hot": acc["hot"] / max(nrec, 1),
          "prev": acc["prev"] / max(nfr, 1),
          "sum": acc["sum"],
          "peak": acc["peak"] / max(nrec, 1)}
    return np.concatenate(Xs, 1), np.concatenate(Fs, 1), np.concatenate(As), st


def main():
    _, region_pos, ns, _ = EC.load_geom()
    assert ns == NFOLD
    data = {}
    for s in range(ns):
        X, F, A, st = subject_frames(s, region_pos)
        data[s] = (X, F, A, st)
        print(f"  load s{s:02d} T={A.size}", flush=True)

    rows = []          # (subject, k, rule, ...)
    for s in range(ns):
        X, F, A, _ = data[s]
        tr = [t for t in range(ns) if t != s]
        st = {k: np.mean([data[t][3][k] for t in tr], axis=0) for k in ("hot", "prev", "sum", "peak")}
        p_train = np.mean([data[t][3]["prev"] for t in tr], axis=0)   # 训练侧逐 sensel 激活率

        for k in KS:
            for rule in RULES:
                if rule == "rand":
                    reps = []
                    for seed in range(5):
                        rng = np.random.default_rng(1000 * s + 10 * k + seed)
                        reps.append(rng.choice(EC.DIM, k, replace=False))
                else:
                    reps = [np.argsort(-st[rule])[:k]]
                for sel in reps:
                    Y = X[sel, :]
                    by = np.sqrt((Y * Y).sum(axis=0))
                    unc = np.array([not np.isin(np.asarray(i2), sel).any() for i2 in region_pos])
                    U = F[unc].sum(axis=0) if unc.any() else np.zeros(A.size)
                    pi = p_train[sel]
                    rows.append({
                        "subject": s, "k": k, "rule": rule,
                        "obs": float((by > 0).mean()),
                        "cap": float(Y.sum() / (X.sum() + 1e-12)),
                        "U": float(U.mean()),
                        "U0": float((U > 0).mean()),
                        "obs_indep": float(1 - np.prod(1 - pi)),
                        "n_uncovered_regions": int(unc.sum()),
                    })

    def agg(mask):
        R = [r for r in rows if mask(r)]
        d = {}
        for key in ("obs", "cap", "U", "U0", "obs_indep", "n_uncovered_regions"):
            d[key] = float(np.mean([r[key] for r in R]))
        d["obs_x_cap"] = d["obs"] * d["cap"]
        d["n"] = len(R)
        return d

    table = {}
    for k in KS:
        table[str(k)] = {rule: agg(lambda r, k=k, rule=rule: r["k"] == k and r["rule"] == rule)
                         for rule in RULES}

    # 猜想检验：obs × cap 在规则间的变异系数
    inv = {}
    for k in KS:
        v = [table[str(k)][r_]["obs_x_cap"] for r_ in RULES]
        inv[str(k)] = {"cv_across_rules": float(np.std(v) / np.mean(v)),
                       "min": float(min(v)), "max": float(max(v)),
                       "ratio_max_min": float(max(v) / max(min(v), 1e-12))}

    out = {
        "meta": {
            "script": "_evidence/r18c_layout_frontier.py",
            "kind": "DESCRIPTIVE_ONLY_NO_FIT_NO_RUN_NO_DOWNLOAD",
            "rules": {"hot": "每活动等权平均压力（协议主热度）", "prev": "帧激活频率 P(x>0)",
                      "sum": "总压力", "peak": "记录内逐帧最大值的均值", "rand": "随机（5 个种子）"},
            "quantities": {"obs": "P(‖y‖>0|帧)", "cap": "Σ‖y‖₁/Σ‖x‖₁",
                           "U": "未覆盖区真值质量份额的帧均值", "U0": "P(U>0|帧)"},
            "layout_source": "全部由训练折（21 人）统计量排序，留出受试者不参与",
            "hypothesis": "obs × cap 是否与选点规则无关（存在前沿 vs 单点优势）",
        },
        "table": table,
        "frontier_invariance": inv,
        "rows": rows,
    }
    dst = ROOT / "_evidence/R18C_LAYOUT_FRONTIER.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {dst}\n")

    print(f"{'k':>3s}  " + "  ".join(f"{r_:>26s}" for r_ in RULES))
    for k in KS:
        cells = []
        for r_ in RULES:
            v = table[str(k)][r_]
            cells.append(f"obs{v['obs']:.3f} cap{v['cap']:.4f} U{v['U']:.2f}")
        print(f"{k:3d}  " + "  ".join(f"{c:>26s}" for c in cells))
    print("\nobs×cap 跨规则变异：")
    for k in KS:
        print(f"  k={k:2d}  " + ", ".join(f"{r_}={table[str(k)][r_]['obs_x_cap']:.4f}" for r_ in RULES)
              + f"   cv={inv[str(k)]['cv_across_rules']:.2f} max/min={inv[str(k)]['ratio_max_min']:.2f}")


if __name__ == "__main__":
    main()
