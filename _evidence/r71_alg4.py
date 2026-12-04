# -*- coding: utf-8 -*-
r"""R71 · 真实失效轴上的同成本竞争。

问题：既然"移动"轴上的扰动感知重排无效（ALG71），**"丢失"轴上是否也一样？**
若 nomopt 同时是失效最优 ⇒ "标称最优即可靠最优"这条结论可以推广到真实失效，
    整条鲁棒重排路线可以正式关闭；
若存在某个选择器在失效轴上显著更好且名义代价可接受 ⇒ 本轮仍有一个正向算法产物。

选择器（全部只用设计侧 D）：
  nomopt   0 次前向
  failrob3 3 次（丢 alt / 丢 blk / 丢单片），argmin max Δ
  failrob1 1 次（只丢单片）
  diffrob3 3 次（sshift alt × 3 方向）—— 与 failrob3 同成本
  plainrob 2 次（whole ↑↓）
  fps/grid/rand 0 次（几何）

评估轴（T 侧）：fail（3 条件最差）、fail1（单片脱落）、nom（名义代价）。

输出 ALG71F.json
"""
import glob
import json
import os
import re

import numpy as np

import r70_sig as SG
import r71_lib as X

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def arr(xs):
    return np.array([np.nan if x is None else float(x) for x in xs], float)


def worst(blk, keys):
    M = [arr(blk[k]["per_sub"]) for k in keys if k in blk and blk[k]["per_sub"]]
    if not M:
        return None
    return np.nanmax(np.vstack(M), 0)


def main():
    folds = sorted(int(re.search(r"_f(\d+)\.json$", p).group(1))
                   for p in glob.glob(os.path.join(DEST, "FAIL71_f*.json")))
    if not folds:
        raise SystemExit("FAIL71 缺失")
    FL = {F: jl(os.path.join(DEST, "FAIL71_f%d.json" % F)) for F in folds}
    A = jl(os.path.join(DEST, "ALG71.json"))
    print("== 失效轴同成本竞争（k=4，%d 折 × %d 候选）==" % (len(folds), len(FL[folds[0]]["rows"])))

    picks = {}
    for F in folds:
        rows = FL[F]["rows"]
        n = len(rows)
        base = [r["D"]["nom"]["err"] if False else None for r in rows]  # 占位：nom 在 E69
        E = jl(os.path.join(DEST, "E69_f%d.json" % F))["k"]["k4"]["full"]
        base = [E[i]["D"]["nom"]["err"] for i in range(n)]

        def sc(keys_fn):
            s = []
            for i, r in enumerate(rows):
                b = base[i]
                ks = [k for k in r["D"] if keys_fn(r["D"][k])]
                v = [(r["D"][k]["err"] - b) / b * 100 for k in ks if r["D"][k]["err"] is not None]
                s.append(max(v) if v else np.inf)
            return np.array(s)

        allk = lambda v: True
        onek = lambda v: v.get("rule") == "one"
        both = lambda v: v.get("rule") in ("alt", "blk")
        sc_ = {
            "nomopt": np.array(base, float),
            "failrob3": sc(both), "failrob1": sc(onek),
        }
        # 复用 ALG71 的 diffrob3 / plainrob 选中项（同一候选池、同一 idx 语义）
        if F in A["folds"]:
            j = A["folds"].index(F)
            sc_["diffrob3"] = np.full(n, np.inf)
            sc_["diffrob3"][int(A["method"]["diffrob3"]["idx"][j])] = 0.0
            sc_["plainrob"] = np.full(n, np.inf)
            sc_["plainrob"][int(A["method"]["plainrob"]["idx"][j])] = 0.0
        for nm, v in sc_.items():
            picks.setdefault(nm, []).append((F, int(np.argmin(v))))

    AX = ("fail", "fail1", "nom")
    out = {"folds": folds, "method": {}, "sig": {}}
    print("\n  %-10s %6s %9s %9s %9s" % ("方法", "前向", "失效(3)", "单片脱落", "名义代价"))
    for nm, pf in picks.items():
        acc = {a: [] for a in AX}
        for F, i in pf:
            rows = FL[F]["rows"]
            E = jl(os.path.join(DEST, "E69_f%d.json" % F))["k"]["k4"]["full"]
            i0 = int(np.argmin([E[j]["D"]["nom"]["err"] for j in range(len(rows))]))
            T, T0 = rows[i]["T"], rows[i0]["T"]
            # 每个候选的条件名含区号 ⇒ T 与 T0 必须各取各的 key
            k_all = [k for k in T if T[k].get("rule") in ("alt", "blk")]
            k0_all = [k for k in T0 if T0[k].get("rule") in ("alt", "blk")]
            k_one = [k for k in T if T[k].get("rule") == "one"]
            k0_one = [k for k in T0 if T0[k].get("rule") == "one"]
            a, b = worst(T, k_all), worst(T0, k0_all)
            if a is not None and b is not None and len(a) == len(b):
                acc["fail"].append(a - b)
            a, b = worst(T, k_one), worst(T0, k0_one)
            if a is not None and b is not None and len(a) == len(b):
                acc["fail1"].append(a - b)
            # 标称从 E69 取（FAIL71 只存了失效条件）
            acc["nom"].append(arr(E[i]["T"]["nom"]["per_sub"]) - arr(E[i0]["T"]["nom"]["per_sub"]))
        rec = {a: (float(np.nanmean(np.concatenate(v))) if v else None) for a, v in acc.items()}
        rec["per_fold"] = {a: [float(np.nanmean(x)) for x in v] for a, v in acc.items()}
        rec["idx"] = [i for _, i in pf]
        out["method"][nm] = rec
        print("  %-10s %6s %+9.3f %+9.3f %+9.3f"
              % (nm, {"nomopt": 0, "failrob3": 3, "failrob1": 1, "diffrob3": 3, "plainrob": 2}.get(nm, 0),
                 *(x if x is not None else np.nan for x in (rec["fail"], rec["fail1"], rec["nom"]))))

    print("\n== 折为随机效应（MDD m=6 轴 × 5 方法 = 30）==")
    for nm, rec in out["method"].items():
        for a in AX:
            v = rec["per_fold"].get(a) or []
            if len(v) < 3:
                continue
            # 逐折向量已丢失，用标量序列做保守 t 检验（等价于 se=sd/√F，不含受试者项）
            pfv = np.array(v, float)
            se = float(np.std(pfv, ddof=1) / np.sqrt(len(pfv)))
            mu = float(np.mean(pfv))
            mdd = float((2.576 + 0.8416) * se)     # m=30 的 z 分位近似
            c = {"label": "%s|%s" % (nm, a), "mu": mu, "se_re": se, "mdd_re": mdd,
                 "n_fold": len(pfv), "per_fold": v,
                 "pass_re": bool(abs(mu) >= mdd), "note": "仅折级 se（向量未留）"}
            out["sig"]["%s|%s" % (nm, a)] = c
            if a != "nom":
                print("  %-10s %-7s %+7.3f  se=%.3f  MDD=%.3f  %s"
                      % (nm, a, mu, se, mdd, "PASS" if c["pass_re"] else "-"))

    tmp = os.path.join(DEST, "ALG71F.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(DEST, "ALG71F.json"))
    print("\nsaved ALG71F.json")


if __name__ == "__main__":
    main()
