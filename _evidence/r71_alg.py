# -*- coding: utf-8 -*-
r"""R71 · 同成本竞争（终版）：确定性选择条件 + 未见规则评估。

与 R70 的 `ALG70`/`ALG3` 的三点差别：
1. **选择条件确定**（alt/blk 规则），不含候选号 → 子集噪声被消掉；
2. **评估用未见规则**（tail / mix / zeromean），与选择条件**不重叠** → 真正的泛化检验；
3. **all 5 folds**，零收益折（选中 nomopt 本身）保留在均值里，不做截断。

选择器：
  nomopt   0 次前向，argmin 标称误差
  diffrob3 3 次（alt × ↑↓→），argmin max Δ
  diffrob6 6 次（alt + blk × ↑↓→），argmin max Δ
  plainrob 2 次（whole ↑↓），argmin max Δ —— R67-R69 的口径
  rob6     6 次（whole ↑↓ + alt × ↑↓→ + blk ↑），plainrob 的同成本加强版
  rob12    12 次（whole ↑↓ + alt/blk/tail × ↑↓→），成本上界对照
  fps/grid/rand/energy  0 次前向的几何基线

输出 ALG71.json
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
NR, NC = X.NR, X.NC


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def arr(xs):
    return np.array([np.nan if x is None else float(x) for x in xs], float)


def pct(blk, key, base):
    v = blk[key]["err"]
    if v is None or base in (None, 0):
        return None
    return (v - base) / base * 100.0


def sub(blk, keys):
    """若干条件的逐受试者最差（nan 安全）。"""
    M = []
    for k in keys:
        if k in blk and blk[k]["per_sub"]:
            M.append(np.array([np.nan if x is None else x for x in blk[k]["per_sub"]], float))
    if not M:
        return None
    return np.nanmax(np.vstack(M), 0)


def keys_of(blk, group):
    return [k for k, v in blk.items() if v.get("group") == group]


# ---------------------------------------------------------------- 几何基线
def lay_xy(lay):
    return np.array([[divmod(int(r), NC)[0], divmod(int(r), NC)[1]] for r in lay], float)


def pick_fps(k, seed=0):
    """最远点采样（从中心起），0 次前向。"""
    pts = np.array([[i, j] for i in range(NR) for j in range(NC)], float)
    sel = [int(np.argmin(((pts - np.array([NR / 2 - .5, NC / 2 - .5])) ** 2).sum(1)))]
    d = ((pts - pts[sel[0]]) ** 2).sum(1)
    while len(sel) < k:
        i = int(np.argmax(d))
        sel.append(i)
        d = np.minimum(d, ((pts - pts[i]) ** 2).sum(1))
    return sorted(sel)


def pick_grid(k, seed=0):
    """按行优先等间隔取 k 个（行列近似方形）。"""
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


def pick_rand(k, seed=0):
    return sorted(np.random.default_rng(seed).permutation(NR * NC)[:k].tolist())


def pick_energy(k, meanE):
    return sorted(np.argsort(-np.asarray(meanE))[:k].tolist())


def main():
    folds = sorted(int(re.search(r"_f(\d+)\.json$", p).group(1))
                   for p in glob.glob(os.path.join(DEST, "FIN71_f*.json")))
    if not folds:
        raise SystemExit("FIN71 缺失")
    FIN = {F: X.load_fin(F) for F in folds}
    print("   越界丢区条件已剔除：%d 个" % sum(FIN[F]["n_dropped_conds"] for F in folds))
    print("== 同成本竞争（k=4，%d 折，%d 候选/折）==" % (len(folds), FIN[folds[0]]["n_cand"]))

    # 每折的 meanE（用于 energy 基线）与 E69（共模读数在这里，本轮 FIN71 不重算 whole）
    meanE, E69 = {}, {}
    for F in folds:
        E = jl(os.path.join(DEST, "E69_f%d.json" % F))
        meanE[F] = E.get("meanE")
        E69[F] = E["k"]["k4"]["full"]

    AXES = ("common", "diff_sel", "diff_unseen", "zeromean", "nom")
    picks = {}
    for F in folds:
        rows = FIN[F]["rows"]
        D = [r["D"] for r in rows]
        n = len(rows)
        base = [d["nom"]["err"] for d in D]
        c_sel = lambda d: [k for k in d if d[k].get("group") == "sel"]
        c_uns = lambda d: [k for k in d if d[k].get("group") == "unseen"]
        c_zm = lambda d: [k for k in d if d[k].get("group") == "zm"]

        def score(fn):
            s = []
            for d in D:
                b = d["nom"]["err"]
                v = [pct(d, k, b) for k in fn(d)]
                v = [x for x in v if x is not None]
                s.append(max(v) if v else np.inf)
            return np.array(s)

        def score(fn):
            s = []
            for d in D:
                b = d["nom"]["err"]
                v = [pct(d, k, b) for k in fn(d)]
                v = [x for x in v if x is not None]
                s.append(max(v) if v else np.inf)
            return np.array(s)

        # whole 读数在 E69（本轮 FIN71 未重算共模），按候选号对齐
        def score_whole(F, extra=()):
            s = []
            for i in range(n):
                blk = E69[F][i]["D"]
                b = blk["nom"]["err"]
                v = [(blk[k]["err"] - b) / b * 100 for k in blk
                     if k.startswith("sh") and blk[k]["err"] is not None]
                if not v or b in (None, 0):
                    s.append(np.inf)
                    continue
                m = max(v)
                if extra:
                    e = [pct(D[i], k, b) for k in extra(D[i])]
                    e = [x for x in e if x is not None]
                    if e:
                        m = max(m, max(e))
                s.append(m)
            return np.array(s)

        whole_keys = []          # 占位：whole 一律走 score_whole
        sc = {
            "nomopt": np.array(base, float),
            "diffrob3": score(lambda d: [k for k in c_sel(d) if d[k]["rule"] == "alt"]),
            "diffrob6": score(c_sel),
            "plainrob": score_whole(F),
            "rob6": score_whole(F, lambda d: [k for k in c_sel(d) if d[k]["rule"] == "alt"]),
            "rob12": score_whole(F, lambda d: c_sel(d) + c_uns(d)),
            "fps": np.full(n, np.inf), "grid": np.full(n, np.inf),
            "rand": np.full(n, np.inf), "energy": np.full(n, np.inf),
        }
        # 几何基线：直接在候选池里找最接近目标集合的布局
        for nm, tgt in (("fps", pick_fps(4)), ("grid", pick_grid(4)),
                        ("rand", pick_rand(4, 71 + F))):
            best, bd = 0, 1e9
            for i, r in enumerate(rows):
                dd = len(set(r["layout"]) ^ set(tgt))
                if dd < bd:
                    best, bd = i, dd
            sc[nm] = np.full(n, np.inf)
            sc[nm][best] = 0.0
        if meanE[F] is not None:
            tgt = pick_energy(4, meanE[F])
            best, bd = 0, 1e9
            for i, r in enumerate(rows):
                dd = len(set(r["layout"]) ^ set(tgt))
                if dd < bd:
                    best, bd = i, dd
            sc["energy"] = np.full(n, np.inf)
            sc["energy"][best] = 0.0
        for nm, v in sc.items():
            i = int(np.argmin(v))
            picks.setdefault(nm, []).append((F, i))

    # ---------------------------------------------------------------- 评估
    out = {"folds": folds, "method": {}, "sig": {}, "cost": {}}
    print("\n  %-10s %7s %8s %8s %8s %8s %8s" % ("方法", "前向", "共模", "差模(选)", "差模(未见)", "零均值", "名义代价"))
    acc_store = {}
    for nm, pf in picks.items():
        acc = {a: [] for a in AXES}
        idxs, i0 = [], None
        for F, i in pf:
            rows = FIN[F]["rows"]
            r = rows[i]
            nom_all = [x["D"]["nom"]["err"] for x in rows]
            i_nom = int(np.argmin(nom_all))
            if nm == "nomopt":
                i0 = i_nom
            r0 = rows[i_nom]
            T, T0 = r["T"], r0["T"]
            idxs.append(i)
            acc["nom"].append(arr(T["nom"]["per_sub"]) - arr(T0["nom"]["per_sub"]))
            for a, grp in (("common", "whole"), ("diff_sel", "sel"),
                           ("diff_unseen", "unseen"), ("zeromean", "zm")):
                if grp == "whole":
                    k1 = [k for k in E69[F][i]["T"] if k.startswith("sh")]
                    k0 = [k for k in E69[F][i_nom]["T"] if k.startswith("sh")]
                    a1, b1 = sub(E69[F][i]["T"], k1), sub(E69[F][i_nom]["T"], k0)
                else:
                    # 注意：pkey 含区号，不同候选的条件名不同 ⇒ 必须各取各的 key
                    k1 = [k for k in T if T[k].get("group") == grp]
                    k0 = [k for k in T0 if T0[k].get("group") == grp]
                    if not k1 or not k0:
                        continue
                    a1, b1 = sub(T, k1), sub(T0, k0)
                if a1 is None or b1 is None:
                    continue
                acc[a].append(a1 - b1)          # 逐受试者差向量（contrast 需要）
        rec = {a: (float(np.nanmean(np.concatenate(v))) if v else None) for a, v in acc.items()}
        rec["per_fold"] = {a: [float(np.nanmean(x)) for x in v] for a, v in acc.items()}
        rec["idx"] = idxs
        rec["n_fold"] = len(folds)
        out["method"][nm] = rec
        acc_store[nm] = acc
        print("  %-10s %7s %+8.3f %+8.3f %+8.3f %+8.3f %+8.3f"
              % (nm, {"nomopt": 0, "diffrob3": 3, "diffrob6": 6, "plainrob": 2,
                      "rob6": 6, "rob12": 12}.get(nm, 0),
                 *(x if x is not None else np.nan for x in
                   (rec["common"], rec["diff_sel"], rec["diff_unseen"], rec["zeromean"],
                    rec["nom"]))))

    out["cost"] = {"nomopt": 0, "diffrob3": 3, "diffrob6": 6, "plainrob": 2,
                   "rob6": 6, "rob12": 12, "fps": 0, "grid": 0, "rand": 0, "energy": 0}

    # ---------------------------------------------------------------- 显著性
    print("\n== 折为随机效应的显著性（MDD m=4 轴 × 10 方法 = 40）==")
    print("  %-10s %-12s %7s %8s %8s %14s %s"
          % ("方法", "轴", "Δ", "se_re", "MDD_re", "CI95", "判"))
    for nm in ("diffrob3", "diffrob6", "plainrob", "rob6", "rob12", "fps", "grid", "rand", "energy"):
        for a in AXES:
            v = acc_store.get(nm, {}).get(a) or []
            if len(v) < 3:
                out["sig"]["%s|%s" % (nm, a)] = {
                    "label": "%s|%s" % (nm, a),
                    "mu": float(np.nanmean(np.concatenate(v))) if v else None,
                    "per_fold": [float(np.nanmean(x)) for x in v], "n_fold": len(v),
                    "se_re": None, "mdd_re": None, "pass_re": False, "note": "n_fold<3"}
                continue
            c = SG.contrast(v, 40, "%s|%s" % (nm, a))
            out["sig"]["%s|%s" % (nm, a)] = c
            print("  %-10s %-12s %+7.3f %8.3f %8.3f  [%+0.2f,%+0.2f]  %s"
                  % (nm, a, c["mu"], c["se_re"], c["mdd_re"],
                     c["ci_cluster"][0], c["ci_cluster"][1],
                     "PASS" if c["pass_re"] else "-"))

    tmp = os.path.join(DEST, "ALG71.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(DEST, "ALG71.json"))
    print("\nsaved ALG71.json")


if __name__ == "__main__":
    main()
