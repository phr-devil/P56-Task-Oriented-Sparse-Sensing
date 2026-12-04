# -*- coding: utf-8 -*-
r"""R70 · 上下文实验分析（任务 2 + 任务 3）。

输入 CTX70_f{F}_k{k}.json。输出 CTXANA70.json + 终端表。

六节：
  §1 阶数曲线 Δ(f)：f = 被移动区域占比
  §2 可加性：Σ singles vs whole，分方向、分布局、两端
  §3 协议效度：按 whole（共模）排序 与 按 f=1/2（差模）排序是否一致
  §4 逐区敏感度的上下文依赖（"空间冗余"假说 vs R69 的"能量"假说）
  §5 二阶/高阶残差：整布局损伤 − 一阶可加预测
  §6 两参数聚合器的布局不交叠预测力
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DEST = os.path.join(HERE, "r62_out")


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_ctx(k):
    out = {}
    for n in sorted(os.listdir(DEST)):
        m = re.match(r"CTX70_f(\d+)_k%d\.json$" % k, n)
        if m:
            out[int(m.group(1))] = jl(os.path.join(DEST, n))
    return out


def pct(x, nom):
    return (x - nom) / nom * 100.0


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok]))
    rb = np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def r2(y, yh):
    y, yh = np.asarray(y, float), np.asarray(yh, float)
    ok = np.isfinite(y) & np.isfinite(yh)
    y, yh = y[ok], yh[ok]
    return float(1 - np.sum((y - yh) ** 2) / max(1e-12, np.sum((y - y.mean()) ** 2)))


# ---------------------------------------------------------------- 抽取
def struct_kind(lay, S):
    """复现 r70_lib.conds_for 的 order（按行稳定排序），判定 alt / blk / other。

    注意：JSON 序列化丢掉了 meta 里的 "alt"/"blk" 标签，只能从 S 反推。
    """
    lay = [int(r) for r in lay]
    rows = np.array([divmod(r, 6)[0] for r in lay])
    order = [lay[i] for i in np.argsort(rows, kind="stable")]
    alt = sorted(order[0::2])
    blk = sorted(order[:max(2, len(lay) // 2)])
    S = sorted(int(x) for x in S)
    if S == alt:
        return "alt"
    if S == blk:
        return "blk"
    return "other"


def rows_of(ctx, k):
    """单布局 × 单端 的记录。"""
    R = []
    for F, d in ctx.items():
        for b in d["bases"]:
            lay = [int(x) for x in b["layout"]]
            for side in ("D", "T", "U", "UT"):
                if side not in b:
                    continue
                blk = b[side]
                nom = blk["nom"]["err"]
                rec = {"fold": F, "layout": lay, "side": side, "k": k,
                       "nom": nom, "multi": bool(b.get("multi"))}
                sing = {}
                for key, v in blk.items():
                    if v["kind"] == "single" and v["S"]:
                        r = int(v["S"][0])
                        sing.setdefault(r, {})[v["dir"]] = pct(v["err"], nom)
                rec["single"] = sing
                for key, v in blk.items():
                    if v["kind"] == "whole":
                        rec["whole_" + v["dir"]] = pct(v["err"], nom)
                    elif v["kind"] == "subset":
                        rec.setdefault("sub", []).append(
                            (v["m"], v["dir"], pct(v["err"], nom)))
                        rec.setdefault("subS", []).append((v["S"], v["dir"],
                                                           pct(v["err"], nom)))
                    elif v["kind"] == "structured":
                        rec.setdefault("str", []).append(
                            (v.get("m") or len(v["S"]), v["dir"], pct(v["err"], nom),
                             struct_kind(lay, v["S"])))
                    elif v["kind"] == "partial":
                        rec.setdefault("sub", []).append(
                            (len(v["S"]), v["dir"], pct(v["err"], nom)))
                        rec.setdefault("part", []).append((key, v["dir"], pct(v["err"], nom),
                                                          v["S"]))
                    elif v["kind"] in ("unseen", "partial"):
                        rec.setdefault("uns", []).append((key, v["dir"], pct(v["err"], nom)))
                R.append(rec)
    return R


def main():
    ks = [12]
    ctx = {k: load_ctx(k) for k in ks if load_ctx(k)}
    k = max(ctx) if ctx else 12
    ctx = ctx[k]
    R = rows_of(ctx, k)
    out = {"k": k, "n_layout_side": len(R)}
    print("== 数据：k=%d，%d 个 (布局×端) 记录，%d 折，%d 个不同布局 =="
          % (k, len(R), len(ctx), len(set(tuple(r["layout"]) for r in R))))

    # ---------------- §1 阶数曲线 ----------------
    print("\n== §1 阶数曲线 Δ(f)：被移动区域占比 f → 相对标称的变化（%）==")
    print("  f        n     D均值    T均值     alt      blk     （括号内为 T 侧）")
    curve = {}
    for side in ("D", "T"):
        for mm in sorted(set(m for r in R if r["multi"] for (m, d, v) in r.get("sub", []))):
            vals = [v for r in R if r["side"] == side for (m, d, v) in r.get("sub", []) if m == mm]
            curve[(side, mm)] = vals
    ms = sorted(set(m for (s, m) in curve))
    for mm in ms:
        print("  %-6.3f %4d %8s %8s"
              % (mm / k, min(len(curve[("D", mm)]), len(curve[("T", mm)])),
                 "%+0.3f" % np.mean(curve[("D", mm)]), "%+0.3f" % np.mean(curve[("T", mm)])))
    alt = {s: [v for r in R if r["side"] == s for (m, d, v, key) in r.get("str", [])
               if "alt" in str(key)] for s in ("D", "T")}
    blkv = {s: [v for r in R if r["side"] == s for (m, d, v, key) in r.get("str", [])
                if "blk" in str(key)] for s in ("D", "T")}
    wh = {s: [max(r["whole_up"], r["whole_dn"]) for r in R
              if r["side"] == s and "whole_up" in r and "whole_dn" in r]
          for s in ("D", "T")}
    for s in ("D", "T"):
        print("  --- %s 侧：单区 f=1/%d %+0.3f | alt(f≈1/2) %+0.3f | blk(f=1/2) %+0.3f | whole(f=1) %+0.3f"
              % (s, k,
                 np.mean([v for r in R if r["side"] == s
                          for d in r.get("single", {}).values() for v in d.values()]
                         or [np.nan]),
                 np.mean(alt[s]), np.mean(blkv[s]), np.mean(wh[s])))
    out["curve"] = {("%s|m%d" % (s, m)): float(np.mean(curve[(s, m)]))
                    for (s, m) in curve}
    out["curve"]["D|whole"] = float(np.mean(wh["D"]))
    out["curve"]["T|whole"] = float(np.mean(wh["T"]))
    out["alt_mean"] = {s: float(np.mean(alt[s])) for s in ("D", "T")}
    out["blk_mean"] = {s: float(np.mean(blkv[s])) for s in ("D", "T")}

    # ---------------- §2 可加性 ----------------
    print("\n== §2 可加性：Σ 单区 vs 整布局（同一布局标称为分母）==")
    print("  侧  方向   n   Σsingles   whole   比值    corr(Σ,whole)  ρ(Σ,whole)")
    add = {}
    for side in ("D", "T"):
        for d in ("up", "dn"):
            xs, ys = [], []
            for r in R:
                if r["side"] != side or ("whole_" + d) not in r:
                    continue
                s = [v[d] for v in r["single"].values() if d in v]
                if len(s) < 3:
                    continue
                xs.append(float(np.sum(s)))
                ys.append(r["whole_" + d])
            if len(xs) < 4:
                continue
            out["add_%s_%s" % (side, d)] = {"n": len(xs), "sum": float(np.mean(xs)),
                                            "whole": float(np.mean(ys)),
                                            "ratio": float(np.mean(xs) / np.mean(ys)),
                                            "corr": pearson(xs, ys), "rho": spearman(xs, ys)}
            print("  %s   %s  %3d  %+8.2f  %+7.2f  %5.2f   %+0.3f        %+0.3f"
                  % (side, d, len(xs), np.mean(xs), np.mean(ys),
                     np.mean(xs) / np.mean(ys), pearson(xs, ys), spearman(xs, ys)))

    # ---------------- §3 协议效度 ----------------
    print("\n== §3 协议效度：共模（whole）排序 vs 差模（f=1/2）排序 ==")
    for side in ("D", "T"):
        xs, ys = [], []
        for r in R:
            if r["side"] != side or "whole_up" not in r:
                continue
            half = [v for (m, d, v) in r.get("sub", []) if m == max(2, k // 2)]
            if not half:
                continue
            xs.append(max(r["whole_up"], r["whole_dn"]))
            ys.append(max(half))
        if len(xs) >= 4:
            out["proto_%s" % side] = {"n": len(xs), "rho": spearman(xs, ys),
                                     "corr": pearson(xs, ys),
                                     "rho_signed": spearman(
                                         [r["whole_up"] for r in R if r["side"] == side
                                          and "whole_up" in r],
                                         [max([v for (m, d, v) in r.get("sub", []) if m == max(2, k // 2)] or [np.nan])
                                          for r in R if r["side"] == side and "whole_up" in r])}
            print("  %s 侧 n=%d  ρ(max|whole|, max|half|) = %+0.3f   r = %+0.3f"
                  % (side, len(xs), spearman(xs, ys), pearson(xs, ys)))

    # ---------------- §4 逐区敏感度的上下文依赖 ----------------
    print("\n== §4 单区敏感度：空间冗余 vs 能量 ==")
    recs = []
    for r in R:
        if r["side"] != "D":
            continue
        lay = set(r["layout"])
        for rg, dd in r["single"].items():
            i, j = divmod(rg, 6)
            nb4 = sum(1 for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))
                      if 0 <= i + di < 12 and 0 <= j + dj < 6 and (i + di) * 6 + j + dj in lay)
            nb8 = sum(1 for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di or dj)
                      and 0 <= i + di < 12 and 0 <= j + dj < 6
                      and (i + di) * 6 + j + dj in lay)
            mind = min(abs(i - divmod(x, 6)[0]) + abs(j - divmod(x, 6)[1])
                       for x in lay if x != rg)
            for d, v in dd.items():
                recs.append({"v": v, "nb4": nb4, "nb8": nb8, "mind": mind,
                             "row": i, "col": j, "dir": 1 if d == "dn" else -1,
                             "fold": r["fold"], "layout": tuple(r["layout"])})
    V = np.array([x["v"] for x in recs])
    print("  n=%d 单区损伤：均值 %+0.3f%%  中位 %+0.3f%%  sd %.2f  正比例 %.0f%%"
          % (len(V), V.mean(), np.median(V), V.std(), 100 * np.mean(V > 0)))
    for f in ("nb4", "nb8", "mind", "row", "col"):
        xs = np.array([x[f] for x in recs], float)
        print("    corr(Δ, %-4s) = %+0.3f   ρ = %+0.3f" % (f, pearson(xs, V), spearman(xs, V)))
    out["single_stats"] = {"n": len(V), "mean": float(V.mean()),
                           "median": float(np.median(V)), "sd": float(V.std()),
                           "pos_frac": float(np.mean(V > 0))}
    for f in ("nb4", "nb8", "mind", "row", "col"):
        xs = np.array([x[f] for x in recs], float)
        out["single_stats"]["corr_" + f] = pearson(xs, V)

    # ---------------- §5 高阶残差 ----------------
    print("\n== §5 高阶残差：整布局 − 一阶可加预测 ==")
    for side in ("D", "T"):
        for d in ("up", "dn"):
            res = []
            for r in R:
                if r["side"] != side or ("whole_" + d) not in r:
                    continue
                s = [v[d] for v in r["single"].values() if d in v]
                if len(s) < 3:
                    continue
                res.append(r["whole_" + d] - float(np.sum(s)))
            if len(res) >= 4:
                out["resid_%s_%s" % (side, d)] = {"n": len(res), "mean": float(np.mean(res)),
                                                 "sd": float(np.std(res)),
                                                 "frac_neg": float(np.mean(np.array(res) < 0))}
                print("  %s %s  n=%3d  残差均值 %+7.2f  sd %6.2f  负比例 %.0f%%（负 = 次可加）"
                      % (side, d, len(res), np.mean(res), np.std(res),
                         100 * np.mean(np.array(res) < 0)))

    json.dump(out, open(os.path.join(DEST, "CTXANA70.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("\nsaved CTXANA70.json")


if __name__ == "__main__":
    main()
