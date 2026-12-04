# -*- coding: utf-8 -*-
r"""R70 · 子集抽样信噪比（协议效度的核心测量）。

问题：用 m 个区域的随机子集偏移去评价布局，测到的是"布局属性"还是"子集噪声"？

做法：CTX70 对每个 m 生成了 **两次独立随机子集**（draw 0/1），方向相同（up 或 dn）。
若两次抽取给出的布局排序一致 ⇒ 该 (m, 方向) 测的是布局；否则测的是子集。

输出：SNRA70.json
"""
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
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


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return float("nan"), int(ok.sum())
    ra = np.argsort(np.argsort(a[ok]))
    rb = np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1]), int(ok.sum())


def main():
    k = 12
    ctx = load_ctx(k)
    folds = sorted(ctx)
    print("== 子集抽样信噪比：同布局、同 m、两次独立随机子集之间的秩相关 ==")
    print("  折数 %d；布局×端 记录 %d" % (len(folds), sum(len(ctx[F]["bases"]) for F in folds)))

    # groups[(fold, layout, side, m, dir)] = [(key, pct), ...]（按 key 排序即为 draw 序）
    groups = {}
    n_rec = 0
    for F in folds:
        for b in ctx[F]["bases"]:
            lay = tuple(int(x) for x in b["layout"])
            for side in ("D", "T"):
                if side not in b:
                    continue
                blk = b[side]
                nom = blk["nom"]["err"]
                for key, v in blk.items():
                    if v["kind"] != "subset":
                        continue
                    n_rec += 1
                    groups.setdefault((F, lay, side, int(v["m"]), v["dir"]), []).append(
                        (key, (float(v["err"]) - nom) / nom * 100.0))

    out = {"k": k, "n_rec": n_rec, "by_side": {}, "pooled": {}}
    for side in ("D", "T"):
        for dr in ("up", "dn"):
            row = {}
            for m in sorted(set(key[3] for key in groups)):
                xs, ys = [], []
                for (F, lay, sd, mm, dd), g in groups.items():
                    if sd != side or dd != dr or mm != m or len(g) < 2:
                        continue
                    g = sorted(g)
                    xs.append(g[0][1])
                    ys.append(g[1][1])
                rho, n = spearman(xs, ys)
                if n:
                    row["m%d" % m] = {"rho": rho, "n": n}
            out["by_side"]["%s|%s" % (side, dr)] = row
            print("  %s %-3s " % (side, dr)
                  + "  ".join("m=%d ρ=%+0.3f(n=%d)" % (int(kk[1:]), vv["rho"], vv["n"])
                              for kk, vv in row.items()))

    print("\n  合并两端×两方向（Fisher-z 平均）:")
    for m in sorted(set(int(kk[1:]) for row in out["by_side"].values() for kk in row)):
        rs = [row["m%d" % m]["rho"] for row in out["by_side"].values()
              if "m%d" % m in row and np.isfinite(row["m%d" % m]["rho"])]
        if not rs:
            continue
        z = np.mean([np.arctanh(np.clip(r, -0.999, 0.999)) for r in rs])
        out["pooled"]["m%d" % m] = {"rho": float(np.tanh(z)), "n_pairs": len(rs),
                                    "f": m / k}
        print("    m=%2d  ρ_fisher = %+0.3f   (f=%0.2f，%d 个端×方向)"
              % (m, np.tanh(z), m / k, len(rs)))

    json.dump(out, open(os.path.join(DEST, "SNRA70.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved SNRA70.json")


if __name__ == "__main__":
    main()
