# -*- coding: utf-8 -*-
r"""R71 · 四类扰动对照分析：净平移 / 几何破坏 / 信息丢失，哪个才是机制？

同一批布局（CTX 的 16 个 k=12 基准）、同一覆盖率 m=6，比较：
  partial(同向)  CTX70 的 structured(alt) —— 6 区全向上，净平移 −6 行
  partial(同向)  CTX70 的 structured(blk) —— 6 区全向上，净平移 −6 行
  zeromean       PERT71 的 zm           —— 6 区 3 上 3 下，净平移 0
  failure        PERT71 的 dm_hidden    —— 6 区丢失（预算照计）
  failure_known  PERT71 的 dm_known     —— 6 区丢失（预算不计）
  failure_1      PERT71 的 dm9_hidden   —— 1 区丢失

若 zeromean ≈ partial ⇒ 机制是"几何被破坏"，净平移无关；
若 zeromean ≪ partial ⇒ 机制是"整体被推动"；
若 failure ≫ partial ⇒ 真实失效比此前建模的"移动"严重得多，R70 的量级被低估。

输出 PERTANA71.json
"""
import glob
import json
import os
import re

import numpy as np

import r71_lib as X

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def arr(xs):
    return np.array([np.nan if x is None else float(x) for x in xs], float)


def spear(a, b):
    a, b = arr(a), arr(b)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return np.nan
    ra = np.argsort(np.argsort(a[ok]))
    rb = np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    pf = sorted(int(re.search(r"_f(\d+)\.json$", p).group(1))
                for p in glob.glob(os.path.join(DEST, "PERT71_f*.json")))
    if not pf:
        raise SystemExit("PERT71 缺失")
    P = {F: jl(os.path.join(DEST, "PERT71_f%d.json" % F)) for F in pf}
    C = {F: jl(os.path.join(DEST, "CTX70_f%d_k12.json" % F)) for F in pf}

    print("== 四类扰动对照（k=12，%d 折 × 16 布局，评估侧）==" % len(pf))

    # ---------------------------------------------------------------- §1 量级
    rec = []
    for F in pf:
        ctx = C[F]["bases"]
        prt = P[F]["rows"]
        assert len(ctx) == len(prt)
        for cb, pb in zip(ctx, prt):
            lay = [int(x) for x in cb["layout"]]
            assert lay == [int(x) for x in pb["layout"]]
            T = pb["T"]
            e0 = T["nom"]["err"]
            if e0 is None:
                continue
            d = lambda v: (v - e0) / e0 * 100
            # partial：从 CTX 取 structured(alt/blk)，方向 up
            part = []
            for k, v in cb["T"].items():
                if v.get("kind") == "structured" and v.get("dir") == "up" and v["err"] is not None:
                    part.append(d(v["err"]))
            zm = [d(v["err"]) for k, v in T.items()
                  if v.get("group") == "zeromean" and v["err"] is not None]
            fh = [d(v["err"]) for k, v in T.items()
                  if v.get("group") == "failure" and v.get("mode") == "h" and v.get("rule") in ("alt", "blk")
                  and v["err"] is not None]
            fk = [d(v["err"]) for k, v in T.items()
                  if v.get("group") == "failure" and v.get("mode") == "k" and v.get("rule") in ("alt", "blk")
                  and v["err"] is not None]
            f1 = [d(v["err"]) for k, v in T.items()
                  if v.get("group") == "failure" and v.get("rule") == "one" and v["err"] is not None]
            wh = [d(v["err"]) for k, v in cb["T"].items()
                  if v.get("kind") == "whole" and v.get("dir") == "up" and v["err"] is not None]
            if part and zm and fh:
                rec.append({"F": F, "bi": pb["bi"], "nom": e0,
                            "partial": float(np.max(part)), "zeromean": float(np.max(zm)),
                            "fail_h": float(np.max(fh)), "fail_k": float(np.max(fk)) if fk else np.nan,
                            "fail_1": float(np.max(f1)) if f1 else np.nan,
                            "whole": float(np.max(wh)) if wh else np.nan})

    g = lambda k: float(np.nanmean([r[k] for r in rec]))
    sd = lambda k: float(np.nanstd([r[k] for r in rec]))
    print("\n  §1 同覆盖率 m=6 的量级（相对标称的 %，取最差）")
    print("     %-18s %8s %8s %8s" % ("类型", "均值", "sd", "n"))
    for k, lab in (("whole", "whole 整布局"), ("partial", "partial 同向 6 区"),
                   ("zeromean", "zeromean 净零 6 区"), ("fail_h", "failure 丢 6 区"),
                   ("fail_k", "failure 丢 6 区(不计预算)"), ("fail_1", "failure 丢 1 区")):
        v = [r[k] for r in rec if np.isfinite(r[k])]
        print("     %-18s %8.2f %8.2f %8d" % (lab, np.mean(v), np.std(v), len(v)))

    pair = {}
    print("\n  §2 配对比较（同布局、同覆盖率）")
    for a, b, lab in (("zeromean", "partial", "净零 − 同向"),
                      ("fail_h", "partial", "丢失 − 同向"),
                      ("fail_h", "zeromean", "丢失 − 净零"),
                      ("fail_k", "fail_h", "不计预算 − 照计预算"),
                      ("partial", "whole", "部分同向 − 整布局")):
        dd = np.array([r[a] - r[b] for r in rec if np.isfinite(r[a]) and np.isfinite(r[b])])
        pair[lab] = {"mean": float(np.mean(dd)), "sd": float(np.std(dd)),
                     "n": int(len(dd)), "win": float(np.mean(dd > 0))}
        print("     %-22s 差 %+6.2f pp  sd %5.2f  n=%3d  为正占 %.0f%%"
              % (lab, np.mean(dd), np.std(dd), len(dd), 100 * np.mean(dd > 0)))

    # ---------------------------------------------------------------- §3 一阶/二阶
    print("\n  §3 一阶 / 二阶 / 高阶分解（CTX 的 single 与 subset）")
    dec = {"D": [], "T": []}
    for F in pf:
        for cb in C[F]["bases"]:
            for side in ("D", "T"):
                blk = cb[side]
                e0 = blk["nom"]["err"] if "nom" in blk else None
                if e0 is None:
                    continue
                sing = {}
                for k, v in blk.items():
                    if v.get("kind") == "single" and v.get("S") and v["err"] is not None:
                        sing[int(v["S"][0])] = max(
                            sing.get(int(v["S"][0]), -1e9), (v["err"] - e0) / e0 * 100)
                if not sing:
                    continue
                for k, v in blk.items():
                    if v.get("kind") != "subset" or v["err"] is None:
                        continue
                    S = [int(x) for x in v.get("S") or []]
                    if not S or any(r not in sing for r in S):
                        continue
                    obs = (v["err"] - e0) / e0 * 100
                    one = sum(sing[r] for r in S)
                    two = obs - one
                    dec[side].append({"m": len(S), "obs": obs, "one": one, "two": two})
    for side in ("D", "T"):
        rows = dec[side]
        if not rows:
            continue
        for m in sorted(set(r["m"] for r in rows)):
            sub = [r for r in rows if r["m"] == m]
            if len(sub) < 10:
                continue
            o = np.array([r["obs"] for r in sub])
            a = np.array([r["one"] for r in sub])
            b = np.array([r["two"] for r in sub])
            r2 = 1 - np.sum((o - a) ** 2) / np.sum((o - o.mean()) ** 2) if len(o) > 2 else np.nan
            print("     %s 侧 m=%2d n=%3d  实测 %+6.2f  Σ一阶 %+6.2f  二阶残差 %+6.2f  R²(一阶)=%+0.3f"
                  % (side, m, len(sub), o.mean(), a.mean(), b.mean(), r2))

    # ---------------------------------------------------------------- §4 排序一致性
    print("\n  §4 四类扰动对布局的排序是否一致（Spearman，同布局跨类型）")
    keys = ("partial", "zeromean", "fail_h", "whole")
    mat = np.zeros((len(keys), len(keys)))
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            mat[i, j] = spear([r[a] for r in rec], [r[b] for r in rec])
    print("     %-12s %s" % ("", " ".join("%9s" % k for k in keys)))
    for i, a in enumerate(keys):
        print("     %-12s %s" % (a, " ".join("%+9.3f" % mat[i, j] for j in range(len(keys)))))

    out = {"folds": pf, "rows": rec, "pair": pair,
           "decoupled": {s: dec[s][:0] for s in dec}, "order_corr": mat.tolist(),
           "order_keys": list(keys),
           "summary": {k: {"mean": g(k), "sd": sd(k),
                           "n": len([r for r in rec if np.isfinite(r[k])])}
                       for k in ("whole", "partial", "zeromean", "fail_h", "fail_k", "fail_1")}}
    tmp = os.path.join(DEST, "PERTANA71.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(DEST, "PERTANA71.json"))
    print("\nsaved PERTANA71.json")


if __name__ == "__main__":
    main()
