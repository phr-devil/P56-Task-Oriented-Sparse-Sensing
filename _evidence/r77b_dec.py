# -*- coding: utf-8 -*-
"""R77-B · 强非线性解码器与多粒度测量实验（严格匹配对照）。

三种解码器吃**同一个**测量矩阵 X（`r77_measure` 的输出），因此
"架构差异"与"测量信息差异"被分开：

- `ridge`：闭式岭（线性），α 由**严格内层**选（只在内层训练主体上）
- `mlp`  ：独立 MLP（非线性，逐帧向量解码）
- `cnn`  ：独立卷积解码器，吃 `r77_measure.to_field` 的**无损多通道场**

铁律
----
1. 每个解码器先与**零信息基线**比：若增益 < 0.5 px，就不能称"强对照"。
2. C-R（同区域数）/ C-S（同标量预算）分开报，`full` 在 B=12 时**不可行**
   （需 224 个读数），不得强行编进等预算比较。
3. C-A 在等面积固定分区下与 C-R 重合，不重复跑。
4. 测量算子作用于 `xn`（log1p 标准化场）⇒ `region_mean` 是**标准化对数压力的均值**，
   不是物理平均压力（`meta["source"]`）。

用法
----
>>> python r77b_dec.py --decoders ridge,mlp --workers 4
>>> python r77b_dec.py --decoders cnn --kinds sub2x2,region_stats,full --workers 3
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r77_measure as M            # noqa: E402
import r77_stats as ST             # noqa: E402
import r77_train as T              # noqa: E402

DEST = os.path.join(HERE, "r62_out")
CACHE = os.path.join(HERE, "r77b_dec_cache")
KS_DEFAULT = (3, 4, 6, 8, 12, 24)
KS_FULL = (4, 8, 12)


def kind_ks(kind, ks):
    return KS_FULL if kind == "full" else tuple(k for k in ks if k <= 24)


def cell(job):
    """一组：一个 fold × 一个 kind × 一组 k × 一组解码器。

    Data/prep 每次作业只加载一次（890 MB），内部按 k 循环；
    每个 (kind, k, fold) 仍单独缓存，续跑时逐 k 跳过。
    """
    fold, kind, ks, decoders, seed, threads = job
    import torch
    torch.set_num_threads(threads)
    import r56_lib as L
    import r77_prep as PR

    os.makedirs(CACHE, exist_ok=True)
    todo = [int(k) for k in ks
            if not os.path.exists(os.path.join(CACHE, "%s_k%d_f%d.json" % (kind, int(k), fold)))]
    if not todo:
        return [json.load(open(os.path.join(CACHE, "%s_k%d_f%d.json" % (kind, int(k), fold)),
                               encoding="utf-8")) for k in ks]

    ds = L.Data()
    tr, te = ds.folds(5, 0)[fold]
    prep = PR.fit_from_ds(ds, tr, fold, "outer_train")
    xn_tr = prep.apply_idx(ds.P, tr)
    xn_te = prep.apply_idx(ds.P, te)
    Ytr = T.impute_targets(ds.J[tr] / T.DIAG, ds.V[tr], T.prior_targets(ds, tr))
    Vtr, Vte = ds.V[tr], ds.V[te]
    zero = _zero_info(ds, tr, te)

    outs = []
    for k in todo:
        layout = np.argsort(-prep.meanE)[:int(k)].tolist()
        Xtr, mtr = M.measure(xn_tr, layout, kind, source="xn")
        Xte, mte = M.measure(xn_te, layout, kind, source="xn")
        rows = []
        for name in decoders:
            t0 = time.time()
            if name == "ridge":
                alpha, atab = T.strict_alpha(ds, tr, fold, kind, layout)
                dec = T.Ridge(alpha).fit(Xtr, Ytr)
                pred = dec.predict(Xte)
                extra = {"alpha": alpha, "alpha_inner": atab}
            elif name == "mlp":
                dec = T.MLP(seed=seed, epochs=150, hidden=256)
                dec.fit(Xtr, Ytr, Vtr)
                pred = dec.predict(Xte)
                extra = {}
            elif name == "cnn":
                Ftr, m1 = M.to_field(Xtr, mtr, fill=prep.x0)
                Fte, m2 = M.to_field(Xte, mte, fill=prep.x0)
                Ftr = np.concatenate([Ftr, m1], 1).astype(np.float32)
                Fte = np.concatenate([Fte, m2], 1).astype(np.float32)
                dec = T.CNN(seed=seed, epochs=30, bs=128, ch=Ftr.shape[1])
                dec.fit(Ftr, Ytr, Vtr)
                pred = dec.predict(Fte)
                extra = {"in_channels": int(Ftr.shape[1])}
            elif name in ("gcnn", "gridcnn"):
                # 区域格卷积：只对区域级测量无损（full 不用）
                Gtr = M.to_grid(Xtr, mtr, fill=0.0)
                Gte = M.to_grid(Xte, mte, fill=0.0)
                dec = T.GridCNN(seed=seed, epochs=120, bs=256)
                dec.fit(Gtr, Ytr, Vtr)
                pred = dec.predict(Gte)
                extra = {"in_channels": int(Gtr.shape[1])}
            else:
                raise ValueError(name)
            e = T.frame_err_px(pred, ds.J[te], ds.V[te])
            err, sm = T.subject_equal_error(e, ds.sid[te])
            rows.append({"decoder": name, "err_px": err, "gain_vs_zero": zero - err,
                         "by_subject": sm, "seconds": round(time.time() - t0, 1), **extra})
        out = {"fold": fold, "kind": kind, "k": int(k), "layout": layout,
               "zero_info_px": zero, "source": "xn",
               "cost": {kk: vv for kk, vv in mtr.items() if not kk.startswith("_")},
               "rows": rows}
        with open(os.path.join(CACHE, "%s_k%d_f%d.json" % (kind, int(k), fold)),
                  "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        outs.append(out)
        print("   done %s k=%d f%d" % (kind, int(k), fold), flush=True)

    for k in ks:
        if int(k) not in todo:
            outs.append(json.load(open(os.path.join(CACHE, "%s_k%d_f%d.json" % (kind, int(k), fold)),
                                      encoding="utf-8")))
    return outs


def _zero_info(ds, tr, te):
    p = T.prior_targets(ds, tr)
    pred = np.broadcast_to(p[None], (len(te), 14, 2))
    e = T.frame_err_px(pred, ds.J[te], ds.V[te])
    return T.subject_equal_error(e, ds.sid[te])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--kinds", default="point,region_mean,sub2x2,region_stats,full")
    ap.add_argument("--ks", default="3,4,6,8,12,24")
    ap.add_argument("--decoders", default="ridge,mlp")
    ap.add_argument("--skip-full-for", default="cnn,gcnn,gridcnn",
                    help="格/场卷积对 full 不适用（格表示有损），自动跳过")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--merge", action="store_true",
                    help="把本阶段结果合并进 R77B_DECODERS.json（保留其它阶段）")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="不计算，只从 r77b_dec_cache 重新汇总（改口径后reuse）")
    a = ap.parse_args()

    ks = tuple(int(x) for x in a.ks.split(","))
    kinds = a.kinds.split(",")
    decs = a.decoders.split(",")
    folds = [int(x) for x in a.folds.split(",")]
    skip = set(a.skip_full_for.split(","))
    jobs = []
    for f in folds:
        for kd in kinds:
            ds_ = [d for d in decs if not (kd == "full" and d in skip)]
            if not ds_:
                continue
            jobs.append((f, kd, kind_ks(kd, ks), ds_, a.seed, a.threads))
    print("groups:", len(jobs), "cells:", sum(len(j[2]) for j in jobs),
          "decoders:", decs, flush=True)

    res = []
    if a.aggregate_only:
        seen = set()
        for f in folds:
            for kd in kinds:
                for k in kind_ks(kd, ks):
                    cp = os.path.join(CACHE, "%s_k%d_f%d.json" % (kd, int(k), f))
                    if os.path.exists(cp):
                        with open(cp, encoding="utf-8") as fh:
                            res.append(json.load(fh))
                        seen.add(cp)
        print("aggregate-only: loaded", len(res), "cached cells", flush=True)
    elif a.workers <= 1:
        for j in jobs:
            res.extend(_safe(j))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(_safe, j): j for j in jobs}
            for i, fu in enumerate(as_completed(futs), 1):
                rs = fu.result()
                for r in rs:
                    if "error" not in r:
                        best = max(r["rows"], key=lambda x: x["gain_vs_zero"])
                        print("[%d/%d] %s k=%d f%d zero=%.2f best=%s %.2f px"
                              % (i, len(jobs), r["kind"], r["k"], r["fold"],
                                 r["zero_info_px"], best["decoder"], best["err_px"]), flush=True)
                res.extend(rs)

    good = [r for r in res if "error" not in r]
    bad = [r for r in res if "error" in r]
    for b in bad:
        print("ERR", b.get("tag"), b["error"][-500:], flush=True)

    out = aggregate(good, decs, kinds, ks)
    p = os.path.join(DEST, a.out or "R77B_DECODERS.json")
    if a.merge and os.path.exists(p):
        old = json.load(open(p, encoding="utf-8"))
        out = merge(old, out)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", p)


def _safe(j):
    try:
        return cell(j)
    except Exception:
        return [{"tag": "%s_k%s_f%d" % (j[1], j[2], j[0]),
                 "error": traceback.format_exc()[-800:]}]


def aggregate(cells, decs, kinds, ks):
    by = {}
    for c in cells:
        for r in c["rows"]:
            by.setdefault(r["decoder"], {}).setdefault(c["kind"], {}).setdefault(
                str(c["k"]), []).append({"fold": c["fold"], "err": r["err_px"],
                                         "gain": r["gain_vs_zero"],
                                         "by_subject": r["by_subject"],
                                         "zero": c["zero_info_px"],
                                         "n_readouts": c["cost"]["n_readouts"],
                                         "support": c["cost"]["actual_support_px"]})
    curves_cr, curves_cs, rows = {}, {}, []
    for d, dk in by.items():
        for kind, dks in dk.items():
            for k, lst in dks.items():
                errs = np.array([x["err"] for x in lst])
                gains = np.array([x["gain"] for x in lst])
                nr = lst[0]["n_readouts"]
                sp = lst[0]["support"]
                curves_cr.setdefault("%s|%s" % (kind, d), {})[k] = {
                    "mean": float(errs.mean()), "sd": float(errs.std(ddof=1))
                    if len(errs) > 1 else 0.0, "n_folds": len(lst),
                    "mean_gain_vs_zero": float(gains.mean()),
                    "n_readouts": nr, "support_px": sp}
                curves_cs.setdefault("%s|%s" % (kind, d), {})[str(nr)] = {
                    "err_px": float(errs.mean()), "k": int(k),
                    "support_px": sp}
                rows.append({"decoder": d, "kind": kind, "k": int(k),
                             "n_readouts": nr, "support_px": sp,
                             "err_px": float(errs.mean()),
                             "sd_across_folds": float(errs.std(ddof=1)) if len(errs) > 1 else 0.0,
                             "mean_gain_vs_zero": float(gains.mean()),
                             "zero_info_px": float(np.mean([x["zero"] for x in lst]))})
    # 配对：同 fold 上 ridge vs mlp / mlp vs cnn（同 kind 同 k）
    paired = {}
    for kind in {r["kind"] for r in rows}:
        for k in {r["k"] for r in rows if r["kind"] == kind}:
            for a_, b_ in (("ridge", "mlp"), ("mlp", "cnn"), ("ridge", "cnn")):
                ka = by.get(a_, {}).get(kind, {}).get(str(k))
                kb = by.get(b_, {}).get(kind, {}).get(str(k))
                if not ka or not kb:
                    continue
                fa = {x["fold"]: x["by_subject"] for x in ka}
                fb = {x["fold"]: x["by_subject"] for x in kb}
                dif = []
                for f in sorted(set(fa) & set(fb)):
                    common = sorted(set(fa[f]) & set(fb[f]))
                    if common:
                        dif.append([fa[f][s] - fb[f][s] for s in common])
                if not dif:
                    continue
                flat = np.concatenate([np.asarray(x) for x in dif])
                paired["%s_k%d" % (kind, k)] = paired.setdefault("%s_k%d" % (kind, k), {})
                paired["%s_k%d" % (kind, k)]["%s_minus_%s" % (a_, b_)] = {
                    "mean_px": float(flat.mean()), "n": int(len(flat)),
                    "ci": ST.bootstrap_ci(flat),
                    "p_t": ST.paired_test(flat, test="t")["p"]}

    # 配对：同解码器、同 k，**不同测量算子**之间的比较（§5 的核心对比：
    # 区域数相同、读数不同 ⇒ 只有粒度在变，没有布局/预算混淆）
    kindpair = {}
    for d_, dk in by.items():
        kinds_have = sorted(dk)
        for k in sorted({k2 for kd in dk.values() for k2 in kd}, key=int):
            for i in range(len(kinds_have)):
                for j in range(i + 1, len(kinds_have)):
                    ka = dk[kinds_have[i]].get(str(k))
                    kb = dk[kinds_have[j]].get(str(k))
                    if not ka or not kb:
                        continue
                    fa = {x["fold"]: x["by_subject"] for x in ka}
                    fb = {x["fold"]: x["by_subject"] for x in kb}
                    dif = []
                    for f in sorted(set(fa) & set(fb)):
                        common = sorted(set(fa[f]) & set(fb[f]))
                        if common:
                            dif.append([fa[f][s] - fb[f][s] for s in common])
                    if not dif:
                        continue
                    flat = np.concatenate([np.asarray(x) for x in dif])
                    kindpair["%s|%s_minus_%s_k%s" % (
                        d_, kinds_have[i], kinds_have[j], k)] = {
                        "mean_px": float(flat.mean()), "n": int(len(flat)),
                        "ci": ST.bootstrap_ci(flat),
                        "p_t": ST.paired_test(flat, test="t")["p"],
                        "p_wilcox": ST.paired_test(flat, test="wilcox")["p"],
                        "n_folds": len(dif)}
    return {"version": "r77b-dec-v1", "source": "xn", "kinds": list(kinds),
            "ks": list(ks), "decoders": list(decs),
            "curves_cr": curves_cr, "curves_cs": curves_cs,
            "rows": rows, "paired": paired, "kind_paired": kindpair,
            "cs_notes": M.plan("C-S", 12),
            "definitions": {
                "curves_cr": "C-R 同区域数（布局 = 训练折能量 top-k，各算子共用同一布局）",
                "curves_cs": "C-S 同标量预算（每算子取 floor(B/per) 个区；full 在 B=12 不可行）",
                "zero_info": "只用训练折均值姿态的误差，衡量解码器是否真的从测量学到东西",
                "source": "测量作用于 log1p 标准化场 xn；region_mean 是标准化对数压力的均值",
                "ca_note": "等面积固定分区下 C-A 与 C-R 重合，不重复做",
            }}


def merge(old, new):
    """合并两个阶段（如 ridge/mlp 与 cnn）的结果。"""
    o = dict(old)
    o["rows"] = {(r["decoder"], r["kind"], r["k"]): r for r in old.get("rows", [])}
    for r in new.get("rows", []):
        o["rows"][(r["decoder"], r["kind"], r["k"])] = r
    o["rows"] = list(o["rows"].values())
    for key in ("curves_cr", "curves_cs", "paired"):
        o.setdefault(key, {})
        for k2, v in new.get(key, {}).items():
            if isinstance(v, dict) and k2 in o[key] and isinstance(o[key][k2], dict):
                o[key][k2].update(v)
            else:
                o[key][k2] = v
    o["decoders"] = sorted({r["decoder"] for r in o["rows"]})
    o["kinds"] = sorted({r["kind"] for r in o["rows"]})
    o["ks"] = sorted({r["k"] for r in o["rows"]})
    o["version"] = "r77b-dec-v1"
    return o


if __name__ == "__main__":
    main()
