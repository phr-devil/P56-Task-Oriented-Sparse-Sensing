# -*- coding: utf-8 -*-
"""R77-B · C3 理论与真实模型的实证闭环。

做了什么
--------
1. 对**同一主体/同一帧/同一布局**保存名义、单区（上下文内留一）、**孤立单区**、
   联合、空布局的预测向量，据此精确计算 T05-C 的分解：
       G − ΣI_i = Σ(C_i − I_i) + J_loss + J_output
2. 检验 $|J_{output}| \\le E\\|u_S-\\sum u_i\\|$ 是否成立及松紧程度。
3. k=4 **枚举全部 16 个子集**得到 F_m，直接核对 T05-C 的尖锐中间区间
   `a+(m-1)(b-a)/(k-1) ≤ F_m ≤ min(ma,b)`（仅在单调次模前置条件成立时有效）。
   k=8/12 用预定义子集抽样。
4. C3.3 形状诊断：单调性 / 次模性 / 平均损伤曲线凹性（非等距网格用割线斜率，
   并区分"读出收益"与"扰动损伤"两个符号方向）。
5. 一阶可加代理对联合损伤的逐帧相对误差。

不做什么
--------
**不以恒等式残差接近 0 作为"理论被证实"**——恒等式是代数重写，永远成立。
真正有信息量的是：交互项有多大、符号如何、上界多紧、形状条件是否满足、
以及违反结构在哪。

用法
----
>>> python r77b_theory.py --ks 4,8,12 --workers 3
"""
import argparse
import itertools
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r77_c3 as C3                # noqa: E402
import r77_measure as M            # noqa: E402
import r77_train as T              # noqa: E402

DEST = os.path.join(HERE, "r62_out")


def field_for(pxn, layout, kind, x0):
    """把标准化场按 kind 变成模型输入场 (2,192,84)。"""
    keep = np.zeros((M.R, M.C), np.float32)
    for r in layout:
        ys, xs = M.RSLICES[int(r)]
        keep[ys, xs] = 1.0
    if kind == "full":
        v = pxn * keep + x0 * (1.0 - keep)
        return np.stack([v, keep], 0).astype(np.float32)
    X, meta = M.measure(pxn[None], list(layout), kind, source="xn")
    F, mask = M.to_field(X, meta, fill=x0)
    return np.concatenate([F[0], mask[0][:1]], 0).astype(np.float32)


def predict_layout(net, pxn, layout, kind, x0, prep, bs=512):
    """对一批标准化场用给定布局预测。"""
    import torch
    prior = torch.from_numpy((prep.prior / T.DIAG).astype(np.float32))
    rr = np.zeros((len(pxn), 72), np.float32)
    rr[:, [int(r) for r in layout]] = 1.0
    out = []
    with torch.no_grad():
        for s in range(0, len(pxn), bs):
            F = np.stack([field_for(p, layout, kind, x0) for p in pxn[s:s + bs]], 0)
            xb = torch.from_numpy(F)
            rb = torch.from_numpy(rr[s:s + bs])
            y, _l, _w, _ = net(xb, rb.sum(1) / 72.0, rb, prior)
            out.append(y.numpy())
    return np.concatenate(out).astype(np.float64)


def subsets_for(k, mode="auto", seed=0):
    """k=4 全枚举；k>4 用预定义抽样。"""
    idx = list(range(k))
    if k <= 4:
        out = []
        for m in range(k + 1):
            out += [tuple(c) for c in itertools.combinations(idx, m)]
        return out
    rng = np.random.RandomState(seed + k)
    out = set()
    out.add(())
    out.add(tuple(idx))
    for m in (1, 2, 3, k // 2):
        if m < 1 or m > k:
            continue
        cap = {1: k, 2: 24, 3: 24}.get(m, 24)
        cs = [tuple(c) for c in itertools.combinations(idx, m)]
        if len(cs) > cap:
            pick = rng.choice(len(cs), cap, replace=False)
            cs = [cs[i] for i in pick]
        out.update(cs)
    return sorted(out, key=lambda t: (len(t), t))


def run_cell(fold, k, decoder, kind, layout_name, seed, n_frames, threads, dump_dir=None):
    import torch
    torch.set_num_threads(threads)
    import r56_lib as L
    import r77_prep as PR
    import r63_japi3 as J3

    ds = L.Data()
    tr, te = ds.folds(5, 0)[fold]
    prep = PR.fit_from_ds(ds, tr, fold, "outer_train")
    if layout_name == "energy":
        layout = np.argsort(-prep.meanE)[:k].tolist()
    else:
        layout = sorted(np.random.RandomState(11 + k).choice(72, k, replace=False).tolist())
    rng = np.random.RandomState(7000 + fold)
    take = np.sort(rng.choice(len(te), size=min(n_frames, len(te)), replace=False))
    idx = te[take]
    pxn = prep.apply_idx(ds.P, idx)
    tgt = (ds.J[idx] / T.DIAG).astype(np.float64)
    vis = (ds.V[idx] > 0).astype(np.float64)
    x0 = prep.x0

    ck = os.path.join(HERE, "r77b_ckpt", "L1_f%d_s%d.pt" % (fold, seed))
    net = J3.JAPI(w=32, ablate="ionly", rgrid=3, topo="legacy")
    net.refine = False
    net.load_state_dict(torch.load(ck, map_location="cpu"))
    net.eval()
    for q in net.parameters():
        q.requires_grad_(False)

    t0 = time.time()
    preds, subs = {}, subsets_for(k)
    for A in subs:
        lay = [layout[i] for i in range(k) if i not in A]
        preds[A] = predict_layout(net, pxn, lay, kind, x0, prep)

    singles = [(i,) for i in range(k)]
    iso = {}
    for i in range(k):
        iso[(i,)] = predict_layout(net, pxn, [layout[i]], kind, x0, prep)
    p_empty = predict_layout(net, pxn, [], kind, x0, prep)

    dec = C3.decompose_t05c(preds, iso, p_empty, tgt, vis, singles)
    sq = C3.decompose(preds, tgt, vis, singles) if len(subs) >= k + 2 else None
    F = C3.subset_curve(preds, tgt, vis, singles)
    sharp = C3.sharp_interval(F, k) if k <= 4 else None
    proxy = C3.first_order_proxy(preds, tgt, vis, singles) if k >= 2 else None

    # 形状诊断
    curve_R = {}
    for m in range(0, k + 1):
        lay = layout[:m]
        y = predict_layout(net, pxn, lay, kind, x0, prep)
        curve_R[m] = C3.frame_norm(y - tgt, C3._mask(vis)).mean()
    mono = C3.monotonicity(curve_R)
    quads = []
    if k <= 4:
        for A in subs:
            for B in subs:
                if len(A) == 1 and len(B) == 1 and A != B:
                    AB = tuple(sorted(set(A) | set(B)))
                    if AB in preds:
                        Rf = lambda p: C3.frame_norm(preds[p] - tgt, C3._mask(vis)).mean()  # noqa: E731
                        quads.append({"R_0": Rf(()), "R_A": Rf(A), "R_B": Rf(B), "R_AB": Rf(AB)})
    sub = C3.submodularity(quads) if quads else None
    conc = C3.discrete_concavity({str(m): float(v) for m, v in curve_R.items()})

    rec = {"fold": fold, "k": int(k), "decoder": decoder, "measurement": kind,
           "layout_name": layout_name, "layout": layout,
           "n_frames": int(len(idx)), "n_subsets": len(subs),
           "t05c": dec, "squared": sq, "F_m": F, "sharp": sharp,
           "proxy": proxy,
           "shape": {"monotonicity": mono, "submodularity": sub,
                     "concavity": conc, "curve_R": curve_R},
           "seconds": round(time.time() - t0, 1)}

    # §7 要求保存同帧同布局下的逐子集预测，供 R77-C 复用；
    # k<=4 全枚举体量很小（float16 压缩后 <1 MB），k>4 只存汇总。
    if dump_dir and k <= 4:
        os.makedirs(dump_dir, exist_ok=True)
        keys = ["%d" % A[0] if len(A) == 1 else ",".join("%d" % i for i in A) for A in subs]
        P = np.stack([preds[A] for A in subs], 0).astype(np.float16)
        np.savez_compressed(
            os.path.join(dump_dir, "c3_f%d_k%d_%s_%s.npz" % (fold, k, kind, layout_name)),
            pred=P, subsets=np.array(keys), layout=np.array(layout, np.int32),
            frame_idx=np.asarray(idx, np.int64), target=tgt.astype(np.float16),
            visible=vis.astype(np.int8), empty=p_empty.astype(np.float16),
            iso=np.stack([iso[(i,)] for i in range(k)], 0).astype(np.float16),
            fold=fold, seed=seed)
        rec["dump"] = "c3_f%d_k%d_%s_%s.npz" % (fold, k, kind, layout_name)
    return rec


def _work(job):
    try:
        return run_cell(*job)
    except Exception:
        return {"error": traceback.format_exc()[-900:], "job": job[:5]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--ks", default="4,8,12")
    ap.add_argument("--measurements", default="full,region_mean")
    ap.add_argument("--layouts", default="energy,randA")
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=7)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="R77B_C3.json")
    ap.add_argument("--dump-dir", default="r77b_c3_preds",
                    help="k<=4 的逐子集预测存这里（供 R77-C 复用）；传空串关闭")
    a = ap.parse_args()
    folds = [int(x) for x in a.folds.split(",")]
    ks = [int(x) for x in a.ks.split(",")]
    ms = a.measurements.split(",")
    ls = a.layouts.split(",")
    # 控制规模：region_mean 只在 k=4/8 跑，randA 只在 k=4 跑
    jobs = []
    for k in ks:
        for m in ms:
            if m == "region_mean" and k > 8:
                continue
            for lname in ls:
                if lname != "energy" and k > 4:
                    continue
                for f in folds:
                    jobs.append((f, k, "japi", m, lname, a.seed, a.frames, a.threads,
                                 a.dump_dir or None))
    print("jobs:", len(jobs), flush=True)
    res = []
    if a.workers <= 1:
        for j in jobs:
            r = _work(j)
            print(r.get("fold"), r.get("k"), r.get("measurement"), r.get("layout_name"),
                  r.get("seconds"), flush=True)
            res.append(r)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(_work, j) for j in jobs]
            for i, fu in enumerate(as_completed(futs), 1):
                r = fu.result()
                if "error" in r:
                    print("ERR", r["error"][-400:], flush=True)
                else:
                    print("[%d/%d] f%d k%d %s %s %.0fs" % (
                        i, len(jobs), r["fold"], r["k"], r["measurement"],
                        r["layout_name"], r["seconds"]), flush=True)
                res.append(r)
    good = [r for r in res if "error" not in r]
    out = summarize(good)
    p = os.path.join(DEST, a.out)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", p)


def summarize(cells):
    def agg(key_path):
        vals = []
        for c in cells:
            v = c
            for kk in key_path:
                v = (v or {}).get(kk) if isinstance(v, dict) else None
            if isinstance(v, (int, float)) and np.isfinite(v):
                vals.append(float(v))
        if not vals:
            return None
        return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))
                if len(vals) > 1 else 0.0, "n": len(vals),
                "min": float(np.min(vals)), "max": float(np.max(vals))}

    table = []
    for c in cells:
        t = c["t05c"]
        table.append({
            "fold": c["fold"], "k": c["k"], "measurement": c["measurement"],
            "layout_name": c["layout_name"],
            "G": t["G"], "sum_I": t["sum_I"], "context_sum": t["context_sum"],
            "J_loss": t["J_loss"], "J_output": t["J_output"],
            "identity_residual": t["identity_residual"],
            "bound_holds": t["bound_holds"], "bound_tightness": t["bound_tightness"],
            "interaction_share": (t["J_loss"] + t["J_output"]) / t["G"] if t["G"] else None,
            "context_share": t["context_sum"] / t["G"] if t["G"] else None,
            "mono_pass": c["shape"]["monotonicity"]["pass"],
            "submodular": (c["shape"]["submodularity"]["n_submodular"]
                           if c["shape"]["submodularity"] else None),
            "submodular_n": (c["shape"]["submodularity"]["n"]
                             if c["shape"]["submodularity"] else None),
            "concavity_pass": c["shape"]["concavity"]["pass"],
            "proxy_rel_err": (c["proxy"]["mean_rel_error"] if c["proxy"] else None),
            "sharp_all_inside": (c["sharp"]["all_inside"] if c["sharp"] else None),
            "sharp_precondition": (c["sharp"]["precondition_holds"] if c["sharp"] else None),
            "n_subsets": c["n_subsets"],
        })
    by = {}
    for r in table:
        by.setdefault("%s|k%s|%s" % (r["measurement"], r["k"], r["layout_name"]), []).append(r)
    summary = {}
    for key, rows in by.items():
        summary[key] = {f: _st([r[f] for r in rows])
                        for f in ("G", "J_loss", "J_output", "context_sum",
                                  "bound_tightness", "interaction_share",
                                  "context_share", "proxy_rel_err")}
        summary[key]["identity_max_abs"] = float(max(abs(r["identity_residual"]) for r in rows))
        summary[key]["bound_all_hold"] = all(r["bound_holds"] for r in rows)
        summary[key]["mono_pass_n"] = sum(1 for r in rows if r["mono_pass"])
        summary[key]["concavity_pass_n"] = sum(1 for r in rows if r["concavity_pass"])
        summary[key]["n_cells"] = len(rows)
        sub = [r for r in rows if r["submodular_n"]]
        if sub:
            summary[key]["submodular_frac"] = float(
                sum(r["submodular"] for r in sub) / sum(r["submodular_n"] for r in sub))
    return {"version": "r77b-c3-v1", "cells": cells, "table": table,
            "summary": summary,
            "definitions": {
                "identity": "G - ΣI_i = Σ(C_i - I_i) + J_loss + J_output（欧氏损失，逐帧范数再对帧平均）",
                "J_loss": "E L(Σu_i) - Σ E L(u_i)：上下文/求和交互",
                "J_output": "E L(u_S) - E L(Σu_i)：模型输出交互；上界 E‖u_S-Σu_i‖",
                "context": "Σ(C_i - I_i)：脱离完整布局的孤立单区风险所需的上下文差异项",
                "sharp": "T05-C 尖锐区间 a+(m-1)(b-a)/(k-1) ≤ F_m ≤ min(ma,b)，仅单调次模下有效",
                "shape_sign": "单调性针对『读出收益』（R 随 k 递减）；次模性与凹性针对『扰动损伤』",
                "concavity": "非等距 k 网格用割线斜率，不用普通二阶差分",
            }}


def _st(v):
    a = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if a.size == 0:
        return None
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "n": int(a.size), "min": float(a.min()), "max": float(a.max())}


if __name__ == "__main__":
    main()
