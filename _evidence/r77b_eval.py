# -*- coding: utf-8 -*-
"""R77-B · 拓扑 × 预处理受控实验评价。

回答四个问题（§3）：
1. 全局归一化对历史结果的实际影响（L0 vs L1，同一拓扑同一流程，只差 mu/sd）
2. 正确人体拓扑是否优于错误索引结构（L1 vs A1）
3. 有链是否优于无链（A1 vs I1）
4. 拓扑作用是否集中在低预算 / 真实远端；是否存在父节点误差传播

所有比较都是**配对**的：同一 fold、同一 seed、同一布局、同一批测试帧。

统计口径：主体等权欧氏误差（先按主体取均值再等权平均），配对差用
`r77_stats.paired`，CI 用主体级 bootstrap，多重比较用 Holm。
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r77_semantics as SEM        # noqa: E402
import r77_stats as ST             # noqa: E402
import r77_train as T              # noqa: E402
import r77b_train as BT            # noqa: E402

DEST = os.path.join(HERE, "r62_out")
CKPT = os.path.join(HERE, "r77b_ckpt")
KS = (4, 8, 12, 24)
LAYOUT_SEEDS = {"energy": None, "randA": 11, "randB": 12}


def layouts_for(k, meanE):
    out = {"energy": np.argsort(-meanE)[:k].tolist()}
    for nm, sd in LAYOUT_SEEDS.items():
        if sd is None:
            continue
        rng = np.random.RandomState(sd + k)
        out[nm] = sorted(rng.choice(72, k, replace=False).tolist())
    return out


def load_model(variant, fold, seed, device="cpu"):
    import torch
    import r63_japi3 as J3
    p = os.path.join(CKPT, "%s_f%d_s%d.pt" % (variant, fold, seed))
    if not os.path.exists(p):
        return None
    cfg = BT.VARIANTS[variant]
    net = J3.JAPI(w=32, ablate="ionly", rgrid=3, topo=cfg["topo"])
    net.refine = False
    net.load_state_dict(torch.load(p, map_location="cpu"))
    net.to(device)
    net.eval()
    for q in net.parameters():
        q.requires_grad_(False)
    return net


def field_from_xn(xn, layout, x0):
    """由**已缓存**的标准化场直接造模型输入（省掉每批重复 log/归一化）。

    与 `r77_train.field_batch` 逐位等价：v = xn*keep + x0*(1-keep)。
    """
    import torch
    import r55_sparse as SP
    n = xn.shape[0]
    rr = np.zeros((n, SP.NRG), np.float32)
    rr[:, [int(r) for r in layout]] = 1.0
    keep = np.take(rr, SP.RID, axis=1)              # (n,R,C) 区域掩码
    v = xn * keep + x0 * (1.0 - keep)
    inp = np.stack([v, keep], 1).astype(np.float32)
    return torch.from_numpy(inp), torch.from_numpy(rr)


def predict_xn(net, xn, prep, layout, bs=1024):
    """在已缓存的标准化场上预测；批量推理，避免逐批重算预处理。"""
    import torch
    dev = next(net.parameters()).device
    prior = torch.from_numpy((prep.prior / T.DIAG).astype(np.float32)).to(dev)
    out = []
    with torch.no_grad():
        for s in range(0, len(xn), bs):
            x, rr = field_from_xn(xn[s:s + bs], layout, prep.x0)
            x, rr = x.to(dev), rr.to(dev)
            y, _l, _w, _ = net(x, rr.sum(1) / 72.0, rr, prior)
            out.append(y.detach().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def eval_one(ds, net, prep, idx, layout):
    pred = T.predict_japi(net, ds, idx, prep, layout)
    e = T.frame_err_px(pred, ds.J[idx], ds.V[idx])
    return pred, e


def per_joint(e):
    """逐关节主体等权误差（14 个官方名）。"""
    return {SEM.JOINT_NAMES[j]: float(np.nanmean(e[:, j])) for j in range(14)}


def distal_share(e):
    """真远端（双踝 + 双腕）在**总平方误差**中的占比。"""
    sq = np.nan_to_num(e) ** 2
    tot = sq.sum()
    if tot <= 0:
        return float("nan")
    return float(sq[:, SEM.DISTAL_TRUE].sum() / tot)


def parent_corr(e, edges):
    """父子关节误差的逐帧相关（解剖边）。正值 = 误差同向传播。"""
    rows = {}
    n = len(e)
    for c, p, kind in edges:
        ci, pi = SEM.IDX[c], SEM.IDX[p]
        a, b = e[:, ci], e[:, pi]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 30 or np.std(a[m]) < 1e-9 or np.std(b[m]) < 1e-9:
            continue
        r = float(np.corrcoef(a[m], b[m])[0, 1])
        rows["%s<-%s" % (c, p)] = r
    # 误差传播斜率（child ~ parent），只在同一帧内回归
    sl = {}
    for c, p, kind in edges:
        ci, pi = SEM.IDX[c], SEM.IDX[p]
        a, b = e[:, ci], e[:, pi]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 30 or np.std(b[m]) < 1e-9:
            continue
        sl["%s<-%s" % (c, p)] = float(np.polyfit(b[m], a[m], 1)[0])
    return {"corr": rows, "slope": sl,
            "mean_corr": float(np.mean(list(rows.values()))) if rows else None,
            "mean_slope": float(np.mean(list(sl.values()))) if sl else None,
            "n_edges": len(rows), "n_frames": int(n)}


def run_topology(ds, variants, folds, seeds, epochs_tag="", device="cpu"):
    curves = {v: {str(k): [] for k in KS} for v in variants}
    by_layout = {v: {} for v in variants}
    pj_store = {v: {str(k): [] for k in KS} for v in variants}
    dshare = {v: {str(k): [] for k in KS} for v in variants}
    prop = {v: [] for v in variants}
    per_cell = []       # 用于配对统计

    for v in variants:
        for f in folds:
            tr, te = ds.folds(5, 0)[f]
            prep = (BT.global_prep(ds, tr, f) if BT.VARIANTS[v]["prep"] == "global"
                    else T.prep_for(ds, tr, f))
            # 整个折的标准化场只算一次（原来是每批重算 log+归一化）
            xn_te = prep.apply_idx(ds.P, te)
            for s in seeds:
                net = load_model(v, f, s, device=device)
                if net is None:
                    continue
                for k in KS:
                    lays = layouts_for(k, prep.meanE)
                    for lname, lay in lays.items():
                        pred = predict_xn(net, xn_te, prep, lay)
                        e = T.frame_err_px(pred, ds.J[te], ds.V[te])
                        err, sm = T.subject_equal_error(e, ds.sid[te])
                        curves[v][str(k)].append(err)
                        by_layout[v].setdefault(lname, {}).setdefault(str(k), []).append(err)
                        per_cell.append({"variant": v, "fold": f, "seed": s, "k": k,
                                         "layout_name": lname, "layout": lay,
                                         "err_px": err, "by_subject": sm,
                                         "subject_ids": sorted(sm.keys())})
                        if lname == "energy":
                            pj_store[v][str(k)].append(per_joint(e))
                            dshare[v][str(k)].append(distal_share(e))
                # 父节点传播：只在 energy@k=8 上算，避免刷屏
                lay8 = np.argsort(-prep.meanE)[:8].tolist()
                e8 = T.frame_err_px(predict_xn(net, xn_te, prep, lay8), ds.J[te], ds.V[te])
                prop[v].append(parent_corr(e8, SEM.ANATOMICAL_EDGES))

    summary = {"curves": {v: {k: _agg(x) for k, x in d.items()} for v, d in curves.items()},
               "by_layout": {v: {ln: {k: _agg(x) for k, x in d2.items()}
                                 for ln, d2 in d1.items()} for v, d1 in by_layout.items()},
               "per_joint": {v: {k: _agg_dict(x) for k, x in d.items()}
                             for v, d in pj_store.items()},
               "distal_share": {v: {k: _agg(x) for k, x in d.items()}
                                for v, d in dshare.items()},
               "parent_propagation": {v: _agg_prop(x) for v, x in prop.items()},
               "n_runs": {v: len({(c["fold"], c["seed"]) for c in per_cell if c["variant"] == v})
                          for v in variants}}
    return summary, per_cell


def _agg(x):
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if a.size == 0:
        return None
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "n": int(a.size), "min": float(a.min()), "max": float(a.max())}


def _agg_dict(x):
    if not x:
        return None
    keys = x[0].keys()
    return {k: _agg([d[k] for d in x]) for k in keys}


def _agg_prop(x):
    if not x:
        return None
    mc = [p["mean_corr"] for p in x if p["mean_corr"] is not None]
    ms = [p["mean_slope"] for p in x if p["mean_slope"] is not None]
    corr_by_edge = {}
    for p in x:
        for e, v in p["corr"].items():
            corr_by_edge.setdefault(e, []).append(v)
    return {"mean_corr": _agg(mc), "mean_slope": _agg(ms),
            "by_edge": {e: _agg(v) for e, v in corr_by_edge.items()},
            "n": len(x)}


def paired_tests(per_cell, pairs, layout_name="energy"):
    """配对差：同 fold + 同 seed + 同 k + 同布局名。"""
    out = {}
    idx = {}
    for c in per_cell:
        if c["layout_name"] != layout_name:
            continue
        idx[(c["variant"], c["fold"], c["seed"], c["k"])] = c
    for a, b in pairs:
        rows = []
        for (v, f, s, k), c in idx.items():
            if v != a:
                continue
            d = idx.get((b, f, s, k))
            if d is None:
                continue
            common = sorted(set(c["by_subject"]) & set(d["by_subject"]))
            if not common:
                continue
            va = np.array([c["by_subject"][x] for x in common])
            vb = np.array([d["by_subject"][x] for x in common])
            dif = va - vb
            rows.append({"fold": f, "seed": s, "k": int(k), "n_subjects": len(common),
                         "mean_diff_px": float(np.mean(dif)), "diff": dif})
        if not rows:
            continue
        flat = np.concatenate([r["diff"] for r in rows])
        by_k = {}
        for k in sorted({r["k"] for r in rows}):
            dd = np.concatenate([r["diff"] for r in rows if r["k"] == k])
            by_k[str(k)] = {"mean_px": float(dd.mean()), "n": int(len(dd)),
                            "ci": ST.bootstrap_ci(dd), "p_t": ST.paired_test(dd, test="t")["p"],
                            "p_wilcox": ST.paired_test(dd, test="wilcox")["p"]}
        out["%s_minus_%s" % (a, b)] = {
            "by_k": by_k,
            "overall": {"mean_px": float(flat.mean()) if flat.size else None,
                        "n": int(flat.size),
                        "ci": ST.bootstrap_ci(flat) if flat.size else None,
                        "p_t": (ST.paired_test(flat, test="t")["p"] if flat.size else None)},
            "definition": "正 = 前者误差更大（更差）",
            "layout_name": layout_name,
            "n_cells": len(rows),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="L0,L1,A1,I1")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="R77B_TOPO.json")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda 不可用；本进程所用 torch 无 CUDA 支持")
    import r56_lib as L

    ds = L.Data()
    vs = a.variants.split(",")
    fs = [int(x) for x in a.folds.split(",")]
    ss = [int(x) for x in a.seeds.split(",")]

    summary, cells = run_topology(ds, vs, fs, ss, device=a.device)
    pairs = [("L1", "L0"), ("A1", "L1"), ("I1", "A1"), ("A1", "I1"), ("I1", "L1")]
    tests = paired_tests(cells, pairs)
    pv = [(k, v["overall"]["p_t"]) for k, v in tests.items()
          if v["overall"]["p_t"] is not None]
    if pv:
        hol = ST.holm(pv)
        for k in tests:
            if k in hol:
                tests[k]["holm_p"] = hol[k]["p_holm"]

    out = {"version": "r77b-topo-v1",
           "variants": {v: BT.VARIANTS[v] for v in vs},
           "folds": fs, "seeds": ss, "ks": list(KS), "infer_device": a.device,
           "summary": summary, "paired_tests": tests,
           "definitions": {
               "err_px": "主体等权欧氏误差（先按主体取均值，再对主体等权平均）",
               "distal": "DISTAL_TRUE=[0,5,6,11] = 双踝+双腕，官方名 %s"
                         % [SEM.JOINT_NAMES[i] for i in SEM.DISTAL_TRUE],
               "topology_note": "anatomical 13 边中 2 条为 Thorax–Hip 代理边（spine_proxy），"
                                "不是全部直接骨段",
               "layout_policy": "energy = 训练折区域能量 top-k；randA/randB = 固定种子随机布局",
           },
           "cells": cells}
    p = os.path.join(DEST, a.out)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", p)
    for v, d in summary["curves"].items():
        print(v, {k: (round(x["mean"], 2) if x else None) for k, x in d.items()})


if __name__ == "__main__":
    main()
