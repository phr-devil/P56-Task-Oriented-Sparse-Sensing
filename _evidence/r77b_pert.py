# -*- coding: utf-8 -*-
"""R77-B · 统一扰动与可靠性实验（用修复后的观测契约）。

两个解码器**消费同一个合法观测对象**的同一份读数：
- `japi`（L1 训练好的模型，吃 2 通道场）
- `mlp` （独立非线性，吃 224k 维"逐槽 canonical 读数" + 位置元数据）

位置元数据编码（不泄漏）：每槽给 (row, col) 与一个 `pos_known` 标志。
`pos_known=1` 时坐标是**实际**位置；`pos_known=0` 时坐标填**名义**位置
（模型本来就知道名义布局），于是模型可以学到"没被告知就别用坐标"。
这使已知/未知偏移的差别**只有**元数据，读数逐位相同（`r77_contract.shift_readings_identical`）。

核心问题（§6，检验 R72 的两条发现）
1. 缺测与位移的损伤排序是否依赖解码器？
2. 零均值位移与同向位移的损伤排序是否依赖解码器？

用法
----
>>> python r77b_pert.py --ks 4,8 --workers 3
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

import r77_contract as CT          # noqa: E402
import r77_measure as M            # noqa: E402
import r77_stats as ST             # noqa: E402
import r77_train as T              # noqa: E402
import r77b_train as BT            # noqa: E402

DEST = os.path.join(HERE, "r62_out")
AREA = M.AREA

PRESETS = [
    ("normal", {"cond": "normal"}),
    ("shift_common_known", {"cond": "shift_known", "dr": 1, "dc": 0}),
    ("shift_common_unknown", {"cond": "shift_unknown", "dr": 1, "dc": 0}),
    ("shift_zeromean_known", {"cond": "shift_known", "jitter": "zeromean"}),
    ("shift_zeromean_unknown", {"cond": "shift_unknown", "jitter": "zeromean"}),
    ("loss_known", {"cond": "loss_known"}),
    ("loss_unknown", {"cond": "loss_unknown"}),
    ("noise_s", {"cond": "noise", "sigma": 0.2}),
    ("noise_l", {"cond": "noise", "sigma": 0.5}),
    ("drift", {"cond": "drift"}),
    ("stuck", {"cond": "stuck"}),
    ("multi_fail", {"cond": "multi_fail", "n_fail": 2}),
]


def zeromean_jitter(k):
    """逐槽 ±1 行位移，均值为 0（一半上一个下）。"""
    return [(1, 0) if i % 2 == 0 else (-1, 0) for i in range(k)]


def build_kw(spec, k):
    kw = dict(spec)
    cond = kw.pop("cond")
    if kw.get("jitter") == "zeromean":
        kw["jitter"] = zeromean_jitter(k)
    if cond.startswith("loss"):
        kw["drop"] = None      # 用默认（第一个槽）
    return cond, kw


def canonical_vecs(obs_list, k, fill, coords_nom):
    """逐槽 canonical 读数 (224k) + 位置元数据 (2k) + pos_known 标志。"""
    n = len(obs_list)
    V = np.full((n, AREA * k), float(fill), np.float32)
    P = np.zeros((n, 2 * k), np.float32)
    F = np.zeros((n, 1), np.float32)
    for t, obs in enumerate(obs_list):
        for i, pl in enumerate(obs.slot_placement):
            if pl >= 0 and obs.slot_status[i] not in ("oob", "lost"):
                ys, xs = M.RSLICES[int(pl)]
                V[t, i * AREA:(i + 1) * AREA] = obs.values[ys, xs].reshape(-1)
        if obs.exposed_positions is not None:
            F[t, 0] = 1.0
            for i, r in enumerate(obs.exposed_positions[:k]):
                P[t, 2 * i:2 * i + 2] = coords_nom[int(r)]
        else:
            for i in range(k):
                P[t, 2 * i:2 * i + 2] = coords_nom[obs.slot_nominal[i]]
    return np.concatenate([V, P, F], 1)


def field_batch(obs_list):
    return np.stack([np.stack([o.values, o.mask], 0) for o in obs_list], 0).astype(np.float32)


def rr_batch(obs_list, k):
    rr = np.zeros((len(obs_list), 72), np.float32)
    for t, o in enumerate(obs_list):
        lay = o.exposed_positions if o.exposed_positions is not None else o.slot_nominal
        rr[t, [int(x) for x in lay]] = 1.0
    return rr


def gen_obs(ds, idx, prep, layout, cond, kw, seed0=0):
    xn = prep.apply_idx(ds.P, idx)
    x0 = prep.x0
    out = []
    for t in range(len(idx)):
        out.append(CT.make(xn[t], layout, cond, x0=x0,
                           rng=np.random.RandomState(seed0 + t), **kw))
    return out


def run_fold(fold, k, decoders, seed=0, threads=8, bs=512):
    import torch
    torch.set_num_threads(threads)
    import r56_lib as L
    import r77_prep as PR

    ds = L.Data()
    tr, te = ds.folds(5, 0)[fold]
    prep = PR.fit_from_ds(ds, tr, fold, "outer_train")
    layout = np.argsort(-prep.meanE)[:k].tolist()
    coords = M.CENTERS / np.array([M.C, M.R], np.float32)     # (72,2) 归一化 (col,row)

    # --- 训练 MLP：只吃 normal 观测（部署条件） ---
    out_rows = {}
    mlp = None
    if "mlp" in decoders:
        obs_tr = gen_obs(ds, tr, prep, layout, "normal", {})
        Xtr = canonical_vecs(obs_tr, k, 0.0, coords)
        Ytr = T.impute_targets(ds.J[tr] / T.DIAG, ds.V[tr], T.prior_targets(ds, tr))
        mlp = T.MLP(seed=seed, epochs=150, hidden=256)
        mlp.fit(Xtr, Ytr, ds.V[tr])

    net = None
    if "japi" in decoders:
        import r63_japi3 as J3
        p = os.path.join(HERE, "r77b_ckpt", "L1_f%d_s%d.pt" % (fold, seed))
        if os.path.exists(p):
            net = J3.JAPI(w=32, ablate="ionly", rgrid=3, topo="legacy")
            net.refine = False
            net.load_state_dict(torch.load(p, map_location="cpu"))
            net.eval()
            for q in net.parameters():
                q.requires_grad_(False)

    for name, spec in PRESETS:
        cond, kw = build_kw(spec, k)
        obs = gen_obs(ds, te, prep, layout, cond, kw, seed0=1000)
        summ = _summ(obs)
        preds = {}
        if net is not None:
            # normal 与扰动走**同一条**代码路径（都从 obs 造场），避免口径差异
            F = field_batch(obs)
            rr = rr_batch(obs, k)
            preds["japi"] = _pred_japi_field(net, F, rr, prep, bs)
        if mlp is not None:
            X = canonical_vecs(obs, k, 0.0, coords)
            preds["mlp"] = mlp.predict(X)
        for dname, pred in preds.items():
            e = T.frame_err_px(pred, ds.J[te], ds.V[te])
            err, sm = T.subject_equal_error(e, ds.sid[te])
            out_rows.setdefault(dname, {})[name] = {
                "err_px": err, "by_subject": sm, "state": summ}
    return {"fold": fold, "k": int(k), "layout": layout, "rows": out_rows}


def _pred_japi_field(net, F, rr, prep, bs=256):
    import torch
    prior = torch.from_numpy((prep.prior / T.DIAG).astype(np.float32))
    out = []
    with torch.no_grad():
        for s in range(0, len(F), bs):
            xb = torch.from_numpy(F[s:s + bs])
            rb = torch.from_numpy(rr[s:s + bs])
            y, _l, _w, _ = net(xb, rb.sum(1) / 72.0, rb, prior)
            out.append(y.numpy())
    return np.concatenate(out).astype(np.float64)


def _summ(obs):
    s = obs[0].summary() if obs else {}
    keys = ("nominal_budget", "exposed_budget", "true_budget", "info_units",
            "n_oob", "n_lost", "n_stuck", "n_collisions", "exposes_position",
            "fill_leak")
    return {k: s.get(k) for k in keys}


def _work(job):
    try:
        return run_fold(*job)
    except Exception:
        return {"error": traceback.format_exc()[-800:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--ks", default="4,8")
    ap.add_argument("--decoders", default="japi,mlp")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=7)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="R77B_PERT.json")
    ap.add_argument("--from-raw", action="store_true",
                    help="跳过计算，直接从 <out>.raw.json 重新聚合（改口径时用）")
    a = ap.parse_args()
    folds = [int(x) for x in a.folds.split(",")]
    ks = [int(x) for x in a.ks.split(",")]
    decs = a.decoders.split(",")
    jobs = [(f, k, decs, a.seed, a.threads) for k in ks for f in folds]
    raw_p = os.path.join(DEST, a.out.replace(".json", ".raw.json"))
    res = []
    if a.from_raw:
        with open(raw_p, encoding="utf-8") as f:
            res = json.load(f)
        print("from-raw:", len(res), "cells", flush=True)
    else:
        print("jobs:", len(jobs), flush=True)
        if a.workers <= 1:
            for j in jobs:
                res.append(_work(j))
        else:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                futs = [ex.submit(_work, j) for j in jobs]
                for i, fu in enumerate(as_completed(futs), 1):
                    r = fu.result()
                    print("[%d/%d] fold=%s k=%s" % (i, len(jobs), r.get("fold"), r.get("k")),
                          flush=True)
                    res.append(r)
        # 先落盘原始逐格结果，聚合逻辑改动时不用重算
        with open(raw_p, "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("wrote", raw_p, flush=True)
    good = [r for r in res if "error" not in r]
    for r in res:
        if "error" in r:
            print("ERR", r["error"][-400:], flush=True)
    out = aggregate(good)
    p = os.path.join(DEST, a.out)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", p)


def aggregate(cells):
    by = {}
    for c in cells:
        for d, rows in c["rows"].items():
            for cond, r in rows.items():
                by.setdefault(d, {}).setdefault(cond, {}).setdefault(
                    str(c["k"]), []).append({"fold": c["fold"], "err": r["err_px"],
                                             "by_subject": r["by_subject"],
                                             "state": r["state"]})
    curves, table, paired = {}, {}, {}
    for d, dcond in by.items():
        for cond, dk in dcond.items():
            for k, lst in dk.items():
                errs = np.array([x["err"] for x in lst])
                curves.setdefault(d, {}).setdefault(cond, {})[k] = float(errs.mean())
                nom = np.mean([x["err"] for x in dcond.get("normal", {}).get(k, [{"err": np.nan}])])
                table["%s|%s|k%s" % (d, cond, k)] = {
                    "err_px": float(errs.mean()),
                    "sd_across_folds": float(errs.std(ddof=1)) if len(errs) > 1 else 0.0,
                    "damage_px": float(errs.mean() - nom),
                    "state": lst[0]["state"], "n_folds": len(lst)}
    # 配对差（同 fold 同 k，相对 normal）
    for d, dcond in by.items():
        for k in {kk for cc in dcond.values() for kk in cc}:
            base = {x["fold"]: x["by_subject"]
                    for x in dcond.get("normal", {}).get(k, [])}
            for cond in dcond:
                if cond == "normal":
                    continue
                lst = dcond[cond].get(k, [])
                dif = []
                for x in lst:
                    if x["fold"] not in base:
                        continue
                    common = sorted(set(base[x["fold"]]) & set(x["by_subject"]))
                    if common:
                        dif.append([x["by_subject"][s] - base[x["fold"]][s] for s in common])
                if not dif:
                    continue
                flat = np.concatenate([np.asarray(v) for v in dif])
                paired["%s|%s|k%s" % (d, cond, k)] = {
                    "mean_damage_px": float(flat.mean()), "n": int(len(flat)),
                    "ci": ST.bootstrap_ci(flat), "p_t": ST.paired_test(flat, test="t")["p"]}
    # 排序问题
    order = {}
    for d in by:
        for k in {kk for cc in by[d].values() for kk in cc}:
            g = lambda c: table.get("%s|%s|k%s" % (d, c, k), {}).get("damage_px")
            order["%s|k%s" % (d, k)] = {
                "loss_known": g("loss_known"), "shift_common_known": g("shift_common_known"),
                "loss_unknown": g("loss_unknown"), "shift_common_unknown": g("shift_common_unknown"),
                "shift_zeromean_known": g("shift_zeromean_known"),
                "shift_common_known_2": g("shift_common_known"),
                "Q1_loss_vs_shift": ("loss 更重" if (g("loss_known") or 0) > (g("shift_common_known") or 0)
                                     else "shift 更重"),
                "Q2_zeromean_vs_common": ("零均值更重" if (g("shift_zeromean_known") or 0)
                                          > (g("shift_common_known") or 0) else "同向更重"),
            }
    return {"version": "r77b-pert-v1",
            "presets": [n for n, _ in PRESETS],
            "curves": curves, "table": table, "paired": paired,
            "ordering": order,
            "definitions": {
                "damage_px": "该条件主体等权误差 − normal 主体等权误差（同 fold、同 k）",
                "same_readings": "shift_known 与 shift_unknown 的 readings 逐位相同，只差位置元数据",
                "zeromean": "逐槽 ±1 行位移，平均位移 0",
                "caution": "fill_leak=True 的未知失效不能称『统计不可检测』",
            },
            "cells": cells}


if __name__ == "__main__":
    main()
