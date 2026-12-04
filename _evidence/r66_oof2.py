# -*- coding: utf-8 -*-
"""R66-B · 三个价值估计器的统一探针：leak（R65 口径）/ strict（严格嵌套）/ train（训练侧）。

R66-A 审计已确认 R65 的 OOF 估计存在**参数级**泄漏：
被调用的 M_f 在训练时见过 te_F 全部受试者（占其训练集 24.5–25.9%）。
本脚本用 `--inner` 训练的严格嵌套模型（训练时 te_F 完全不在场）在同一批帧上重测，
使「泄漏是否实质影响结论」成为可测量的配对比较，而不是论证。

估计器定义（target fold F，外层测试受试者 te_F）：
  leak   : 折 f≠F 的模型 M_f，帧 = te_f ∩ tr_F 的**全部帧**（M_f 未见这些受试者）
  strict : inner-k=4 的模型 sn_f{F}i{j}，帧 = 内层留出组 j 的全部帧（模型未见 te_F，也未见该组）
  train  : 本折模型 M_F，帧 = tr_F 的抽样帧（R63/R65 的「训练侧贪心」口径，作为失效对照）

产物：
  r62_out/VAL66_{est}_f{F}.json    单区域价值向量 + 逐受试者/逐关节分解
  r62_out/OOF66_{est}_f{F}.json    贪心序列（task/rwv/dwc/mode，k≤12）
  r62_out/PAIR66_{est}_f{F}.json   两两交互项（加性检验）
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP            # noqa: E402
import r56_lib as L                # noqa: E402
import r63_japi3 as J3             # noqa: E402
import r65_layout as LY            # noqa: E402
from r55_data import NJ            # noqa: E402

DEST = LY.DEST
NRG = LY.NRG
DIAG = LY.DIAG
DISTAL = LY.DISTAL
INNER_K = 4
INNER_SEED = 4321


def inner_groups(ds, fold):
    """复现 r63_japi3.py 的 --inner 切分（seed 固定 4321，按受试者）。"""
    tr, _ = ds.folds(5, 0)[fold]
    subs = np.unique(ds.sid[tr])
    perm = np.random.RandomState(INNER_SEED).permutation(len(subs))
    out = []
    for j in range(INNER_K):
        grp = set(subs[perm[j::INNER_K]].tolist())
        m = np.array([s in grp for s in ds.sid])
        out.append((tr[~m[tr]], tr[m[tr]]))
    return out


class Probe2:
    """多模型拼接探针（可含 4 个折模型或 4 个内层模型）。"""

    def __init__(self, ds, fold, est, threads=3, frames=None, cache_tag="", bs=192):
        self.ds, self.bs, self.calls = ds, bs, 0
        self.cache, self.parts = {}, []
        torch.set_num_threads(threads)
        tr_F, te_F = ds.folds(5, 0)[fold]
        self.tr_F, self.te_F = tr_F, te_F
        self.est = est
        if est == "leak":
            s_tr = set(ds.sid[tr_F].tolist())
            folds = ds.folds(5, 0)
            specs = []
            for f in range(5):
                if f == fold:
                    continue
                tr_f, te_f = folds[f]
                idx = te_f[np.array([ds.sid[i] in s_tr for i in te_f])]
                specs.append(("JAPI3_rep_m_f%d.pt" % f, idx, tr_f))
        elif est == "strict":
            specs = []
            for j, (itr, ite) in enumerate(inner_groups(ds, fold)):
                specs.append(("JAPI3_sn_f%di%d.pt" % (fold, j), ite, itr))
        elif est == "train":
            specs = [("JAPI3_rep_m_f%d.pt" % fold, tr_F, tr_F)]
        elif est in ("ep6", "ep90"):
            # R66-C：训练轮次变体（同折、同训练受试者，只改梯度步数）⇒ 分离"记忆"与"真实冗余"
            specs = [("JAPI3_%s_f%d.pt" % (est, fold), tr_F, tr_F)]
        else:
            raise ValueError(est)
        for fname, idx, trm in specs:
            path = os.path.join(DEST, fname)
            if not os.path.exists(path):
                raise SystemExit("缺模型 %s（先跑 r66_run.py 的嵌套队列）" % fname)
            net = J3.JAPI(w=32, ablate="ionly", rgrid=3)
            net.refine = False
            net.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
            net.eval()
            for p in net.parameters():
                p.requires_grad_(False)
            if frames and len(idx) > frames:
                idx = LY.spread(idx, frames)
            self.parts.append({"net": net, "idx": idx,
                               "meanE": SP.region_energy(ds.P[trm]).mean(0),
                               "prior": torch.from_numpy(J3.build_prior(ds, trm)),
                               "src": fname})
            print("  [%s] %-22s %5d 帧 %3d 受试者" % (est, fname, len(idx),
                                                      len(np.unique(ds.sid[idx]))), flush=True)
        allidx = np.concatenate([p["idx"] for p in self.parts])
        self.subj = ds.sid[allidx]
        self.gt = ds.J[allidx]
        self.vis = ds.V[allidx] > 0
        self.full = self.vis.all(1)
        self.path = os.path.join(DEST, "CACHE66_%s%s.pkl" % (est, cache_tag))
        self.disk = {}
        if os.path.exists(self.path):
            self.disk = pickle.load(open(self.path, "rb"))
            print("  [cache] %s 命中 %d 项" % (os.path.basename(self.path), len(self.disk)),
                  flush=True)

    def _raw(self, key):
        k = len(key)
        bud = k / float(NRG)
        outs = []
        with torch.no_grad():
            for p in self.parts:
                idx = p["idx"]
                for i in range(0, len(idx), self.bs):
                    sub = idx[i:i + self.bs]
                    x, rr, gt, vis = J3.make_batch(self.ds, sub, bud, "center", None,
                                                   p["meanE"], layout=list(key))
                    pr, _, _, _ = p["net"](x, torch.full((len(sub),), bud), rr, p["prior"])
                    outs.append(pr.cpu().numpy())
        return np.concatenate(outs).astype(np.float64) * DIAG

    def stats(self, regions):
        key = tuple(int(x) for x in regions)
        if key in self.cache:
            return self.cache[key]
        if key in self.disk:
            self.cache[key] = self.disk[key]
            return self.cache[key]
        P = self._raw(key)
        E = P - self.gt
        nrm = np.linalg.norm(E, axis=-1)
        ej = np.array([np.nanmean(nrm[self.vis[:, j], j]) if self.vis[:, j].any() else np.nan
                       for j in range(NJ)])
        per_frame = np.array([np.nanmean(nrm[i][self.vis[i]]) for i in range(len(P))])
        us = np.unique(self.subj)
        per_sub = np.array([per_frame[self.subj == s].mean() for s in us])
        Ef = E[self.full].reshape(-1, NJ * 2)
        M = Ef.T @ Ef / max(1, len(Ef))
        st = {"ej": ej, "mean": float(np.nanmean(ej)), "M": M,
              "sub_ids": us, "per_sub": per_sub}
        self.calls += 1
        self.cache[key] = st
        return st

    def frame_err(self, regions):
        key = tuple(int(x) for x in regions)
        P = self._raw(key)
        E = np.linalg.norm(P - np.tile(self.gt, (1, 1)), axis=-1)
        return np.array([np.nanmean(E[i][self.vis[i]]) for i in range(len(P))])

    def flush(self):
        if not self.cache:
            return
        tot = len(self.disk)
        for k, v in self.cache.items():
            if k not in self.disk:
                self.disk[k] = v
        if len(self.disk) != tot or not os.path.exists(self.path):
            with open(self.path, "wb") as fh:
                pickle.dump(self.disk, fh, protocol=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--est", default="strict",
                    choices=("leak", "strict", "train", "ep6", "ep90"))
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--sel-frames", type=int, default=2400, dest="sel_frames")
    ap.add_argument("--val-frames", type=int, default=0, dest="val_frames",
                    help="价值向量用的帧数（0=全部；贪心用 sel_frames）")
    ap.add_argument("--kmax", type=int, default=12)
    ap.add_argument("--modes", default="task,rwv,dwc,mode")
    ap.add_argument("--pool", type=int, default=0,
                    help="贪心候选池 = 能量排序前 N（0=全部 72；R63 用 16）")
    ap.add_argument("--pairs-top", type=int, default=0, dest="pairs_top")
    ap.add_argument("--sat", default="", help="上下文集合大小（能量序前缀），逗号分隔；测边际价值饱和")
    ap.add_argument("--skip-val", action="store_true", dest="skip_val")
    ap.add_argument("--skip-greedy", action="store_true", dest="skip_greedy")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    ds = L.Data()
    tr_F, te_F = ds.folds(5, 0)[a.fold]
    print("[fold %d est=%s] tr %d / te %d 帧" % (a.fold, a.est, len(tr_F), len(te_F)),
          flush=True)
    pv = Probe2(ds, a.fold, a.est, a.threads, a.val_frames or None,
                cache_tag="_v_f%d%s" % (a.fold, a.tag))
    tag = a.tag or ""
    out = {"fold": a.fold, "est": a.est, "n_frames": int(sum(len(p["idx"]) for p in pv.parts)),
           "parts": [p["src"] for p in pv.parts], "n_subj": int(len(np.unique(pv.subj)))}

    # ---------- 1) 单区域价值向量 ----------
    if not a.skip_val:
        e_none = pv.stats([])["mean"]
        rows = {}
        for r in range(NRG):
            st = pv.stats([r])
            rows[r] = {"e1": st["mean"], "ej": st["ej"].tolist(),
                       "per_sub": st["per_sub"].tolist()}
        e_all = pv.stats(list(range(NRG)))["mean"]
        st_none = pv.stats([])
        out.update({"ej_none": st_none["ej"].tolist(),
                    "ej_all": pv.stats(list(range(NRG)))["ej"].tolist(),
                    "e_none": e_none, "e_all": e_all,
                    "value_px": {r: e_none - rows[r]["e1"] for r in rows},
                    "e1": {r: rows[r]["e1"] for r in rows},
                    "ej1": {r: rows[r]["ej"] for r in rows},
                    "per_sub": {r: rows[r]["per_sub"] for r in rows},
                    "sub_ids": [int(x) for x in pv.stats([])["sub_ids"]]})
        json.dump(out, open(os.path.join(DEST, "VAL66_%s_f%d.json" % (a.est, a.fold)), "w",
                            encoding="utf-8"), ensure_ascii=False)
        pv.flush()
        v = np.array([out["value_px"][r] for r in range(NRG)])
        top = np.argsort(-v)[:8]
        print("  e_none %.5f  e_all %.5f  单区域价值 top8 %s (%.1f..%.1f px)"
              % (e_none, e_all, top.tolist(), v[top[0]], v[top[-1]]), flush=True)

    # ---------- 2) 贪心序列 ----------
    pg = Probe2(ds, a.fold, a.est, a.threads, a.sel_frames,
                cache_tag="_g_f%d%s" % (a.fold, tag))
    if a.modes and not a.skip_greedy:
        if a.skip_val:
            order_E = [int(x) for x in np.argsort(-SP.region_energy(ds.P[tr_F]).mean(0))]
            e1_first = pg.stats([order_E[0]])
        else:
            order_E = [int(x) for x in np.argsort(-SP.region_energy(ds.P[tr_F]).mean(0))]
            e1_first = pg.stats([order_E[0]])
        e_all_g = pg.stats(list(range(NRG)))
        head = np.clip(e1_first["ej"] - e_all_g["ej"], 1e-9, None)
        w_rwv = head / head.sum()
        w_dwc = np.array([2.0 if j in DISTAL else 1.0 for j in range(NJ)])
        w_dwc = w_dwc / w_dwc.sum()
        SC = {
            "task": lambda b, s: float(b["mean"] - s["mean"]),
            "rwv": lambda b, s: float((w_rwv * (b["ej"] - s["ej"])).sum()),
            "dwc": lambda b, s: float((w_dwc * (b["ej"] - s["ej"])).sum()),
            "mode": lambda b, s: float(np.linalg.eigvalsh(b["M"])[-1]
                                       - np.linalg.eigvalsh(s["M"])[-1]),
        }
        orders = {}
        suffix = ("_p%d" % a.pool) if a.pool > 0 else ""
        path = os.path.join(DEST, "OOF66_%s_f%d%s.json" % (a.est, a.fold, tag + suffix))
        blob = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {"orders": {}}
        cands = list(range(NRG))
        if a.pool > 0:
            order_E = [int(x) for x in np.argsort(-SP.region_energy(ds.P[tr_F]).mean(0))]
            cands = order_E[:a.pool]
        for name in [x for x in a.modes.split(",") if x]:
            if name in blob["orders"] and len(blob["orders"][name]) >= a.kmax:
                print("  [skip] %s" % name, flush=True)
                continue
            blob["orders"][name] = LY.greedy(pg, a.kmax, SC[name], cands)
            orders[name] = blob["orders"][name]
            json.dump(blob, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print("  [%s] %s" % (name, blob["orders"][name]), flush=True)
        blob["meta"] = {"fold": a.fold, "est": a.est, "sel_frames": a.sel_frames,
                        "kmax": a.kmax, "parts": out["parts"], "n_subj": out["n_subj"],
                        "w_rwv": w_rwv.tolist(), "w_dwc": w_dwc.tolist()}
        json.dump(blob, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        pg.flush()

    # ---------- 2b) 边际价值饱和：给定 |S| 上下文后每个区域的边际增益 ----------
    if a.sat:
        order_E = [int(x) for x in np.argsort(-SP.region_energy(ds.P[tr_F]).mean(0))]
        res = {"fold": a.fold, "est": a.est, "ctx": {}}
        for s_ in [int(x) for x in a.sat.split(",") if x]:
            S = order_E[:s_]
            base = pv.stats(S)
            v, ps = {}, {}
            for r in range(NRG):
                if r in S:
                    continue
                st = pv.stats(S + [r])
                v[r] = float(base["mean"] - st["mean"])
                ps[r] = (base["per_sub"] - st["per_sub"]).tolist()
            va = np.array([v[r] for r in v])
            ss = np.array([ps[r] for r in v])
            res["ctx"]["s%d" % s_] = {"S": S, "marg": v, "marg_per_sub": ps,
                                      "max": float(va.max()), "mean": float(va.mean()),
                                      "boot_sd_of_max": float(np.std(
                                          [np.max(ss[:, i]) for i in
                                           np.random.RandomState(0).randint(0, ss.shape[1], 400)]))}
            print("  [sat s=%d] 边际最大 %.2f px 均值 %.2f px (top %d)"
                  % (s_, va.max(), va.mean(), int(np.argmax(va))), flush=True)
            pv.flush()
        json.dump(res, open(os.path.join(DEST, "SAT66_%s_f%d%s.json"
                                         % (a.est, a.fold, tag)), "w", encoding="utf-8"),
                  ensure_ascii=False)

    # ---------- 3) 两两交互（加性检验） ----------
    if a.pairs_top > 0:
        v = np.array([pv.stats([])["mean"] - pv.stats([r])["mean"] for r in range(NRG)])
        top = [int(x) for x in np.argsort(-v)[:a.pairs_top]]
        e_none = pv.stats([])["mean"]
        res = {"fold": a.fold, "est": a.est, "ctx": top, "single": {},
               "pair": {}, "inter": {}}
        for r in top:
            res["single"][r] = float(e_none - pv.stats([r])["mean"])
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                a_, b_ = top[i], top[j]
                ea = e_none - pv.stats([a_, b_])["mean"]
                res["pair"]["%d,%d" % (a_, b_)] = float(ea)
                res["inter"]["%d,%d" % (a_, b_)] = float(
                    ea - res["single"][a_] - res["single"][b_])
                pv.flush()
        json.dump(res, open(os.path.join(DEST, "PAIR66_%s_f%d.json" % (a.est, a.fold)), "w",
                            encoding="utf-8"), ensure_ascii=False)
        it = np.array(list(res["inter"].values()))
        print("  交互项 n=%d  mean %.3f px  sd %.3f  max|.| %.3f"
              % (len(it), it.mean(), it.std(), np.abs(it).max()), flush=True)
        pv.flush()

    print("done est=%s fold=%d calls=%d+%d" % (a.est, a.fold, pv.calls, pg.calls), flush=True)


if __name__ == "__main__":
    main()
