# -*- coding: utf-8 -*-
r"""R67-C · 泛化驱动的稳健选点（逐受试者边际 + 不确定性惩罚）

动机（R66 遗留）：
  · 600 帧下贪心序列不稳（同一估计器换帧数即 2/5 重合）；
  · k=5/6 出现凹陷（相对 energy 为 +1.12%/+0.20%）；
  · 只报点估计，无法区分"真无价值"与"估不准"。

本脚本做三件事：
 1) **逐受试者边际**：一次前向即得每个受试者的误差，边际 Δ_s = e_s(S) − e_s(S∪{r})。
    由此得到 se(Δ)（跨受试者），使"价值不确定性"零额外成本可得——这是 LCB 类算法的前提。
 2) **多目标贪心并行**：同一次候选评估同时服务
      plain : max mean_s Δ_s                     （= R66 的 task_strict 口径）
      lcb   : max mean_s Δ_s − β·se_s            （惩罚估不准的区域）
      q20   : max mean_{最差 20% 受试者} Δ_s     （稳健：先帮最差的受试者）
    按 **集合**（frozenset）去重缓存 ⇒ 多目标共享评估，成本接近单目标。
 3) **序列稳定性 vs 帧预算**：--stability 用同一目标在多个帧预算下重选，输出重合率。

计费：布局按实际读出个数 k 计，budget = k/72；每步记录 union 与 k 是否一致。

产物：r62_out/ORD67_f{F}.json（orders + 逐步诊断）、STAB67.json
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)   # 全 NaN 列（未覆盖受试者）预期出现

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP                 # noqa: E402
import r56_lib as L                     # noqa: E402
import r63_japi3 as J3                  # noqa: E402
import r65_layout as LY                 # noqa: E402
from r55_data import NJ                 # noqa: E402
from r66_oof2 import inner_groups       # noqa: E402

DEST = LY.DEST
NRG = LY.NRG
DIAG = LY.DIAG


class Probe3:
    """逐受试者误差探针；stats(layout) 返回按受试者聚合的误差与逐关节误差。"""

    def __init__(self, ds, net, idx, prior, meanE, cache_path=None, bs=192):
        self.ds, self.net, self.idx, self.prior = ds, net, idx, prior
        self.meanE, self.bs, self.calls = meanE, bs, 0
        self.sid = ds.sid[idx]
        # 全局受试者索引：多模型拼接时各探针覆盖不同受试者，用同一坐标系对齐
        self.usid = np.unique(ds.sid)
        self.pos = {int(s): i for i, s in enumerate(self.usid)}
        self.gt = ds.J[idx]
        self.vis = ds.V[idx] > 0
        self.cache = {}
        self.path = cache_path
        if cache_path and os.path.exists(cache_path):
            try:
                self.cache = pickle.load(open(cache_path, "rb"))
                print("  [cache] 命中 %d 项 (%s)"
                      % (len(self.cache), os.path.basename(cache_path)), flush=True)
            except Exception:
                self.cache = {}

    def stats(self, regions):
        key = tuple(int(x) for x in regions)
        if key in self.cache:
            return self.cache[key]
        bud = len(key) / float(NRG)
        out = []
        with torch.no_grad():
            for i in range(0, len(self.idx), self.bs):
                sub = self.idx[i:i + self.bs]
                x, rr, gt, vis = J3.make_batch(self.ds, sub, bud, "center", None,
                                               self.meanE, layout=list(key) if key else [])
                p, _, _, _ = self.net(x, torch.full((len(sub),), bud), rr, self.prior)
                out.append(p.cpu().numpy())
        P = np.concatenate(out).astype(np.float64) * DIAG
        E = np.linalg.norm(P - self.gt, axis=-1)
        # 与 r65_layout.Probe 完全一致的聚合：**关节宏平均**（先按关节求帧均值，再跨关节平均）
        Ej = np.stack([np.where(self.vis[:, j], E[:, j], np.nan) for j in range(NJ)], 1)
        ej = np.nanmean(Ej, 0)                    # 全局逐关节均值（跨全部帧）
        per_subj = np.full(len(self.usid), np.nan)
        for s in np.unique(self.sid):
            m = self.sid == s
            # 受试者 s：先对每个关节在其可见帧上取均值，再跨关节平均（= 关节宏平均）
            es = np.array([np.nanmean(Ej[m, j]) for j in range(NJ)])
            per_subj[self.pos[int(s)]] = float(np.nanmean(es))
        st = {"per_subj": per_subj, "ej": ej, "mean": float(np.nanmean(per_subj))}
        self.calls += 1
        self.cache[key] = st
        return st

    def flush(self):
        if not self.path:
            return
        tmp = self.path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(self.cache, f, protocol=4)
        os.replace(tmp, self.path)


def score(name, base, cand, beta):
    """由基线与候选的逐受试者误差算边际得分（越大越好）。NaN=该探针未覆盖该受试者。
    名字后缀决定打分：*lcb → 均值−β·se；q20 → 最差 20% 受试者的均值；其余 → 均值。
    这样 "seeded_lcb" = 能量种子 + LCB 尾巴，不需要额外的分支。"""
    d = base["per_subj"] - cand["per_subj"]          # 正 = 改善
    d = d[~np.isnan(d)]
    if name.endswith("lcb"):
        se = d.std(ddof=1) / np.sqrt(len(d))
        return float(d.mean() - beta * se)
    if name == "plain":
        return float(d.mean())
    if name == "lcb":
        se = d.std(ddof=1) / np.sqrt(len(d))
        return float(d.mean() - beta * se)
    if name == "q20":
        q = int(max(1, round(0.2 * len(d))))
        return float(np.sort(d)[:q].mean())
    raise ValueError(name)


def greed(probe, kmax, names, beta=1.0, log=True, order_E=None, pool2=0, k_boundary=0):
    """前 k_boundary 步用全 72 候选；其后（pool2>0）只用能量序前 pool2 的候选。
    k>k_boundary 的边际通常 <0.4 px，限池是为了控制成本；敏感性由 --pool2 0 的短程结果校准。"""
    sel = {n: [] for n in names}
    diag = {n: [] for n in names}
    for step in range(kmax):
        for n in names:
            S = sel[n]
            base = probe.stats(S)
            best, bestr, second = -1e18, None, -1e18
            cands = list(range(NRG))
            if pool2 and k_boundary and step >= k_boundary and order_E is not None:
                cands = [r for r in order_E[:pool2] if r not in S]
                if len(cands) < 3:
                    cands = [r for r in range(NRG) if r not in S]
            for r in cands:
                if r in S:
                    continue
                v = score(n, base, probe.stats(S + [r]), beta)
                if v > best:
                    second, best, bestr = best, v, r
                elif v > second:
                    second = v
            sel[n].append(int(bestr))
            d = base["per_subj"] - probe.stats(S + [bestr])["per_subj"]
            d = d[~np.isnan(d)]
            diag[n].append({"step": step + 1, "r": int(bestr), "margin": best,
                            "runner_up": second, "gap": best - second,
                            "se": float(d.std(ddof=1) / np.sqrt(len(d))),
                            "n_subj": int(len(d))})
        if log:
            msg = "  step %2d" % (step + 1) + "".join(
                "  %s:%d(%+.3f)" % (n, diag[n][-1]["r"], diag[n][-1]["margin"]) for n in names)
            print(msg, flush=True)
    return sel, diag


def greed2(probe, kmax, names, beta=1.0, order_E=None, pool2=0, k_boundary=0,
           seeds=None, log=True):
    """支持"能量种子 + 贪心尾巴"的版本：种子保证低预算段不劣于能量序，
    贪心尾巴只在 k>seed 时发挥作用——直接针对 k=5/6 凹陷的结构性成因。"""
    seeds = seeds or {}
    sel = {n: list(seeds.get(n, [])) for n in names}
    diag = {n: [] for n in names}
    for step in range(kmax):
        for n in names:
            S = sel[n]
            if len(S) >= kmax:
                continue
            base = probe.stats(S)
            best, bestr, second = -1e18, None, -1e18
            cands = list(range(NRG))
            if pool2 and k_boundary and len(S) >= k_boundary and order_E is not None:
                cands = [r for r in order_E[:pool2] if r not in S]
                if len(cands) < 3:
                    cands = [r for r in range(NRG) if r not in S]
            for r in cands:
                if r in S:
                    continue
                v = score(n, base, probe.stats(S + [r]), beta)
                if v > best:
                    second, best, bestr = best, v, r
                elif v > second:
                    second = v
            sel[n].append(int(bestr))
            d = base["per_subj"] - probe.stats(S + [bestr])["per_subj"]
            d = d[~np.isnan(d)]
            diag[n].append({"step": len(S) + 1, "r": int(bestr), "margin": best,
                            "runner_up": second, "gap": best - second,
                            "se": float(d.std(ddof=1) / np.sqrt(len(d))),
                            "n_subj": int(len(d)), "from_seed": len(S) < len(seeds.get(n, []))})
        if log:
            print("  step %2d" % (step + 1) + "".join(
                "  %s:%d(%+.3f)" % (n, diag[n][-1]["r"], diag[n][-1]["margin"])
                for n in names if diag[n]), flush=True)
    return sel, diag


def load_net(F, kind, j=None, threads=4):
    tag = "rep_m_f%d" % F if kind == "outer" else "sn_f%di%d" % (F, j)
    net = J3.JAPI(w=32, ablate="ionly", rgrid=3)
    net.refine = False
    net.load_state_dict(torch.load(os.path.join(DEST, "JAPI3_%s.pt" % tag), map_location="cpu"),
                        strict=False)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--sel-frames", type=int, default=1200, dest="sel_frames")
    ap.add_argument("--kmax", type=int, default=24)
    ap.add_argument("--estimator", default="strict", choices=("strict", "outer"))
    ap.add_argument("--objectives", default="plain,lcb,q20")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--stability", default="", help="帧预算列表，测序列重合率")
    ap.add_argument("--pool2", type=int, default=0, dest="pool2",
                    help="k>kmax_main 时把候选限制为能量序前 N（0=不限，成本高）")
    ap.add_argument("--kmax-main", type=int, default=12, dest="kmax_main")
    ap.add_argument("--seed-energy", type=int, default=0, dest="seed_energy",
                    help="用能量序前 N 作为贪心种子（N>0 时额外跑一个 seeded 目标）")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    ds = L.Data()
    tr, te = ds.folds(5, 0)[a.fold]
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    prior = torch.from_numpy(J3.build_prior(ds, tr))
    names = [x for x in a.objectives.split(",") if x]

    # ---------- 稳定性：同一目标、不同帧预算 ----------
    if a.stability:
        net = load_net(a.fold, "strict", j=0)
        ite0 = inner_groups(ds, a.fold)[0][1]        # 固定：模型 j=0 的留出受试者
        seqs = {}
        for nf in [int(x) for x in a.stability.split(",")]:
            idx = LY.spread(ite0, min(nf, len(ite0)))
            pr = Probe3(ds, net, idx, prior, meanE,
                        os.path.join(DEST, "C67s_%d_%d.npz" % (a.fold, len(idx))))
            s, dg = greed(pr, min(a.kmax, 12), ["plain"], log=False)
            seqs[str(nf)] = {"order": s["plain"], "diag": dg["plain"],
                             "n_frames": int(len(idx))}
            print("  [stab] fold %d frames %d -> %s (calls %d)"
                  % (a.fold, len(idx), s["plain"], pr.calls), flush=True)
            pr.flush()
        ks = sorted(seqs, key=int)
        cmp = {}
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                A, B = seqs[ks[i]]["order"], seqs[ks[j]]["order"]
                rec = {m: len(set(A[:m]) & set(B[:m])) for m in (1, 3, 5, 8, 12)}
                rec["kendall"] = float(np.corrcoef(np.argsort(np.argsort(A[:12])),
                                                   np.argsort(np.argsort(B[:12])))[0, 1])
                cmp["%s_vs_%s" % (ks[i], ks[j])] = rec
        out = {"fold": a.fold, "seqs": seqs, "cmp": cmp}
        p = os.path.join(DEST, "STAB67_f%d%s.json" % (a.fold, a.tag))
        json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(json.dumps(cmp, ensure_ascii=False))
        return

    # ---------- 主路径：严格嵌套（无泄漏）逐受试者边际 ----------
    if a.estimator == "strict":
        # 用一个探针聚合 4 个内层模型的留出帧（按受试者聚合，模型各不相同）
        # 口径必须与 r66_oof2.Probe2 一致：每个内层模型用**自己训练集**构建的 prior / meanE
        specs = []
        for j, (itr, ite) in enumerate(inner_groups(ds, a.fold)):
            specs.append((load_net(a.fold, "strict", j=j), ite,
                          torch.from_numpy(J3.build_prior(ds, itr)),
                          SP.region_energy(ds.P[itr]).mean(0)))
        # 合并：对每个内层组的帧单独前向，再合并 per_subj
        class MergeProc:
            @staticmethod
            def _fidx(j, ite):
                return LY.spread(ite, min(int(a.sel_frames) // 4, len(ite)))

            def __init__(self):
                self.probes = [Probe3(ds, net, self._fidx(j, ite), pr_j, me_j,
                                      os.path.join(DEST, "C67_%d_%d_%d%s.npz"
                                                   % (a.fold, j, len(self._fidx(j, ite)), a.tag)))
                           for j, (net, ite, pr_j, me_j) in enumerate(specs)]
                self.calls = 0

            def stats(self, regions):
                ps, ejs, means = [], [], []
                for pr in self.probes:
                    st = pr.stats(regions)
                    ps.append(st["per_subj"])
                    ejs.append(st["ej"])
                    means.append(st["mean"])
                self.calls += 1
                stack = np.vstack(ps)                    # (4, n_subj)，各探针只覆盖自己的受试者
                return {"per_subj": np.nanmean(stack, 0),
                        "ej": np.nanmean(np.array(ejs), 0), "mean": float(np.mean(means))}

            def flush(self):
                for pr in self.probes:
                    pr.flush()

        probe = MergeProc()
        print("[fold %d] strict merge: %d inner models, %d subj, calls so far %d"
              % (a.fold, len(specs), len(probe.probes[0].usid), probe.calls), flush=True)
    else:
        net = load_net(a.fold, "outer")
        idx = LY.spread(tr, a.sel_frames)
        probe = Probe3(ds, net, idx, prior, meanE,
                       os.path.join(DEST, "C67_o%d_%d%s.npz" % (a.fold, len(idx), a.tag)))
        print("[fold %d] outer train-side: %d frames" % (a.fold, len(idx)), flush=True)

    order_E_full = [int(x) for x in np.argsort(-SP.region_energy(ds.P[tr]).mean(0))]
    seeds = {}
    if a.seed_energy:
        seeds["seeded_lcb"] = order_E_full[:a.seed_energy]
        names = names + ["seeded_lcb"]
    sel, diag = greed2(probe, a.kmax, names, beta=a.beta, order_E=order_E_full,
                       pool2=a.pool2, k_boundary=a.kmax_main, seeds=seeds)
    probe.flush()

    # 基线序列（无模型成本）
    order_E = [int(x) for x in np.argsort(-SP.region_energy(ds.P[tr]).mean(0))]
    orders = {"energy": order_E}
    for n in names:
        orders["task_" + n] = sel[n]
    out = {"fold": a.fold, "estimator": a.estimator, "beta": a.beta,
           "sel_frames": a.sel_frames, "kmax": a.kmax,
           "meta": {"n_subj": int(len(ds.sid[np.concatenate([s[1] for s in
                                                             inner_groups(ds, a.fold)])])
                                  if a.estimator == "strict" else len(np.unique(ds.sid[tr]))),
                    "calls": int(probe.calls)},
           "orders": orders, "diag": diag}
    p = os.path.join(DEST, "ORD67_f%d%s.json" % (a.fold, a.tag))
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("[fold %d] saved %s  calls=%d" % (a.fold, os.path.basename(p), probe.calls), flush=True)
    for n in names:
        print("   %-8s %s" % (n, sel[n]))


if __name__ == "__main__":
    main()
