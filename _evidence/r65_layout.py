# -*- coding: utf-8 -*-
"""R65-C · 任务相关信息分配：选点算法 + 互补性/冗余/远端可恢复性（可断点续跑）。

规则（与 R63/R64 一致）：
  · 选点**只用外层训练受试者的帧**，评估只用测试受试者。
  · 按"实际读出区域个数 k"计费（逐行核对 union==k）。
  · 模型冻结，不训练、不调参。

选择算法族：
  energy   : 外层训练集平均压力能量排序（R55–R61 的 "center"）
  uniform  : 最远点采样（空间均匀）
  random   : 均匀随机（多 seed）
  task     : 普通任务贪心（每步最大化平均误差下降）
  rwv   ★  : 风险加权价值贪心，w_j ∝ 该关节可恢复余量 E_j(k=1) − E_j(k=72)
  dwc   ★  : 远端加权链式贪心（脚/踝/手权重 2）
  mode  ★  : 误差场主模态贪心（最大化最大特征值下降）

R65 新增（解释 R63 与本轮结论的矛盾）：
  --frame-mode {spread,head}  spread=跨受试者等距取帧；head=按顺序取前 N 帧（R63 口径）
  --cands N                   贪心候选限制为能量排序前 N（R63 用 16）；0=全部 72

断点续跑：统计量按 (区域元组, 帧集) 落盘缓存 `CACHE65_{fold}_{mode}.npz`，
         选择结果落盘 `SEL65_{fold}_{tag}.json`，重复运行不会重算。
产物：r62_out/LAYOUT65_{tag}.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r55_sparse as SP           # noqa: E402
import r56_lib as L               # noqa: E402
import r63_japi3 as J3            # noqa: E402
from r55_data import NJ           # noqa: E402

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out")
JN = J3.JN
DISTAL = J3.DISTAL
DIAG = J3.DIAG
NRG = SP.NRG
_CEN = np.array([[(SP.RB[r // SP.NC] + SP.RB[r // SP.NC + 1]) / 2.0,
                  (SP.CB[r % SP.NC] + SP.CB[r % SP.NC + 1]) / 2.0] for r in range(NRG)], float)


def spread(idx, n):
    """跨受试者等距取帧：顺序取帧会退化成少数受试者，令选点过拟合到个体。"""
    if len(idx) <= n:
        return idx
    step = len(idx) / float(n)
    return idx[(np.arange(n) * step).astype(int)]


def farthest_point(k):
    sel = [int(np.argmin(np.linalg.norm(_CEN - _CEN.mean(0), axis=1)))]
    while len(sel) < k:
        d = np.min(np.linalg.norm(_CEN[None, :, :] - _CEN[np.array(sel)][:, None, :], axis=2), 0)
        d[np.array(sel)] = -1
        sel.append(int(np.argmax(d)))
    return sel


class Probe:
    """冻结模型在固定帧集上的充分统计量；支持磁盘缓存以断点续跑。"""

    def __init__(self, net, ds, idx, prior, meanE, cache_path=None, tag="sel", bs=192):
        self.net, self.ds, self.idx, self.prior = net, ds, idx, prior
        self.meanE, self.bs, self.tag = meanE, bs, tag
        self.cache, self.calls = {}, 0
        vis = ds.V[idx] > 0
        self.vis = vis
        self.full = vis.all(1)
        self.gt = ds.J[idx]
        self.path = cache_path
        self.disk = {}
        if cache_path and os.path.exists(cache_path):
            z = np.load(cache_path, allow_pickle=True)
            for key in z.files:
                if key.startswith(tag + "|"):
                    r, e, m = z[key]
                    self.disk[key[len(tag) + 1:]] = {"ej": e.astype(np.float64),
                                                     "mean": float(np.nanmean(e)),
                                                     "M": m.astype(np.float64)}
            print("  [cache] %s 命中 %d 项" % (tag, len(self.disk)), flush=True)

    def _key(self, regions):
        return ",".join(str(int(x)) for x in regions)

    def stats(self, regions):
        key = tuple(int(x) for x in regions)
        if key in self.cache:
            return self.cache[key]
        sk = self._key(key)
        if sk in self.disk:
            self.cache[key] = self.disk[sk]
            return self.cache[key]
        k = len(key)
        bud = k / float(NRG)
        out = []
        with torch.no_grad():
            for i in range(0, len(self.idx), self.bs):
                sub = self.idx[i:i + self.bs]
                x, rr, gt, vis = J3.make_batch(self.ds, sub, bud, "center", None,
                                               self.meanE, layout=list(key) if key else [])
                p, _, _, _ = self.net(x, torch.full((len(sub),), bud), rr, self.prior)
                out.append(p.cpu().numpy())
        P = np.concatenate(out).astype(np.float64) * DIAG
        E = P - self.gt
        nrm = np.linalg.norm(E, axis=-1)
        ej = np.array([np.nanmean(nrm[self.vis[:, j], j]) if self.vis[:, j].any() else np.nan
                       for j in range(NJ)])
        Ef = E[self.full].reshape(-1, NJ * 2)
        M = Ef.T @ Ef / max(1, len(Ef))
        st = {"ej": ej, "mean": float(np.nanmean(ej)), "M": M}
        self.calls += 1
        self.cache[key] = st
        return st

    def frame_err(self, regions):
        """逐帧平均关节欧氏误差（像素），用于受试者级配对自助。"""
        key = tuple(int(x) for x in regions)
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
        return np.array([np.nanmean(E[i][self.vis[i]]) for i in range(len(P))]).round(4).tolist()

    def flush(self):
        """把本轮新算的项追加进磁盘缓存（npz 只能整体重写，故读旧写新）。"""
        if not self.path:
            return
        old = {}
        if os.path.exists(self.path):
            z = np.load(self.path, allow_pickle=True)
            for key in z.files:
                old[key] = z[key]
        for key, st in self.cache.items():
            sk = self.tag + "|" + self._key(key)
            old[sk] = np.array([np.array(key, dtype=np.int32), st["ej"], st["M"]],
                               dtype=object)
        np.savez_compressed(self.path, **old)


def greedy(probe, k, score, cands):
    S = []
    for _ in range(k):
        base = probe.stats(S)
        best, bv = None, -1e18
        for x in cands:
            if x in S:
                continue
            v = score(base, probe.stats(S + [x]))
            if v > bv:
                bv, best = v, x
        S.append(int(best))
        probe.flush()
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--base", default="rep_m")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--sel-frames", type=int, default=400, dest="sel_frames")
    ap.add_argument("--eval-frames", type=int, default=900, dest="eval_frames")
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--cands", type=int, default=0, help="贪心候选上限（0=全部 72）")
    ap.add_argument("--frame-mode", default="spread", choices=("spread", "head"),
                    dest="frame_mode")
    ap.add_argument("--sel-modes", default="task,rwv,dwc,mode", dest="sel_modes")
    ap.add_argument("--rand-rep", type=int, default=3, dest="rand_rep")
    ap.add_argument("--marg-rows", type=int, default=16, dest="marg_rows")
    ap.add_argument("--skip-an", action="store_true", help="跳过互补性/可恢复性分析")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(0)
    np.random.seed(0)

    ds = L.Data()
    tr, te = ds.folds(5, 0)[a.fold]
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    prior_np = J3.build_prior(ds, tr)
    prior = torch.from_numpy(prior_np)

    net = J3.JAPI(w=32, ablate="ionly", rgrid=3)
    net.refine = False
    net.load_state_dict(torch.load(os.path.join(DEST, "JAPI3_%s_f%d.pt" % (a.base, a.fold)),
                                   map_location="cpu"), strict=False)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)

    if a.frame_mode == "head":
        sel_idx, ev_idx = tr[:a.sel_frames], te[:a.eval_frames]
    else:
        sel_idx, ev_idx = spread(tr, a.sel_frames), spread(te, a.eval_frames)
    tag = a.tag or ("f%d_c%d_%s" % (a.fold, a.cands, a.frame_mode))
    cache = os.path.join(DEST, "CACHE65_f%d.npz" % a.fold)
    print("[fold %d] %s: select %d frames / %d subj ; eval %d frames / %d subj ; cands=%s"
          % (a.fold, a.frame_mode, len(sel_idx), len(np.unique(ds.sid[sel_idx])),
             len(ev_idx), len(np.unique(ds.sid[ev_idx])),
             a.cands if a.cands else NRG), flush=True)
    ps = Probe(net, ds, sel_idx, prior, meanE, cache, tag="sel")
    pe = Probe(net, ds, ev_idx, prior, meanE, cache, tag="ev")

    order_E = [int(x) for x in np.argsort(-meanE)]
    cands = order_E[:a.cands] if a.cands else list(range(NRG))
    sel_path = os.path.join(DEST, "SEL65_%s.json" % tag)
    sel = {}
    if os.path.exists(sel_path):
        sel = json.load(open(sel_path, encoding="utf-8"))
        print("  [resume] 已选: %s" % {k: v[:4] for k, v in sel.items()}, flush=True)

    e1 = ps.stats([order_E[0]])["ej"]
    efull = ps.stats(list(range(NRG)))["ej"]
    head = np.clip(e1 - efull, 1e-9, None)
    w_rwv = head / head.sum()
    w_dwc = np.array([2.0 if j in DISTAL else 1.0 for j in range(NJ)])
    w_dwc = w_dwc / w_dwc.sum()

    SC = {
        "task": lambda b, s: float(b["mean"] - s["mean"]),
        "rwv": lambda b, s: float((w_rwv * (b["ej"] - s["ej"])).sum()),
        "dwc": lambda b, s: float((w_dwc * (b["ej"] - s["ej"])).sum()),
        "mode": lambda b, s: float(np.linalg.eigvalsh(b["M"])[-1] - np.linalg.eigvalsh(s["M"])[-1]),
    }

    sel.setdefault("energy", order_E)
    sel.setdefault("uniform", farthest_point(max(a.kmax, 12)))
    for name in [x for x in a.sel_modes.split(",") if x]:
        if name in sel and len(sel[name]) >= a.kmax:
            print("  [skip] %s 已完成" % name, flush=True)
            continue
        sel[name] = greedy(ps, a.kmax, SC[name], cands)
        json.dump(sel, open(sel_path, "w", encoding="utf-8"), ensure_ascii=False)
        print("  [%s] %s" % (name, sel[name]), flush=True)
    ps.flush()

    KSEL = [k for k in (1, 2, 3, 4, 6, 10, 12, 20) if k <= a.kmax]
    names = ["energy", "uniform"] + [x for x in a.sel_modes.split(",") if x]
    res = {"fold": a.fold, "base": a.base, "tag": tag, "cands": a.cands or NRG,
           "frame_mode": a.frame_mode, "n_sel": int(len(sel_idx)), "n_eval": int(len(ev_idx)),
           "kmax": a.kmax,
           "headroom": {JN[j]: float(head[j]) for j in range(NJ)},
           "w_rwv": {JN[j]: float(w_rwv[j]) for j in range(NJ)},
           "layouts": {k: [int(x) for x in v[:max(a.kmax, 12)]] for k, v in sel.items()},
           "eval": {}}
    for k in KSEL:
        row = {}
        for name in names:
            st = pe.stats(sel[name][:k])
            row[name] = {"err": st["mean"], "union": len(set(sel[name][:k])),
                         "top_eig": float(np.linalg.eigvalsh(st["M"])[-1]),
                         "per_joint": st["ej"].tolist()}
        for r in range(a.rand_rep):
            rr_ = [int(x) for x in np.random.RandomState(1000 + r).permutation(NRG)[:k]]
            st = pe.stats(rr_)
            row["random_r%d" % r] = {"err": st["mean"], "union": len(set(rr_)),
                                     "top_eig": float(np.linalg.eigvalsh(st["M"])[-1]),
                                     "per_joint": st["ej"].tolist()}
        base_e = row["energy"]["err"]
        for name in row:
            row[name]["rel_vs_energy_pct"] = (row[name]["err"] / base_e - 1.0) * 100.0
        res["eval"]["k%d" % k] = row
        print("  k=%-2d " % k + " ".join("%s %.5f(%+.1f%%)" %
                                         (n, row[n]["err"], row[n]["rel_vs_energy_pct"])
                                         for n in names), flush=True)
        pe.flush()

    if not a.skip_an:
        marg = np.zeros((min(a.marg_rows, len(order_E)), NJ))
        for i, r in enumerate(order_E[:a.marg_rows]):
            marg[i] = ps.stats([])["ej"] - ps.stats([r])["ej"]
        res["marginal_single"] = {"regions": order_E[:a.marg_rows], "delta_err": marg.tolist()}
        ps.flush()

        comp = []
        tail = order_E[a.marg_rows:]
        for s in range(1, min(a.kmax, 6)):
            S = order_E[:s]
            b = ps.stats(S)
            gains, alone = [], []
            for x in tail:
                if x in S:
                    continue
                gains.append(float(b["mean"] - ps.stats(S + [x])["mean"]))
                alone.append(float(ps.stats([])["mean"] - ps.stats([x])["mean"]))
            if gains:
                comp.append({"|S|": s, "n_cands": len(gains),
                             "mean_gain_in_set": float(np.mean(gains)),
                             "mean_gain_alone": float(np.mean(alone)),
                             "ratio": float(np.mean(gains) / (np.mean(alone) + 1e-12)),
                             "neg_margin_frac": float(np.mean([g <= 0 for g in gains]))})
            ps.flush()
        res["complementarity"] = comp

        rec = {}
        for k in [1, 2, 4, 10, 20, 36, 72]:
            rec["k%d" % k] = pe.stats(order_E[:k])["ej"].tolist()
        e72, e1v = np.array(rec["k72"]), np.array(rec["k1"])
        res["recoverability"] = {
            "per_joint_curve": rec,
            "frac_remaining_k1": {JN[j]: float(e1v[j] / e72[j]) for j in range(NJ)},
            "distal_share_of_excess_k1": float((e1v[DISTAL] - e72[DISTAL]).sum() /
                                               ((e1v - e72).sum() + 1e-12)),
            "distal_mean_k1": float(e1v[DISTAL].mean()),
            "prox_mean_k1": float(np.delete(e1v, DISTAL).mean())}
        pe.flush()
    res["probe_calls"] = {"sel": ps.calls, "eval": pe.calls}

    out = a.out or ("LAYOUT65_%s.json" % tag)
    with open(os.path.join(DEST, out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved %s  sel_calls=%d eval_calls=%d" % (out, ps.calls, pe.calls), flush=True)


if __name__ == "__main__":
    main()
