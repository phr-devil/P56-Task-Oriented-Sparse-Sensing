# -*- coding: utf-8 -*-
"""R63-B | 任务相关信息分配：五种布局 + 冗余控制 + 子模性核验 + 按联合读出量计费的集成

布局（全部只用**外层训练受试者**做选择，测试受试者仅评估）：
  energy   训练集平均压力能量排序（= 历史 "center"，见 R62 §11）
  uniform  在 12x6 区域网格上做最远点采样（空间均匀，从能量最高区域起步）
  random   R=10 次随机抽样（报告均值与离散度）
  task     加性任务贪心：按单区域读出后的总误差下降排序
  taskred  带空间冗余惩罚的贪心：score(r) = gain_r - γ·max_{s∈S} exp(-d²/2σ²)

另外三件事：
  1) 子模性核验：实测 f(S∪{x})-f(S) 是否随 |S| 递减（递减收益），是否单调（Δ≥0）。
     只有"递减 + 单调"才可称子模；否则只能叫启发式贪心。
  2) 按联合读出量计费：TTA(L=8, k=4) 共 32 次读出，必须与 energy/task 在 k=32 的单次比较。
  3) 受试者级配对自助 2000 次，报告每个布局相对 energy 的差额与 CI。
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
import r63_japi3 as J3  # noqa: E402
from r55_data import NJ, joint_err  # noqa: E402

DEST = os.path.join(HERE, "r62_out")
KS = [3, 4, 6, 10, 20]


def load_net(tag, threads=4):
    torch.set_num_threads(threads)
    net = J3.JAPI(w=32, ablate="ionly", rgrid=3)
    net.load_state_dict(torch.load(os.path.join(DEST, "JAPI3_%s.pt" % tag),
                                   map_location="cpu"), strict=False)
    net.refine = False
    net.eval()
    return net


def eval_layout(net, ds, idx, layout, k, prior, meanE, keep=False):
    """返回 (逐帧平均误差数组, None, 逐帧预测 or None)。"""
    E, P = [], []
    with torch.no_grad():
        for i in range(0, len(idx), 256):
            sub = idx[i:i + 256]
            x, rr, gt, vis = J3.make_batch(ds, sub, k / 72.0, "center",
                                           np.random.RandomState(0), meanE, layout=layout)
            p, _, _, _ = net(x, torch.full((len(sub),), k / 72.0), rr, prior)
            p = p.cpu().numpy() * J3.DIAG
            E.append(np.nanmean(joint_err(p, ds.J[sub], ds.V[sub]), 1))
            if keep:
                P.append(p)
    return np.concatenate(E), None, (np.concatenate(P) if keep else None)


def per_joint_err(ds, idx, P):
    return np.nanmean(joint_err(P, ds.J[idx], ds.V[idx]), 0)


def farthest_point(cen, seed):
    """最远点采样：返回区域顺序。cen (72,2) 归一化坐标。"""
    n = len(cen)
    order = [seed]
    d = np.linalg.norm(cen - cen[seed], axis=1)
    for _ in range(n - 1):
        nxt = int(np.argmax(d))
        order.append(nxt)
        d = np.minimum(d, np.linalg.norm(cen - cen[nxt], axis=1))
    return order


def greedy_with_redundancy(gain, cen, gamma, sigma=2.0, k=72):
    """score(r) = gain_r - gamma * max_{s in S} exp(-d^2/(2 sigma^2))"""
    n = len(gain)
    d = np.linalg.norm(cen[:, None, :] - cen[None, :, :], axis=-1)   # (n,n) 单位=区域格
    chosen, red = [], np.zeros(n)
    for _ in range(k):
        sc = gain - gamma * red
        sc[chosen] = -1e9
        nxt = int(np.argmax(sc))
        chosen.append(nxt)
        red = np.maximum(red, np.exp(-(d[nxt] ** 2) / (2 * sigma ** 2)))
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="m_f0s0")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-frames", type=int, default=3000, dest="max_frames")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--rand-draws", type=int, default=10, dest="rand_draws")
    ap.add_argument("--submod-cands", type=int, default=24, dest="submod_cands")
    a = ap.parse_args()

    ds = L.Data()
    tr, te = ds.folds(5, 0)[a.fold]
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    prior_np = J3.build_prior(ds, tr)
    prior = torch.from_numpy(prior_np)
    net = load_net(a.tag, a.threads)
    sid = np.asarray(ds.sid)
    usub = np.unique(sid[te])

    # 区域中心（单位：区域格），供空间布局使用
    cen = np.array([[i, j] for i in range(SP.NR) for j in range(SP.NC)], float)
    rng = np.random.RandomState(0)
    trs = tr if len(tr) <= a.max_frames else np.sort(rng.choice(tr, a.max_frames, replace=False))

    e0 = float(np.mean(np.nanmean(joint_err(
        np.tile(prior_np * J3.DIAG, (len(te), 1, 1)), ds.J[te], ds.V[te]), 1)))
    print("[base] k=0 零信息先验 %.5f" % e0, flush=True)

    # ---- 单区域灵敏度（训练受试者）----
    ptr = np.zeros(72)
    for r in range(72):
        e, _, _ = eval_layout(net, ds, trs, [r], 1, prior, meanE)
        ptr[r] = e.mean()
    gain = e0 - ptr
    print("[sens] train best %s  worst %s"
          % ([(int(r), round(float(ptr[r]), 5)) for r in np.argsort(ptr)[:5]],
             [(int(r), round(float(ptr[r]), 5)) for r in np.argsort(ptr)[-3:]]), flush=True)

    energy = list(np.argsort(-meanE))
    uniform = farthest_point(cen, int(energy[0]))
    task = list(np.argsort(-gain))
    med = float(np.median(gain[gain > 0])) if (gain > 0).any() else float(np.median(np.abs(gain)))
    taskred = greedy_with_redundancy(gain, cen, gamma=med, sigma=2.0)
    print("[layout] task 前8 %s | taskred 前8 %s" % (task[:8], taskred[:8]), flush=True)
    print("[layout] energy 前8 %s | uniform 前8 %s" % (energy[:8], uniform[:8]), flush=True)

    res = {"tag": a.tag, "fold": a.fold, "e0": e0, "gamma": med,
           "sens_train": ptr.tolist(), "gain_train": gain.tolist(),
           "orders": {"energy": [int(x) for x in energy[:30]],
                      "uniform": [int(x) for x in uniform[:30]],
                      "task": [int(x) for x in task[:30]],
                      "taskred": [int(x) for x in taskred[:30]]},
           "budget": {}}

    def paired_ci(eA, eB):
        """受试者级配对自助：ratio = mean(A)/mean(B) − 1 的 95% CI。"""
        rng2 = np.random.RandomState(0)
        pa, pb = [], []
        for s in usub:
            m = sid[te] == s
            pa.append(eA[m].mean())
            pb.append(eB[m].mean())
        pa, pb = np.array(pa), np.array(pb)
        r = []
        for _ in range(a.boot):
            ii = rng2.randint(0, len(usub), len(usub))
            r.append(pa[ii].mean() / pb[ii].mean() - 1)
        r = np.array(r) * 100
        return float((eA.mean() / eB.mean() - 1) * 100), \
            [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))], \
            int((pa < pb).sum()), len(usub)

    for k in KS:
        row = {}
        e_energy = None
        for nm, lay in (("energy", energy), ("uniform", uniform), ("task", task),
                        ("taskred", taskred)):
            e, _, _ = eval_layout(net, ds, te, lay, k, prior, meanE)
            if nm == "energy":
                e_energy = e
            rel, ci, win, n = paired_ci(e, e_energy)
            row[nm] = {"err": float(e.mean()), "rel_pct": rel, "ci95": ci,
                       "win_subject": "%d/%d" % (win, n)}
        # 随机布局：R 次抽样
        es = []
        for d in range(a.rand_draws):
            lay = list(np.random.RandomState(100 + d).choice(72, k, replace=False))
            e, _, _ = eval_layout(net, ds, te, lay, k, prior, meanE)
            es.append(e)
        rmean = float(np.mean([x.mean() for x in es]))
        rsd = float(np.std([x.mean() for x in es]))
        rel, ci, win, n = paired_ci(np.mean(es, 0), e_energy)
        row["random"] = {"err": rmean, "sd_draws": rsd, "rel_pct": rel, "ci95": ci,
                         "win_subject": "%d/%d" % (win, n)}
        res["budget"]["k%d" % k] = row
        print("  k=%-2d energy %.5f | uniform %+.2f%% | task %+.2f%% | taskred %+.2f%% | random %+.2f%% (sd %.4f)"
              % (k, row["energy"]["err"], row["uniform"]["rel_pct"], row["task"]["rel_pct"],
                 row["taskred"]["rel_pct"], row["random"]["rel_pct"], rsd), flush=True)

    # ---- 冗余系数敏感性（k=10）----
    sens = {}
    for mul in (0.0, 0.5, 1.0, 2.0, 4.0):
        lay = greedy_with_redundancy(gain, cen, gamma=mul * med, sigma=2.0)
        e, _, _ = eval_layout(net, ds, te, lay, 10, prior, meanE)
        sens["gamma=%.1f*med" % mul] = float(e.mean())
        print("  [γ sens k=10] %.1f*med -> %.5f" % (mul, e.mean()), flush=True)
    res["gamma_sensitivity_k10"] = sens

    # ---- 子模性核验：f(S)=e0-err(S) 的边际收益是否递减 ----
    sub = {}
    rngS = np.random.RandomState(7)
    for size in (1, 4, 10):
        S = list(rngS.choice(72, size, replace=False))
        eS, _, _ = eval_layout(net, ds, trs, S, size, prior, meanE)
        fS = e0 - float(eS.mean())
        marg = []
        cand = [x for x in range(72) if x not in S]
        if a.submod_cands and len(cand) > a.submod_cands:
            cand = list(np.random.RandomState(11 + size).choice(cand, a.submod_cands, replace=False))
        for x in cand:
            eSx, _, _ = eval_layout(net, ds, trs, S + [x], size + 1, prior, meanE)
            marg.append((e0 - float(eSx.mean())) - fS)
        marg = np.array(marg)
        sub["|S|=%d" % size] = {"f(S)": fS, "mean_marginal": float(marg.mean()),
                                "median_marginal": float(np.median(marg)),
                                "frac_negative": float((marg < 0).mean()),
                                "n_cand": int(len(marg)), "cand_subset": bool(a.submod_cands and a.submod_cands < 72)}
        print("  [submod] |S|=%-2d f=%.5f  边际均值 %.5f  负边际比例 %.2f"
              % (size, fS, marg.mean(), (marg < 0).mean()), flush=True)
    sub["verdict"] = ("若边际均值随 |S| 递减且负边际比例≈0 ⇒ 经验上符合子模+单调；"
                      "出现大量负边际 ⇒ 只能称启发式贪心，不能称子模优化")
    res["submodularity_check"] = sub

    # ---- 按联合读出量计费：TTA(L=8,k=4)=32 次读出 vs 单次 k=32 ----
    kk = 4 * 8
    e32_e, _, _ = eval_layout(net, ds, te, energy, kk, prior, meanE)
    e32_t, _, _ = eval_layout(net, ds, te, task, kk, prior, meanE)
    Ps = []
    for d in range(8):
        lay = list(np.random.RandomState(200 + d).choice(72, 4, replace=False))
        _, _, P = eval_layout(net, ds, te, lay, 4, prior, meanE, keep=True)
        Ps.append(P)
    Pt = np.mean(Ps, 0)
    e_tta = float(np.mean(np.nanmean(joint_err(Pt, ds.J[te], ds.V[te]), 1)))
    res["compute_matched"] = {
        "reads": kk,
        "tta_L8_k4_err": e_tta,
        "energy_k32_err": float(e32_e.mean()),
        "task_k32_err": float(e32_t.mean()),
        "tta_vs_energy32_pct": (e_tta / float(e32_e.mean()) - 1) * 100,
        "tta_vs_task32_pct": (e_tta / float(e32_t.mean()) - 1) * 100}
    print("  [compute-matched] %d 次读出：TTA(L8×k4) %.5f | energy k32 %.5f | task k32 %.5f"
          % (kk, e_tta, e32_e.mean(), e32_t.mean()), flush=True)

    with open(os.path.join(DEST, "LAYOUT3.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved LAYOUT3.json")


if __name__ == "__main__":
    main()
