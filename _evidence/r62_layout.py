# -*- coding: utf-8 -*-
"""R62-E | 模型在环的传感器布局：把 JAPI 的可观测性结构反过来指导"读哪里"

三件事：
1) 72 个区域逐个单独读出（k=1），得到 (72, NJ) 的**区域-关节灵敏度矩阵**，
   即"只读这一块时，每个关节的误差是多少"。
2) 用加性近似做贪心布局：region 分数 = 各关节误差下降之和（相对零信息先验），
   取前 k 个。与两个现成布局比较：
     center  : SP.sel_center（历史默认，按分区铺开）
     energy  : 训练集平均区域能量排序（"压力大的地方先读"）
3) 报告 k=1..20 下三种布局的实测误差与逐关节差异。

设计用**训练受试者**排序（避免用测试集挑布局），报告在**测试受试者**上。
诚实说明：贪心是加性近似，未做组合搜索；不宣称最优。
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


def eval_layout(net, ds, idx, layout, k, prior, meanE, dev):
    net.eval()
    P = []
    with torch.no_grad():
        for i in range(0, len(idx), 256):
            sub = idx[i:i + 256]
            x, rr, gt, vis = J3.make_batch(ds, sub, k / 72.0, "center",
                                           np.random.RandomState(0), meanE, layout=layout)
            p, _, _, _ = net(x.to(dev), torch.full((len(sub),), k / 72.0, device=dev),
                             rr.to(dev), prior)
            P.append(p.cpu().numpy())
    P = np.concatenate(P) * J3.DIAG
    e = joint_err(P, ds.J[idx], ds.V[idx])
    return float(np.mean(np.nanmean(e, 1))), np.nanmean(e, 0), P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="m_f0s0")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--ablate", default="ionly")
    ap.add_argument("--rgrid", type=int, default=3)
    ap.add_argument("--max-frames", type=int, default=3000, dest="max_frames")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ds = L.Data()
    tr, te = ds.folds(5, 0)[a.fold]
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    prior_np = J3.build_prior(ds, tr)
    dev = torch.device("cpu")
    prior = torch.from_numpy(prior_np)
    net = J3.JAPI(w=32, ablate=a.ablate, rgrid=a.rgrid)
    net.load_state_dict(torch.load(os.path.join(DEST, "JAPI3_%s.pt" % a.tag), map_location="cpu"))
    net.to(dev)

    Pr = np.tile(prior_np * J3.DIAG, (len(te), 1, 1))
    e0 = float(np.mean(np.nanmean(joint_err(Pr, ds.J[te], ds.V[te]), 1)))
    print("[base] 零信息先验误差 %.5f（k=0）" % e0, flush=True)

    # 1) 单区域灵敏度：在**训练受试者**上排序（设计不碰测试集）
    rng = np.random.RandomState(0)
    trs = tr if len(tr) <= a.max_frames else np.sort(rng.choice(tr, a.max_frames, replace=False))
    ptr, pjtr = np.zeros(72), np.zeros((72, NJ))
    for r in range(72):
        e, pj, _ = eval_layout(net, ds, trs, [r], 1, prior, meanE, dev)
        ptr[r] = e
        pjtr[r] = pj
    order = np.argsort(ptr)
    print("[train k=1 best]", [(int(r), round(float(ptr[r]), 5)) for r in order[:6]], flush=True)
    print("[train k=1 worst]", [(int(r), round(float(ptr[r]), 5)) for r in order[-4:]], flush=True)

    # 测试集上的同矩阵，仅用于报告灵敏度
    pte, pjte = np.zeros(72), np.zeros((72, NJ))
    for r in range(72):
        e, pj, _ = eval_layout(net, ds, te, [r], 1, prior, meanE, dev)
        pte[r] = e
        pjte[r] = pj
    np.savez_compressed(os.path.join(DEST, "LAYOUT_sens_%s.npz" % a.tag),
                        train=ptr, test=pte, pj_train=pjtr, pj_test=pjte, e0=e0)

    # 2) 三种布局（排序全部来自训练集）
    gain = e0 - ptr                     # 加性近似：读该区带来的总误差下降
    greedy = list(np.argsort(-gain))
    cen = list(SP.sel_center(72, meanE))
    eng = list(np.argsort(-meanE))
    res = {"tag": a.tag, "e0": e0, "fold": a.fold,
           "sens_train_tot": ptr.tolist(), "sens_test_tot": pte.tolist(),
           "sens_best_train": [int(x) for x in order[:10]], "layouts": {}}
    for k in [1, 2, 3, 4, 6, 10, 20]:
        row = {}
        for nm, lay in [("center", cen), ("energy", eng), ("greedy", greedy)]:
            e, pj, _ = eval_layout(net, ds, te, lay, k, prior, meanE, dev)
            row[nm] = {"err": e, "per_joint": {J3.JN[j]: float(pj[j]) for j in range(NJ)}}
        b = min(row, key=lambda x: row[x]["err"])
        for nm in row:
            row[nm]["vs_base_pct"] = (row[nm]["err"] / e0 - 1) * 100
        row["best"] = b
        row["greedy_vs_center_pct"] = (row["greedy"]["err"] / row["center"]["err"] - 1) * 100
        res["layouts"]["k%d" % k] = row
        print("[k=%-2d] center %.5f  energy %.5f  greedy %.5f  best=%s  greedy vs center %+.2f%%"
              % (k, row["center"]["err"], row["energy"]["err"], row["greedy"]["err"], b,
                 row["greedy_vs_center_pct"]), flush=True)

    res["greedy_order"] = [int(x) for x in greedy[:24]]
    res["greedy_order_rc"] = [[int(x) // 6, int(x) % 6] for x in greedy[:24]]
    res["center_order_rc"] = [[int(x) // 6, int(x) % 6] for x in cen[:24]]
    with open(os.path.join(DEST, "LAYOUT_%s.json" % a.tag), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved LAYOUT_%s.json" % a.tag, flush=True)


if __name__ == "__main__":
    main()
