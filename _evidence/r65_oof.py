# -*- coding: utf-8 -*-
"""R65-C-2 · 用"未见受试者"的 OOF 预测估任务价值，再做贪心选点。

动机（R65 实测）：普通任务贪心在**训练受试者**上估边际增益，而同一增益在
**测试受试者**上可以反号（示例：第 3 步候选 6 号区 训练 +32.7 px / 测试 −120.3 px）。
原因是训练侧基线 10.4 px、测试侧 17.1 px——训练侧误差已被记忆压掉，边际增益度量的是
"补记忆缺口"而非"补泛化缺口"。⇒ 价值必须在**模型没见过的受试者**上估。

零额外训练的做法（复用已有折结构）：
  目标折 F 的外层训练受试者 = tr_F（81 人）。其余折 f≠F 的测试受试者 te_f ⊆ tr_F，
  而模型 M_f **从未见过 te_f** ⇒ 用 M_f 在 te_f 上的预测，就是 tr_F 里这些人的
  **真·样本外预测**。逐折拼接即得 tr_F 的 OOF 预测（与 AUDIT_R63 已验证的 inner OOF 同构）。

产物：r62_out/OOFORD_{tag}.json（格式与 LAYOUT65 的 layouts 兼容，可直接喂 r65_xeval.py）
"""
import argparse
import json
import os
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
JN = LY.JN
DISTAL = LY.DISTAL


class OOFProbe:
    """把多个折模型在各自"未见受试者"帧上的预测拼成一个价值估计器。"""

    def __init__(self, ds, target_fold, base, per_fold=200, threads=4):
        self.ds, self.cache, self.calls = ds, {}, 0
        self.parts = []
        folds = ds.folds(5, 0)
        tr_t = set(ds.sid[folds[target_fold][0]].tolist())
        torch.set_num_threads(threads)
        for f in range(5):
            if f == target_fold:
                continue
            tr_f, te_f = folds[f]
            keep = np.array([i for i in te_f if ds.sid[i] in tr_t], dtype=int)
            if len(keep) == 0:
                continue
            idx = keep[(np.arange(min(per_fold, len(keep))) *
                        (len(keep) / float(min(per_fold, len(keep))))).astype(int)]
            idx = np.unique(idx)
            net = J3.JAPI(w=32, ablate="ionly", rgrid=3)
            net.refine = False
            net.load_state_dict(torch.load(os.path.join(DEST, "JAPI3_%s_f%d.pt" % (base, f)),
                                           map_location="cpu"), strict=False)
            net.eval()
            for p in net.parameters():
                p.requires_grad_(False)
            meanE = SP.region_energy(ds.P[tr_f]).mean(0)
            prior = torch.from_numpy(J3.build_prior(ds, tr_f))
            self.parts.append({"net": net, "idx": idx, "meanE": meanE, "prior": prior,
                               "tr": f})
            print("  [oof] 折%d 模型 × %d 帧（%d 受试者，均未见）"
                  % (f, len(idx), len(np.unique(ds.sid[idx]))), flush=True)
        self.vis = ds.V[np.concatenate([p["idx"] for p in self.parts])] > 0
        self.gt = ds.J[np.concatenate([p["idx"] for p in self.parts])]

    def stats(self, regions):
        key = tuple(int(x) for x in regions)
        if key in self.cache:
            return self.cache[key]
        bud = len(key) / float(NRG)
        outs = []
        with torch.no_grad():
            for p in self.parts:
                idx = p["idx"]
                for i in range(0, len(idx), 192):
                    sub = idx[i:i + 192]
                    x, rr, gt, vis = J3.make_batch(self.ds, sub, bud, "center", None,
                                                   p["meanE"], layout=list(key) if key else [])
                    pr, _, _, _ = p["net"](x, torch.full((len(sub),), bud), rr, p["prior"])
                    outs.append(pr.cpu().numpy())
        P = np.concatenate(outs).astype(np.float64) * DIAG
        E = P - self.gt
        nrm = np.linalg.norm(E, axis=-1)
        ej = np.array([np.nanmean(nrm[self.vis[:, j], j]) if self.vis[:, j].any() else np.nan
                       for j in range(NJ)])
        Ef = E[self.vis.all(1)].reshape(-1, NJ * 2)
        M = Ef.T @ Ef / max(1, len(Ef))
        st = {"ej": ej, "mean": float(np.nanmean(ej)), "M": M}
        self.calls += 1
        self.cache[key] = st
        return st

    def flush(self):
        """与 LY.Probe 接口一致；OOF 统计量较小，不落盘。"""
        return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--base", default="rep_m")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--per-fold-frames", type=int, default=200, dest="per_fold")
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--mode", default="task", help="task|rwv|dwc|mode，可逗号分隔")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    ds = L.Data()
    print("[fold %d] 构建 OOF 价值估计器" % a.fold, flush=True)
    op = OOFProbe(ds, a.fold, a.base, a.per_fold, a.threads)

    tr, _ = ds.folds(5, 0)[a.fold]
    order_E = [int(x) for x in np.argsort(-SP.region_energy(ds.P[tr]).mean(0))]
    e1 = op.stats([order_E[0]])["ej"]
    ef = op.stats(list(range(NRG)))["ej"]
    head = np.clip(e1 - ef, 1e-9, None)
    w_rwv = head / head.sum()
    w_dwc = np.array([2.0 if j in DISTAL else 1.0 for j in range(NJ)])
    w_dwc = w_dwc / w_dwc.sum()

    SC = {
        "task": lambda b, s: float(b["mean"] - s["mean"]),
        "rwv": lambda b, s: float((w_rwv * (b["ej"] - s["ej"])).sum()),
        "dwc": lambda b, s: float((w_dwc * (b["ej"] - s["ej"])).sum()),
        "mode": lambda b, s: float(np.linalg.eigvalsh(b["M"])[-1] - np.linalg.eigvalsh(s["M"])[-1]),
    }

    tag = a.tag or ("f%d" % a.fold)
    path = os.path.join(DEST, "OOFORD_%s.json" % tag)
    blob = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {"orders": {}}
    for name in [x for x in a.mode.split(",") if x]:
        if name in blob["orders"] and len(blob["orders"][name]) >= a.kmax:
            print("  [skip] %s 已完成" % name, flush=True)
            continue
        blob["orders"][name] = LY.greedy(op, a.kmax, SC[name], list(range(NRG)))
        json.dump(blob, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("  [oof-%s] %s" % (name, blob["orders"][name]), flush=True)

    blob.setdefault("meta", {})["eval_levels"] = {
        "oof_k1": float(op.stats([order_E[0]])["mean"]),
        "oof_k72": float(op.stats(list(range(NRG)))["mean"]),
        "oof_best_single": float(min(op.stats([r])["mean"] for r in range(NRG)))}
    blob["meta"]["fold"] = a.fold
    blob["meta"]["per_fold_frames"] = a.per_fold
    blob["meta"]["comment"] = "价值在未见受试者上估（其它折模型 × 其测试受试者 ⊆ 本折训练集）"
    json.dump(blob, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved %s  calls=%d" % (os.path.basename(path), op.calls), flush=True)


if __name__ == "__main__":
    main()
