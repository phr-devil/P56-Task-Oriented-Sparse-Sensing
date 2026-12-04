# -*- coding: utf-8 -*-
"""R60-T1 | 非参数条件风险下界（不依赖任何模型，也不依赖真值以外的信息）

问题
----
"5% 读出的误差还能降多少"不能靠模型自证。这里用**跨受试者 kNN 条件方差**
给出一个与模型无关的估计：

    R*(b) = E_x[ Var(y | x) ],  x = 被读区域的压力描述子, y = 14 关节坐标

L2 最优预测的期望平方误差恰等于 E[Var(y|x)]，所以它是**任何**方法的下界
（受 kNN 有限邻域偏差影响，估计值偏高 ⇒ 是保守下界）。

三条纪律
--------
1. 只用被读区域的量构造 x（读出预算是硬约束，不许偷看未读区域）；
2. 训练集按 (sid, frm) 去重到唯一帧——原始数据每唯一帧有 3 个近似重复遮盖，
   不去重会让"最近邻"退化为同帧副本，条件方差被人为压到 0；
3. 划分是 leave-subjects-out（r55_data.folds 按 sid 分），所以估计的是
   **面对新受试者**的条件风险，与部署条件一致。

输出 r59_out/RISK_KNEE.json（实际写 _evidence/r60_out/）
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
import r60_core as K  # noqa: E402
from r55_data import C, NJ, R, joint_err  # noqa: E402

OUTD = os.path.join(HERE, "r60_out")
os.makedirs(OUTD, exist_ok=True)
DIAG = float(np.hypot(R, C))


def region_feat(P, sel):
    """P (n,192,84) 原始压力；sel (k,) 区域索引 -> (n, 4k) 描述子。

    每区 4 维：总压力、峰值、压力加权质心（行、列）——只用区内单元。
    """
    n = len(P)
    out = np.zeros((n, 4 * len(sel)), np.float32)
    yy, xx = np.mgrid[0:R, 0:C].astype(np.float32)
    for i, s in enumerate(sel):
        m = SP.RMASK[s]
        v = P[:, m].astype(np.float32)                 # (n, ncell)
        tot = v.sum(1)
        peak = v.max(1)
        w = v + 1e-6
        cy = (w * yy[m][None]).sum(1) / w.sum(1)
        cx = (w * xx[m][None]).sum(1) / w.sum(1)
        out[:, 4 * i + 0] = tot
        out[:, 4 * i + 1] = peak
        out[:, 4 * i + 2] = cy
        out[:, 4 * i + 3] = cx
    return out


def uniq_mask(sid, frm, idx):
    """在 idx 内按 (sid,frm) 去重，保留第一个。"""
    seen = set()
    keep = []
    for i in idx:
        key = (int(sid[i]), int(frm[i]))
        if key in seen:
            continue
        seen.add(key)
        keep.append(i)
    return np.array(keep)


def knn_cond(dtr, ytr, vtr, dte, yte, vte, k, chunk=256):
    """返回 (cond_var, knn_pred_err, knn_err)。cond_var 为可见关节平均条件方差。"""
    n = len(dte)
    cv = np.zeros(n, np.float64)
    pe = np.zeros(n, np.float64)
    # kNN 预测误差：用训练集内部同口径（对测试帧的位置做预测）
    pred = np.zeros_like(yte)
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        d = ((dte[sl, None, :] - dtr[None, :, :]) ** 2).sum(-1)   # (m, ntr)
        idx = np.argpartition(d, k, axis=1)[:, :k]
        dd = np.take_along_axis(d, idx, 1)
        # 高斯权重（带宽 = 第 k 个距离的中位数，避免尺度依赖）
        h = np.median(dd[:, -1]) + 1e-9
        w = np.exp(-dd / h)
        w /= w.sum(1, keepdims=True)
        yy = ytr[idx]                                    # (m,k,14,2)
        vv = vtr[idx] > 0
        mu = (w[..., None, None] * yy).sum(1)            # (m,14,2)
        pred[sl] = mu
        # 条件方差：只用该帧可见关节
        m = (vte[sl] > 0)
        sq = ((yy - mu[:, None]) ** 2).sum(-1)           # (m,k,14) 像素²
        cv[sl] = ((w[..., None] * sq).sum(1) * m).sum(1) / np.maximum(m.sum(1), 1)
        pe[sl] = (((mu - yte[sl]) ** 2).sum(-1) * m).sum(1) / np.maximum(m.sum(1), 1)
    e = joint_err(pred, yte, vte)                        # yte 为像素坐标 -> 已是归一化norm
    return (float(np.sqrt(np.mean(cv)) / DIAG),          # 归一化尺度的条件 sd
            float(np.sqrt(np.mean(pe)) / DIAG),
            float(np.nanmean(e)), float(np.nanmean(e) * DIAG))


def main():
    ds = L.Data()
    P, J, V, sid, frm = ds.P, ds.J, ds.V, ds.sid, ds.frm
    Jpix = J
    res = {"protocol": {"split": "leave-subjects-out fold0",
                        "dedup": "(sid,frm) unique frames in train",
                        "x": "per-region: total, peak, centroid(y,x) of pressure",
                        "y": "14 joint coords / diag"}, "budget": {}}
    tr, te = ds.folds(5, 0)[0]
    tru = uniq_mask(sid, frm, tr)
    print("[risk] train %d -> unique %d ; test %d" % (len(tr), len(tru), len(te)),
          flush=True)
    # 平均姿态基线（训练集唯一帧均值，只用可见关节）
    mj = np.zeros((NJ, 2), np.float32)
    for j in range(NJ):
        ok = V[tru, j] > 0
        mj[j] = Jpix[tru][ok, j].mean(0) if ok.any() else Jpix[tru][:, j].mean(0)
    base = joint_err(np.broadcast_to(mj, (len(te), NJ, 2)).copy(), J[te], V[te])
    res["mean_pose_baseline"] = {"norm": round(float(np.nanmean(base)), 5),
                                 "px": round(float(np.nanmean(base) * DIAG), 2)}
    print("[risk] mean-pose baseline %.5f (%.2f px)"
          % (np.nanmean(base), np.nanmean(base) * DIAG), flush=True)

    for b in L.BUDGETS:
        k = L.kof(b)
        sel = SP.sel_center(k, SP.region_energy(P[tr]).mean(0)) if b < 1.0 \
            else np.arange(SP.NRG)
        Ftr = region_feat(P[tru], sel)
        Fte = region_feat(P[te], sel)
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
        Ftr = (Ftr - mu) / sd
        Fte = (Fte - mu) / sd
        row = {"k_sel": int(len(sel)), "nfeat": int(Ftr.shape[1]), "k": {}}
        print(" b=%.2f  k=%d regions, %d dims" % (b, len(sel), Ftr.shape[1]), flush=True)
        for kk in (10, 25, 50, 100, 200, 400):
            if kk >= len(tru):
                continue
            cv, _, e, epx = knn_cond(Ftr, Jpix[tru], V[tru], Fte, Jpix[te], V[te], kk)
            row["k"][str(kk)] = {"cond_var_rms": round(float(np.sqrt(cv)), 5),
                                 "knn_pred_norm": round(e, 5),
                                 "knn_pred_px": round(epx, 2)}
            print("   k=%3d  sqrt(cond_var) %.5f   kNN pred %.5f (%.1f px)"
                  % (kk, np.sqrt(cv), e, epx), flush=True)
        res["budget"]["%.2f" % b] = row
    K.atomic_json(res, os.path.join(OUTD, "RISK_KNEE.json"))
    print("saved RISK_KNEE.json")


if __name__ == "__main__":
    main()
