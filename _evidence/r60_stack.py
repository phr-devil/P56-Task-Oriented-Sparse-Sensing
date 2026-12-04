# -*- coding: utf-8 -*-
"""R60 · 多预算专家 + 条件适配器：把 pflow 与 gen-flow 按预算线性组合

诊断结论是两条路线的强项互补：
  - pflow（姿态空间流）在 5% 读出下 0.0885，比 gen-flow 的 0.0959 好 7.8%；
  - gen-flow（场补全 + 教师解码）在 50% 读出下 0.0670，比 pflow 的 0.0739 好 9.3%。
两者都只用测试时可得的量，因此按预算做线性组合（stacking）是合法决策，
不是 oracle 选择。

组合形式（三级复杂度，逐级看是否值这个参数量）：
  L1 全局两权重        pred = w1·pflow + w2·genflow            (2 参数/预算)
  L2 逐关节两权重      pred_j = w1j·pflow_j + w2j·genflow_j     (28 参数/预算)
  L3 逐关节仿射        pred_j = c_j + a_j·pflow_j + b_j·genflow_j (84 参数/预算)

协议：折 0 测试集按帧奇偶二分，一半拟合权重、另一半评估，双向各一次。
权重全程只用拟合半折的标签；被组合的两个预测在评估半折上不含任何标签信息。

产物：r60_out/STACK.json
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r56_lib as L  # noqa: E402
from r55_data import R, C, NJ, joint_err  # noqa: E402
from r56_poseflow import PoseFlow, inputs, pose_norm, prep  # noqa: E402

DIAG = float(np.hypot(R, C))
HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r60_out")
BUDGETS = [0.05, 0.14, 0.28, 0.50]
NAMES = ["ankL", "knL", "hipL", "hipR", "knR", "ankR",
         "wrL", "elL", "shL", "shR", "elR", "wrR", "neck", "head"]


def metric(pred, gt, vis):
    return float(np.mean(np.nanmean(joint_err(pred, gt, vis), axis=1)))


def pflow_mean(ds, fold, b, K=16, bs=512):
    J, V, xn = ds.J, ds.V, ds.xn
    x0 = float((0.0 - ds.mu) / ds.sd)
    tr, te, _ = prep(fold, 1.0, "full")
    mean_j = np.stack([J[tr][(V[tr] > 0)[:, j], j].mean(0) if (V[tr] > 0)[:, j].any()
                       else J[tr][:, j].mean(0) for j in range(NJ)])
    Jimp = J.copy()
    for j in range(NJ):
        Jimp[~(V > 0)[:, j], j] = mean_j[j]
    pn = pose_norm(Jimp).astype(np.float32)
    net = PoseFlow()
    net.load_state_dict(torch.load(os.path.join(HERE, "r56_out",
                                                "pflow_f%d_s0.pt" % fold), map_location="cpu"))
    net.eval()
    _, _, keep = prep(fold, b, "center")
    inp = inputs(xn[te], keep, x0)
    ms = []
    with torch.no_grad():
        for i in range(0, len(te), bs):
            c = net.ctx(torch.from_numpy(inp[i:i + bs]))
            s = net.sample(c, K).numpy()
            px = s[..., 0::2] * (C / 2) + C / 2
            py = s[..., 1::2] * (R / 2) + R / 2
            ms.append(np.stack([px, py], -1).mean(0))
    return np.concatenate(ms).astype(np.float32), te


def fit_l1(P, Q, gt, vis, sel):
    """最小二乘 pred = w1 P + w2 Q（按任务损失近似：用平方和，再按指标核验）。"""
    X = np.stack([P[sel].reshape(-1), Q[sel].reshape(-1)], 1)
    m = np.repeat(vis[sel], 2, axis=1).reshape(-1)
    y = gt[sel].reshape(-1)
    w, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
    return w


def fit_weights(P, Q, gt, sel, mode, vis=None, lam=1e-3):
    """逐关节（逐轴）标准化后解最小二乘（带岭正则，克服两预测的共线性）。

    返回 (W, stats)：stats 含每 (j,ax) 的中心与尺度，apply 时用同一变换。
    """
    W = np.zeros((NJ, 2, 3), np.float32)        # [j, ax, (a, b, c)]
    stats = np.zeros((NJ, 2, 5), np.float32)    # [j, ax, (muP, sdP, muQ, sdQ, muY)]
    for j in range(NJ):
        for ax in range(2):
            m = sel & vis[:, j] if vis is not None else sel
            if m.sum() < 50:
                W[j, ax, 0], W[j, ax, 1], W[j, ax, 2] = 0.0, 0.0, float(gt[sel, j, ax].mean())
                continue
            xp, xq = P[m, j, ax], Q[m, j, ax]
            y = gt[m, j, ax]
            mp, sp = float(xp.mean()), float(xp.std() + 1e-6)
            mq, sq = float(xq.mean()), float(xq.std() + 1e-6)
            my = float(y.mean())
            xp, xq, yy = (xp - mp) / sp, (xq - mq) / sq, y - my
            if mode == "l2":
                X = np.stack([xp, xq], 1)
                A = X.T @ X + lam * np.eye(2)
                w = np.linalg.solve(A, X.T @ yy)
                W[j, ax, 0], W[j, ax, 1] = w
                # 折算回原始尺度
                W[j, ax, 0] /= sp
                W[j, ax, 1] /= sq
                W[j, ax, 2] = my - (W[j, ax, 0] * mp + W[j, ax, 1] * mq)
            else:
                X = np.stack([xp, xq, np.ones_like(xp)], 1)
                A = X.T @ X + lam * np.eye(3)
                w = np.linalg.solve(A, X.T @ yy)
                W[j, ax, 0] = w[0] / sp
                W[j, ax, 1] = w[1] / sq
                W[j, ax, 2] = my + w[2] - (W[j, ax, 0] * mp + W[j, ax, 1] * mq)
            stats[j, ax] = [mp, sp, mq, sq, my]
    return W, stats


def apply_w(P, Q, W, mode):
    # 标准化折算回原尺度后，截距项对任何模式都是必需的
    return P * W[None, :, :, 0] + Q * W[None, :, :, 1] + W[None, :, :, 2]


def main():
    ds = L.Data()
    J, V = ds.J, ds.V
    res = {"budget": {}, "protocol": "fold0 帧奇偶二分，双向；权重只用拟合半折标签"}
    for b in BUDGETS:
        Pf, te1 = pflow_mean(ds, 0, b)
        z = np.load(os.path.join(HERE, "r59_out", "KCURVE_f0_b%g.npz" % b), allow_pickle=True)
        PA = z["PA"].astype(np.float32)
        te2 = z["te"]
        assert np.array_equal(te1, te2), "两个预测的帧序必须一致"
        Qg = PA.mean(0)
        te = te1
        gt, vis = J[te], (V[te] > 0)
        n = len(te)
        e_p = metric(Pf, gt, vis)
        e_g = metric(Qg, gt, vis)
        arr = np.arange(n)
        rec = {"err_pflow": e_p, "err_genflow": e_g, "n": int(n)}

        # L1 全局
        accs, wl = [], []
        for flip in (0, 1):
            hf = (arr % 2 == flip)
            ho = ~hf
            w = fit_l1(Pf, Qg, gt, vis, hf)
            pr = w[0] * Pf + w[1] * Qg
            accs.append(metric(pr[ho], gt[ho], vis[ho]))
            wl.append(w.tolist())
        rec["L1_global"] = {"err": float(np.mean(accs)),
                            "gain_vs_best_pct": float((np.mean(accs) / min(e_p, e_g) - 1) * 100),
                            "w": wl}

        # L2 / L3 逐关节
        for mode in ("l2", "l3"):
            accs = []
            for flip in (0, 1):
                hf = (arr % 2 == flip)
                ho = ~hf
                W, _st = fit_weights(Pf, Qg, gt, hf, mode, vis)
                pr = apply_w(Pf, Qg, W, mode)
                accs.append(metric(pr[ho], gt[ho], vis[ho]))
            rec[mode] = {"err": float(np.mean(accs)),
                         "gain_vs_best_pct": float((np.mean(accs) / min(e_p, e_g) - 1) * 100)}

        # 软选择（谁在拟合半折上更好就用谁，作为最简单可解释的对照）
        accs = []
        for flip in (0, 1):
            hf = (arr % 2 == flip)
            ho = ~hf
            use_p = metric(Pf[hf], gt[hf], vis[hf]) <= metric(Qg[hf], gt[hf], vis[hf])
            pr = Pf if use_p else Qg
            accs.append(metric(pr[ho], gt[ho], vis[ho]))
        rec["hard_select"] = {"err": float(np.mean(accs)),
                              "gain_vs_best_pct": float((np.mean(accs) / min(e_p, e_g) - 1) * 100)}

        # 逐关节 a,b（l2）在 50% 上的权重，便于读"谁管哪些关节"
        if b == 0.50:
            W, _st = fit_weights(Pf, Qg, gt, arr % 2 == 0, "l2", vis)
            rec["l2_weights_at_half0"] = {
                NAMES[j]: [round(float(W[j, 0, 0]), 3), round(float(W[j, 1, 0]), 3)]
                for j in range(NJ)}

        # --- 跨受试者：留一受试者拟合适配器 ---
        sid = ds.sid[te]
        for nm, mode in (("L1", None), ("L3", "l3")):
            esum, cnt, gs = 0.0, 0, []
            for u in np.unique(sid):
                ho = sid == u
                if ho.sum() < 20 or (~ho).sum() < 200:
                    continue
                if mode is None:
                    w = fit_l1(Pf, Qg, gt, vis, ~ho)
                    pr = w[0] * Pf + w[1] * Qg
                else:
                    W, _st = fit_weights(Pf, Qg, gt, ~ho, mode, vis)
                    pr = apply_w(Pf, Qg, W, mode)
                e_af = metric(pr[ho], gt[ho], vis[ho])
                e_bs = min(metric(Pf[ho], gt[ho], vis[ho]),
                           metric(Qg[ho], gt[ho], vis[ho]))
                esum += e_af * ho.sum()
                cnt += ho.sum()
                gs.append((e_af / e_bs - 1) * 100)
            rec[nm + "_loso"] = {"err": float(esum / max(cnt, 1)),
                                 "gain_vs_best_pct": float((esum / max(cnt, 1) /
                                                            min(e_p, e_g) - 1) * 100),
                                 "n_benefit": int(sum(1 for x in gs if x < 0)),
                                 "n_subject": len(gs)}
        res["budget"]["%.2f" % b] = rec
        print("b=%.2f  pflow %.5f  genflow %.5f | L1 %.5f (%+.2f%%)  L2 %.5f (%+.2f%%)  "
              "L3 %.5f (%+.2f%%)  hard %.5f (%+.2f%%)  w=%s"
              % (b, e_p, e_g, rec["L1_global"]["err"], rec["L1_global"]["gain_vs_best_pct"],
                 rec["l2"]["err"], rec["l2"]["gain_vs_best_pct"],
                 rec["l3"]["err"], rec["l3"]["gain_vs_best_pct"],
                 rec["hard_select"]["err"], rec["hard_select"]["gain_vs_best_pct"],
                 [round(x, 3) for x in rec["L1_global"]["w"][0]]), flush=True)
        print("       跨受试者: L1 %.5f (%+.2f%%)   L3 %.5f (%+.2f%%, %d/%d 受益)"
              % (rec["L1_loso"]["err"], rec["L1_loso"]["gain_vs_best_pct"],
                 rec["L3_loso"]["err"], rec["L3_loso"]["gain_vs_best_pct"],
                 rec["L3_loso"]["n_benefit"], rec["L3_loso"]["n_subject"]), flush=True)

    os.makedirs(DEST, exist_ok=True)
    json.dump(res, open(os.path.join(DEST, "STACK.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    d = res["budget"]["0.50"].get("l2_weights_at_half0")
    if d:
        print("\n50%% 逐关节组合权重 (pflow, genflow):")
        for k, v in d.items():
            print("  %-5s %.3f  %.3f" % (k, v[0], v[1]))
    print("\nsaved r60_out/STACK.json")


if __name__ == "__main__":
    main()
