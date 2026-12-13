# -*- coding: utf-8 -*-
"""R77 · C3 分解（损失几何交互 / 模型输出交互）与 C3.3 形状条件诊断。

理论侧 C3 说的是：若扰动 A、B 的损伤可加，则
    R(A∪B) − R(∅) = [R(A) − R(∅)] + [R(B) − R(∅)]
现实里不成立，差额就是**交互项**。本模块把差额拆成两块，并给代数恒等式：

记 e0 = f_∅ − y, d_A = f_A − f_∅, d_B = f_B − f_∅, J = f_AB − f_A − f_B + f_∅
则  f_AB − y = e0 + d_A + d_B + J
    R(S) = ‖f_S − y‖²
    R_AB − R_A − R_B + R_0 = ‖J‖² + 2⟨d_A, d_B⟩ + 2⟨J, e0 + d_A + d_B⟩

- **J_loss**（损失几何交互）= 左边整项（可正可负）
- **J_output**（模型输出交互）= ‖J‖²（≥0，纯输出层）
- 其余 = 交叉项（含 e0 的项），单列，不并入 J_output

**C3 分解不是因果证明**：它只重写平方损失的代数；存在碰撞/编码交互时，
"扰动"本身不再良定义，必须同时记录。

C3.3 形状条件（诊断，不默认成立）：
- 单调性：嵌套读出 S1 ⊂ S2 ⇒ R(S1) ≥ R(S2)
- 次模性（读出增益递减）：R(A) + R(B) ≥ R(A∪B) + R(∅)  ⇔ J_loss ≤ 0
- 离散凹性：R(k) 的二阶差分 ≥ 0（R 随 k 凸下降）

用法（接口）
------------
>>> rec = run_pair(net, ds, idx, prior, layout=[38,40,9,21], pair=(0,1), x0=...)
>>> rec["J_loss"], rec["J_output"], rec["identity_residual"]
"""
import json
import os

import numpy as np
import torch

R, C, NJ = 192, 84, 14
DIAG = float(np.hypot(R, C))

PRED_KEYS = ("frame_id", "sid", "layout", "pert", "pred", "target", "visible")


def save_predictions(path, records, meta=None):
    """预测保存接口：名义/单区/联合预测 + 目标 + 标识，落 npz。

    records: list[dict]，键见 PRED_KEYS。pred/target (n,14,2)。
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arrs = {}
    man = {"version": "r77-c3", "keys": list(PRED_KEYS), "items": [], "meta": meta or {}}
    stacked = {k: [] for k in ("pred", "target", "visible", "frame_id", "sid")}
    for i, r in enumerate(records):
        for k in ("pred", "target", "visible", "frame_id", "sid"):
            stacked[k].append(np.asarray(r[k]))
        man["items"].append({"i": i, "layout": [int(x) for x in r["layout"]],
                             "pert": str(r["pert"])})
    for k, v in stacked.items():
        arrs[k] = np.stack(v).astype(np.float32 if k in ("pred", "target", "visible") else np.int64)
    np.savez_compressed(path, **arrs)
    with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    return path


def load_predictions(path):
    z = np.load(path)
    man = json.load(open(os.path.splitext(path)[0] + ".json", encoding="utf-8"))
    out = []
    for it in man["items"]:
        i = it["i"]
        out.append({"layout": it["layout"], "pert": it["pert"],
                    "pred": z["pred"][i], "target": z["target"][i],
                    "visible": z["visible"][i], "frame_id": z["frame_id"][i],
                    "sid": z["sid"][i]})
    return out, man


# ------------------------------------------------------------------ 分解
def _risk(pred, target, visible):
    """可见关节上的平方风险（归一化单位，不乘 DIAG）与欧氏误差。"""
    d = pred - target
    m = (visible > 0).astype(np.float64)[..., None]
    n = max(1.0, float(m.sum()) * 2.0)     # m 每关节 1 个元素，坐标有 2 维
    sq = float((d ** 2 * m).sum() / n)
    eu = float((np.linalg.norm(d, axis=-1) * m[..., 0]).sum()
               / max(1.0, float(m.sum())))
    return sq, eu


def decompose(p0, pA, pB, pAB, target, visible):
    """返回 J_loss / J_output / 交叉项 / 恒等式残差（全部为**关节平均**平方量）。"""
    m = (visible > 0).astype(np.float64)[..., None]
    n = max(1.0, float(m.sum()) * 2.0)

    def risk(p):
        return float(((p - target) ** 2 * m).sum() / n)

    R0, RA, RB, RAB = risk(p0), risk(pA), risk(pB), risk(pAB)
    e0 = p0 - target
    dA = pA - p0
    dB = pB - p0
    J = pAB - pA - pB + p0

    def dot(a, b):
        return float((a * b * m).sum() / n)

    def sq(a):
        return float((a ** 2 * m).sum() / n)

    J_loss = RAB - RA - RB + R0
    J_out = sq(J)
    cross_out = 2.0 * (dot(dA, dB) + dot(J, e0) + dot(J, dA) + dot(J, dB))
    rhs = J_out + cross_out
    return {"R_nominal": R0, "R_dropA": RA, "R_dropB": RB, "R_dropAB": RAB,
            "J_loss": J_loss, "J_output": J_out, "cross_terms": cross_out,
            "identity_rhs": rhs, "identity_residual": J_loss - rhs,
            "additive_part": (RA - R0) + (RB - R0),
            "interaction_share_of_damage": (J_loss / ((RAB - R0) or np.nan)),
            "norm_terms": {"sq_dA": sq(dA), "sq_dB": sq(dB), "sq_J": sq(J),
                           "dot_dA_dB": dot(dA, dB)}}


def run_pair(net, ds, idx, prior, meanE, layout, pair, rng=None, bs=256):
    """对一对区域做 drop-A / drop-B / drop-AB / nominal 四次前向。"""
    import r63_japi3 as J3
    rng = rng or np.random.RandomState(0)
    lay = [int(x) for x in layout]
    a, b = int(pair[0]), int(pair[1])
    A = [r for i, r in enumerate(lay) if i != a]
    B = [r for i, r in enumerate(lay) if i != b]
    AB = [r for i, r in enumerate(lay) if i not in (a, b)]
    outs, tgt, vis = {}, None, None
    for tag, l in (("nom", lay), ("dropA", A), ("dropB", B), ("dropAB", AB)):
        xs, ys, ts, vs = [], [], [], []
        for s in range(0, len(idx), bs):
            ii = idx[s:s + bs]
            inp, rr, gt, vv = J3.make_batch(ds, ii, len(l) / 72.0, "center", rng, meanE,
                                           layout=l)
            with torch.no_grad():
                y, _ls, _w, _ = net(inp, rr.sum(1) / 72.0, rr, prior)
            xs.append(y.numpy())
            ts.append(gt.numpy())
            vs.append(vv.numpy())
        outs[tag] = np.concatenate(xs).astype(np.float64)
        tgt = np.concatenate(ts).astype(np.float64)
        vis = np.concatenate(vs)
    dec = decompose(outs["nom"], outs["dropA"], outs["dropB"], outs["dropAB"], tgt, vis)
    dec["layout"] = lay
    dec["pair_index"] = [a, b]
    dec["pair_regions"] = [lay[a], lay[b]]
    dec["n_frames"] = int(len(tgt))
    dec["err_px"] = {"nom": _risk(outs["nom"], tgt, vis)[1] * DIAG,
                     "dropA": _risk(outs["dropA"], tgt, vis)[1] * DIAG,
                     "dropB": _risk(outs["dropB"], tgt, vis)[1] * DIAG,
                     "dropAB": _risk(outs["dropAB"], tgt, vis)[1] * DIAG}
    dec["_preds"] = outs
    dec["_target"] = tgt
    dec["_visible"] = vis
    return dec


# ------------------------------------------------------------ C3.3 形状诊断
def monotonicity(curve):
    """curve: dict(k -> R)。返回违例列表（R 随 k 增大而上升即为违例）。"""
    ks = sorted(curve)
    bad = []
    for k1, k2 in zip(ks[:-1], ks[1:]):
        if curve[k2] > curve[k1] + 1e-12:
            bad.append({"k1": k1, "k2": k2, "R1": curve[k1], "R2": curve[k2]})
    return {"pass": len(bad) == 0, "violations": bad, "n_pairs": len(ks) - 1}


def submodularity(quads):
    """quads: list of dict(R0,RA,RB,RAB)。次模 ⇔ R_A + R_B ≥ R_AB + R_0 ⇔ J_loss ≤ 0。"""
    rows = []
    for q in quads:
        j = q["R_dropAB"] - q["R_dropA"] - q["R_dropB"] + q["R_nominal"]
        rows.append({"J_loss": j, "submodular": bool(j <= 0)})
    return {"n": len(rows), "n_submodular": sum(1 for r in rows if r["submodular"]),
            "n_supermodular": sum(1 for r in rows if not r["submodular"]),
            "pass": all(r["submodular"] for r in rows), "rows": rows}


def discrete_concavity(curve):
    """R(k) 的下降速率应递减（R 凸）。返回二阶差分与违例。"""
    ks = sorted(curve)
    if len(ks) < 3:
        return {"pass": None, "note": "需要 ≥3 个 k"}
    d1 = [curve[ks[i]] - curve[ks[i + 1]] for i in range(len(ks) - 1)]
    d2 = [d1[i + 1] - d1[i] for i in range(len(d1) - 1)]
    bad = [{"segment": [ks[i], ks[i + 1], ks[i + 2]], "d2": d2[i]}
           for i in range(len(d2)) if d2[i] > 1e-12]
    return {"pass": len(bad) == 0, "first_diff": d1, "second_diff": d2,
            "violations": bad, "note": "d2<=0 ⇒ 边际收益递减（R 凸）"}


# ------------------------------------------------------------------ main
def main():
    import sys
    sys.path.insert(0, HERE_)
    import r55_sparse as SP
    import r63_japi3 as J3
    import r56_lib as L

    ds = L.Data()
    tr, te = ds.folds(5, 0)[0]
    rng = np.random.RandomState(7731)
    take = np.sort(rng.choice(len(te), size=min(256, len(te)), replace=False))
    idx = te[take]
    meanE = SP.region_energy(ds.P[tr])
    prior = torch.from_numpy(J3.build_prior(ds, tr))

    net = J3.JAPI(w=32, ablate="ionly", rgrid=3, topo="legacy")
    net.refine = False
    net.load_state_dict(torch.load(os.path.join(HERE_, "r62_out", "JAPI3_rep_m_f0.pt"),
                                  map_location="cpu"), strict=False)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)

    layout = [38, 40, 9, 21]
    pairs = [(0, 1), (0, 2), (1, 2), (2, 3)]
    recs, quads = [], []
    for pr in pairs:
        d = run_pair(net, ds, idx, prior, meanE, layout, pr, rng)
        quads.append(d)
        print("pair %s  J_loss=%+.5f  J_out=%+.5f  residual=%.2e  share=%+.2f"
              % (pr, d["J_loss"], d["J_output"], d["identity_residual"],
                 d["interaction_share_of_damage"]))
        recs.append({"frame_id": idx, "sid": ds.sid[idx], "layout": layout,
                     "pert": "pair%s" % (pr,), "pred": d["_preds"]["dropAB"],
                     "target": d["_target"], "visible": d["_visible"]})

    # C3.3 曲线：k = 1..8 的 energy 布局前缀
    curve = {}
    for k in range(1, 9):
        l = layout[:k] if k <= 4 else None
        if l is None:
            break
        inp, rr, gt, vv = J3.make_batch(ds, idx, k / 72.0, "center", rng, meanE, layout=layout[:k])
        with torch.no_grad():
            y, _l, _w, _ = net(inp, rr.sum(1) / 72.0, rr, prior)
        curve[k] = _risk(y.numpy().astype(np.float64), gt.numpy().astype(np.float64),
                         vv.numpy())[0]
    shape = {"monotonicity": monotonicity(curve),
             "submodularity": submodularity(quads),
             "discrete_concavity": discrete_concavity(curve),
             "curve_R": curve}

    out = {"version": "r77-c3", "fold": 0, "n_frames": int(len(idx)),
           "layout": layout, "pairs": [
               {k: v for k, v in q.items() if not k.startswith("_")} for q in quads],
           "shape": shape,
           "interpretation": {
               "J_loss": "R_AB - R_A - R_B + R_0：损伤可加性偏离（可正可负）",
               "J_output": "‖f_AB - f_A - f_B + f_0‖²：纯输出层交互，≥0",
               "cross_terms": "含 d_A·d_B 与 J·(e0+d_A+d_B) 的交叉项",
               "warning": "分解是平方损失的代数重写，不是因果机制证明；"
                          "碰撞/编码交互会破坏『扰动』的良定义"},
           "caveat": "单折、单布局、256 帧的示范；全量由 R77-B 运行"}

    rp = os.path.join(HERE_, "r62_out", "R77C3.json")
    with open(rp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    ppath = os.path.join(HERE_, "r62_out", "R77C3_PRED.npz")
    save_predictions(ppath, recs, meta={"fold": 0, "note": "示范样本，非全量"})
    print("wrote", rp)
    print("wrote", ppath)
    print("shape:", {k: v.get("pass") for k, v in shape.items() if isinstance(v, dict)})


HERE_ = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    main()
