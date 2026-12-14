# -*- coding: utf-8 -*-
"""R77-C · 公共底座：数据、设计侧主体隔离、测量特征库与缓存。

本轮的三条纪律（对应 R77-C §2）
-----------------------------
1. **设计侧/评价侧分离**：任何"哪个区值钱""哪个布局好"的判断只允许用
   外层训练折内部的主体隔离设计集（`design_split`），外层测试集只在最后
   冻结评价时出现一次。
2. **同一合法逐槽观测**：所有解码器吃同一份 `Slots`（逐槽读数 + 名义/实际
   坐标 + 粒度 one-hot + 掩码），不再各自从重建场里掏读数。
3. **成本三本账**：标量读数预算 `scalars`、底层像素采样 `samples`、空间支持
   `support_px` 分别记账，不互相替代。

特征库
------
`feat_bank` 对每个 (fold, tag) 一次性把 72 个区在若干粒度下的读数算好并
落盘（`r77c_cache/`）。读数按"区优先"列排布：区 r 的列 = r*per ... (r+1)*per。
一次算好之后，任意布局/任意逐区粒度都只是列切片，不再重复测量。
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r77_measure as M            # noqa: E402

CACHE = os.path.join(HERE, "r77c_cache")
DEST = os.path.join(HERE, "r62_out")
NRG = M.NRG                        # 72
# 优化主用粒度（point / full 只作边界对照，不进联合搜索主循环）
GRAN = ("point", "region_mean", "sub2x2", "region_stats")
GRAN_ID = {q: i for i, q in enumerate(M.KINDS)}
NG = len(M.KINDS)                  # 5


def dataset():
    import r56_lib as L
    return L.Data()


def outer(ds, fold):
    return ds.folds(5, 0)[fold]


def prep_fit(ds, idx, fold, scope):
    import r77_prep as PR
    return PR.fit_from_ds(ds, idx, fold, scope)


def subjects_of(ds, idx):
    return np.unique(ds.sid[np.asarray(idx)])


def design_split(ds, tr, frac=0.25, seed=2026):
    """在外层训练折内部按**受试者**切出设计训练/设计验证。

    返回的是 `tr` 的布尔掩码（同长度），因此调用方可以继续用 `tr[mask]`。
    外层测试主体永不出现。
    """
    tr = np.asarray(tr)
    subs = subjects_of(ds, tr)
    perm = np.random.RandomState(seed).permutation(len(subs))
    n_val = max(1, int(round(len(subs) * frac)))
    val_s = set(subs[perm[:n_val]].tolist())
    sid = ds.sid[tr]
    m = np.array([s in val_s for s in sid])
    return tr[~m], tr[m], sorted(val_s), sorted(subs[perm[n_val:]].tolist())


def split_key(idx):
    h = hashlib.sha256(np.asarray(idx, np.int64).tobytes()).hexdigest()[:16]
    return "%d_%s" % (len(idx), h)


def feat_bank(ds, idx, prep, kinds=None, tag="", use_cache=True):
    """返回 {kind: (X (n, 72*per) float32, meta)}；按 (tag, idx, kinds) 磁盘缓存。

    `tag` 必须唯一标识"用哪份预处理"，否则会串用标准化参数。
    """
    kinds = tuple(kinds or GRAN)
    idx = np.asarray(idx, np.int64)
    key = "%s_%s_%s" % (tag, split_key(idx), "-".join(kinds))
    path = os.path.join(CACHE, key + ".npz")
    if use_cache and os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        return {k: (z[k], meta[k]) for k in kinds}
    os.makedirs(CACHE, exist_ok=True)
    xn = prep.apply_idx(ds.P, idx)
    bank, meta = {}, {}
    for k in kinds:
        X, m = M.measure(xn, list(range(NRG)), k, source="xn")
        bank[k] = np.ascontiguousarray(X, dtype=np.float32)
        meta[k] = {kk: vv for kk, vv in m.items() if not kk.startswith("_")}
        meta[k]["source"] = "xn"
    np.savez_compressed(path, meta=np.array(json.dumps(meta, ensure_ascii=False)),
                        **{k: bank[k] for k in kinds})
    return {k: (bank[k], meta[k]) for k in kinds}


def bank_arrays(places):
    """从 `feat_bank` 的返回值取出纯数组字典。"""
    return {k: v[0] for k, v in places.items()}


def per_of(kind):
    return M.PER_READOUT[kind]


def slots_from_bank(bank, layout, gran, maxper=None):
    """按逐区粒度取读数，返回 (reads (n,K,maxper) f32, rlen (K,), gran_idx (K,)).

    `reads` 每条按该区粒度补齐到 `maxper`（补 0），`rlen` 给出真实长度。
    `maxper` 默认取全局 4（= max PER_READOUT over 低成本粒度），保证批次内
    形状稳定；只有 full（224）会超，故共用模型不接 full。
    """
    layout = [int(r) for r in layout]
    K = len(layout)
    if maxper is None:
        maxper = max(M.PER_READOUT[g] for g in M.KINDS if g != "full")
    out = np.zeros((bank["region_mean"].shape[0], K, maxper), np.float32)
    rlen = np.zeros(K, np.int16)
    gid = np.zeros(K, np.int16)
    for i, (r, g) in enumerate(zip(layout, gran)):
        per = M.PER_READOUT[g]
        out[:, i, :per] = bank[g][:, r * per:(r + 1) * per]
        rlen[i] = per
        gid[i] = GRAN_ID[g]
    return out, rlen, gid


def flat_layout(bank, layout, gran, fill=0.0):
    """匹配解码器（岭/MLP）用的扁平向量：按 (layout, gran) 顺序拼列。"""
    cols = []
    for r, g in zip(layout, gran):
        per = M.PER_READOUT[g]
        cols.append(bank[g][:, int(r) * per:(int(r) + 1) * per])
    return np.concatenate(cols, 1) if cols else np.zeros((bank["region_mean"].shape[0], 0), np.float32)


def cost_of(layout, gran):
    """三本账：标量读数 / 底层像素采样 / 空间支持（px）。"""
    per = [M.PER_READOUT[g] for g in gran]
    sam = [M.PER_SAMPLES[g] for g in gran]
    sup = [M.PER_SUPPORT[g] for g in gran]
    return {"scalars": int(sum(per)), "samples": int(sum(sam)),
            "support_px": int(sum(sup)), "n_regions": int(len(layout)),
            "n_derived": int(sum(M.PER_DERIVED[g] for g in gran))}


def targets(ds, idx, prior=None):
    """归一化目标（不可见关节填先验，供联合拟合用）。"""
    import r77_train as T
    idx = np.asarray(idx)
    return T.impute_targets(ds.J[idx] / T.DIAG, ds.V[idx], prior)


def prior_of(ds, idx):
    import r77_train as T
    return T.prior_targets(ds, idx)


def zero_info_error(ds, fit_idx, ev_idx, prior=None):
    """零信息基线：只给训练折均值姿态，不看任何测量。"""
    import r77_train as T
    prior = prior if prior is not None else prior_of(ds, fit_idx)
    ev_idx = np.asarray(ev_idx)
    pred = np.repeat(prior[None] * T.DIAG, len(ev_idx), axis=0)
    e = T.frame_err_px(pred / T.DIAG, ds.J[ev_idx], ds.V[ev_idx])
    return T.subject_equal_error(e, ds.sid[ev_idx])


def subject_err(ds, pred_px, idx):
    """主体等权误差（px）与逐主体字典。"""
    import r77_train as T
    idx = np.asarray(idx)
    e = T.frame_err_px(pred_px / T.DIAG, ds.J[idx], ds.V[idx])
    return T.subject_equal_error(e, ds.sid[idx])


def save_json(obj, name, dest=None):
    dest = dest or DEST
    os.makedirs(dest, exist_ok=True)
    p = os.path.join(dest, name)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    print("wrote", p, flush=True)
    return p


def energy_layout(prep, k):
    return np.argsort(-np.asarray(prep.meanE))[:k].tolist()


def uniform_layout(k, rows=M.NR, cols=M.NC):
    """空间均匀布局：在 12×6 区域网格上尽可能均匀地撒 k 个区（贪心最远点）。"""
    pts = np.array([[i, j] for i in range(rows) for j in range(cols)], float)
    # 依次挑选与已选点距离最大者，起点取网格中心最近的点
    center = np.array([(rows - 1) / 2.0, (cols - 1) / 2.0])
    first = int(np.argmin(((pts - center) ** 2).sum(1)))
    sel = [first]
    d = ((pts - pts[first]) ** 2).sum(1)
    while len(sel) < min(k, len(pts)):
        nxt = int(np.argmax(d))
        sel.append(nxt)
        d = np.minimum(d, ((pts - pts[nxt]) ** 2).sum(1))
    return sel


def random_layout(k, rng, exclude=()):
    pool = [r for r in range(NRG) if r not in set(exclude)]
    return sorted(rng.choice(pool, size=min(k, len(pool)), replace=False).tolist())
