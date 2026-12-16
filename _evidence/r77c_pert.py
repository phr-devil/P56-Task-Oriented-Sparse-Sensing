# -*- coding: utf-8 -*-
"""R77-C · 逐槽合法观测 + 统一扰动生成器。

为什么不用 R77-B 的 `r77b_pert.gen_obs`
------------------------------------
R77-B 的扰动走 `r77_contract`（单个 `kind` 作用于整批布局），无法表达
"逐区不同粒度"；而且它的 `canonical_vecs()` 从重建场里再取读数，存在被
碰撞 / 槽位压缩 / 失效状态污染的风险（R77-C §2.3 要求核查）。

本模块直接在**图像域**上按逐槽粒度取读数，产出唯一一份 `Slots`：

    reads (n,K,4)  逐槽读数（按各自粒度，右侧补 0）
    rlen  (K,)     每槽真实读数个数
    coord (n,K,2)  解码器看到的**合法位置元数据**（归一化 col,row）
    mask  (n,K)    该槽是否被当作有效观测
    gran  (n,K,5)  粒度 one-hot

已知 / 未知位置偏移**共用同一份 `reads`**，只改 `coord`；这是 §2.3 的硬约束。
"""
import numpy as np

import r77_measure as M

RH, CW = M.RH, M.CW
R, C = M.R, M.C
PAD = 4


def gran_feats(win, kind):
    """窗内特征。`win` 是 (n,h,w) 的标准化场片段（可能已被裁到边界内）。"""
    n = win.shape[0]
    if kind == "point":
        h, w = win.shape[1], win.shape[2]
        return win[:, h // 2, w // 2][:, None]
    f = win.reshape(n, -1)
    if kind == "region_mean":
        return f.mean(1)[:, None]
    if kind == "sub2x2":
        h2, w2 = win.shape[1] // 2, win.shape[2] // 2
        qs = [win[:, :h2, :w2], win[:, :h2, w2:], win[:, h2:, :w2], win[:, h2:, w2:]]
        return np.stack([q.reshape(n, -1).mean(1) for q in qs], 1)
    if kind == "region_stats":
        return np.stack([f.mean(1), f.max(1), f.std(1)], 1)
    if kind == "full":
        return f
    raise ValueError(kind)


def _window(xn, r, dr, dc):
    """区 r 的读窗（含偏移），裁到图像内；返回 (slice, 是否为空)。"""
    i, j = divmod(int(r), M.NC)
    y0, x0 = i * RH + dr, j * CW + dc
    y1, x1 = y0 + RH, x0 + CW
    ya, yb = max(0, y0), min(R, y1)
    xa, xb = max(0, x0), min(C, x1)
    if yb <= ya or xb <= xa:
        return None
    return (slice(ya, yb), slice(xa, xb))


def _coord_of(r, dr, dc):
    """该槽解码器看到的位置（归一化 col,row）；越界裁到图像内。"""
    i, j = divmod(int(r), M.NC)
    y = np.clip(i * RH + RH / 2.0 + dr, 0, R - 1)
    x = np.clip(j * CW + CW / 2.0 + dc, 0, C - 1)
    return x / C, y / R


def build(xn, layout, gran, cond="normal", rng=None, fill=0.0, scale=1.0):
    """生成一份扰动后的 Slots。`xn` 是标准化场 (n,R,C)。

    返回 (slots, state)。state 记录逐槽位移 / 遮盖 / 真实有效预算等，
    **不进入解码器输入**（只用于实验记录与分账）。
    """
    rng = rng or np.random.RandomState(0)
    xn = np.asarray(xn, np.float32)
    n = xn.shape[0]
    K = len(layout)
    reads = np.zeros((n, K, PAD), np.float32)
    rlen = np.zeros(K, np.int16)
    coord = np.zeros((n, K, 2), np.float32)
    mask = np.ones((n, K), np.float32)
    g1h = np.zeros((n, K, M.KINDS.__len__()), np.float32)
    GID = {q: i for i, q in enumerate(M.KINDS)}

    drs = [0] * K
    dcs = [0] * K
    lost = [False] * K
    unk = [False] * K

    if cond in ("shift_common_known", "shift_common_unknown"):
        dr, dc = int(3 * scale), int(2 * scale)
        drs = [dr] * K
        dcs = [dc] * K
        unk = [cond.endswith("unknown")] * K
    elif cond in ("shift_zeromean_known", "shift_zeromean_unknown"):
        sign = rng.choice([-1, 1], size=K)
        sign[: K // 2] = 1
        sign[K // 2:] = -1
        drs = [int(s * max(1, round(3 * scale))) for s in sign]
        unk = [cond.endswith("unknown")] * K
    elif cond == "loss_known" or cond == "loss_unknown":
        m = max(1, int(round(K * 0.25)))
        idx = rng.choice(K, size=m, replace=False)
        for i in idx:
            lost[i] = True
            unk[i] = cond.endswith("unknown")
    elif cond == "multi_fail":
        m = max(1, int(round(K * 0.25)))
        idx = rng.choice(K, size=m, replace=False)
        for t, i in enumerate(idx):
            lost[i] = True
            unk[i] = (t % 2 == 0)
        for i in range(K):
            if i not in idx:
                drs[i] = int(4 * scale)
                unk[i] = True

    for i, (r, g) in enumerate(zip(layout, gran)):
        r = int(r)
        g1h[:, i, GID[g]] = 1.0
        per = M.PER_READOUT[g]
        rlen[i] = per
        sl = _window(xn, r, drs[i], dcs[i])
        if sl is None or lost[i]:
            reads[:, i, :per] = fill
            coord[:, i] = _coord_of(r, 0, 0)
            if lost[i] and not unk[i]:
                mask[:, i] = 0.0
            continue
        win = xn[:, sl[0], sl[1]].astype(np.float64)   # 与 r77_measure 的 float64 累加对齐
        reads[:, i, :per] = gran_feats(win, g)
        if unk[i]:
            coord[:, i] = _coord_of(r, 0, 0)      # 只给名义位置
        else:
            coord[:, i] = _coord_of(r, drs[i], dcs[i])

    # 读数层面的扰动（不改位置）
    if cond in ("noise_s", "noise_l"):
        s = 0.4 * scale if cond == "noise_s" else 0.9 * scale
        reads = reads + rng.randn(*reads.shape).astype(np.float32) * s * (mask > 0)[:, :, None]
    elif cond == "drift":
        b = (0.25 + 0.25 * rng.rand(K)).astype(np.float32)
        reads = reads + b[None, :, None] * (mask > 0)[:, :, None]
    elif cond == "stuck":
        reads = np.where((mask > 0)[:, :, None], np.float32(1.6), reads)
        # 卡死 = 饱和到满量程：读数恒为最大值，位置仍合法
    reads = reads.astype(np.float32)

    state = {"cond": cond, "n_regions": K, "shift_rows": drs, "shift_cols": dcs,
             "lost": [bool(x) for x in lost], "pos_known": [not u for u in unk],
             "fill_leak": bool(any(lost[i] and unk[i] for i in range(K))),
             "n_lost_known": int(sum(1 for i in range(K) if lost[i] and not unk[i])),
             "n_lost_unknown": int(sum(1 for i in range(K) if lost[i] and unk[i])),
             "scalars_total": int(sum(M.PER_READOUT[g] for g in gran)),
             "scalars_visible": int(sum(M.PER_READOUT[g] for i, g in enumerate(gran)
                                       if mask[0, i] > 0)),
             "scalars_true": int(sum(M.PER_READOUT[g] for i, g in enumerate(gran)
                                     if not lost[i]))}
    slots = {"reads": reads, "rlen": np.asarray(rlen), "coord": coord,
             "mask": mask, "gran": g1h}
    return slots, state


def flat(slots, fill=0.0):
    """把 Slots 压成匹配解码器（岭/MLP）用的扁平向量。

    `mask==0` 的槽用 `fill` 填（与训练时的 x0 约定一致）：线性模型看不到
    "这是被丢掉的槽"，这正是"未知缺失"应有的语义。
    """
    n = slots["reads"].shape[0]
    cols = []
    for i in range(slots["reads"].shape[1]):
        c = slots["reads"][:, i, :int(slots["rlen"][i])]
        m = (slots["mask"][:, i] > 0)[:, None]
        cols.append(np.where(m, c, fill))
    return np.concatenate(cols, 1).astype(np.float32) if cols else np.zeros((n, 0), np.float32)


def flat_from_bank(bank, layout, gran):
    """无扰动时的扁平向量（应与 `flat(build(...,'normal'))` 逐位一致）。"""
    import r77c_common as CM
    return CM.flat_layout(bank, layout, gran)


CONDS = ("normal", "shift_common_known", "shift_common_unknown",
         "shift_zeromean_known", "shift_zeromean_unknown",
         "loss_known", "loss_unknown", "noise_s", "noise_l",
         "drift", "stuck", "multi_fail")


# ------------------------------------------------------------------ 逐区扰动库
def region_plan(cond, seed=0, frac_lost=0.25, scale=1.0, nreg=None):
    """把扰动**按区**预先分配（与布局无关），保证不同候选面对同一扰动实例。

    这一点关键：若扰动随 `len(layout)` 重新抽样，比较不同 k 的布局就是在
    比较不同扰动实现，`max_h` 的排序会被抽样噪声污染。
    """
    nreg = M.NRG if nreg is None else nreg
    rng = np.random.RandomState(seed)
    dr = np.zeros(nreg, int)
    dc = np.zeros(nreg, int)
    lost = np.zeros(nreg, bool)
    unk = np.zeros(nreg, bool)
    bias = np.zeros(nreg, np.float32)
    sig = np.zeros(nreg, np.float32)
    if cond in ("shift_common_known", "shift_common_unknown"):
        dr[:] = int(round(3 * scale))
        dc[:] = int(round(2 * scale))
        if cond.endswith("unknown"):
            unk[:] = True
    elif cond in ("shift_zeromean_known", "shift_zeromean_unknown"):
        s = np.ones(nreg, int)
        s[1::2] = -1
        dr = (s * int(max(1, round(3 * scale)))).astype(int)
        if cond.endswith("unknown"):
            unk[:] = True
    elif cond in ("loss_known", "loss_unknown"):
        idx = rng.choice(nreg, size=max(1, int(round(nreg * frac_lost))), replace=False)
        lost[idx] = True
        if cond.endswith("unknown"):
            unk[idx] = True
    elif cond == "multi_fail":
        idx = rng.choice(nreg, size=max(1, int(round(nreg * frac_lost))), replace=False)
        lost[idx] = True
        unk[idx] = True
        rest = np.setdiff1d(np.arange(nreg), idx)
        dr[rest] = int(round(4 * scale))
        unk[rest] = True
    elif cond == "noise_s":
        sig[:] = 0.4 * scale
    elif cond == "noise_l":
        sig[:] = 0.9 * scale
    elif cond == "drift":
        bias = (0.25 + 0.25 * rng.rand(nreg)).astype(np.float32)
    elif cond == "stuck":
        pass
    return {"dr": dr, "dc": dc, "lost": lost, "unk": unk, "bias": bias,
            "sigma": sig, "cond": cond}


def build_bank(xn, cond, seed=0, scale=1.0, fill=0.0, plan=None,
               grans=("region_mean", "region_stats", "sub2x2"), stuck_value=1.6):
    """按区扰动后生成 (n, 72*per) 的**整库**（列 = 区优先）。

    返回 (banks {gran: X}, mask_known (n,72), plan)。`mask_known=0` 表示
    该区被明确告知失效；`unknown` 失效则 mask 仍为 1（解码器无法分辨）。
    """
    xn = np.asarray(xn, np.float32)
    n = xn.shape[0]
    plan = plan or region_plan(cond, seed, scale=scale)
    banks = {g: np.zeros((n, M.NRG * M.PER_READOUT[g]), np.float32) for g in grans}
    mask_known = np.ones((n, M.NRG), np.float32)
    for r in range(M.NRG):
        g0 = grans[0]
        per0 = M.PER_READOUT[g0]
        sl = _window(xn, r, int(plan["dr"][r]), int(plan["dc"][r]))
        if plan["lost"][r] or sl is None:
            for g in grans:
                per = M.PER_READOUT[g]
                banks[g][:, r * per:(r + 1) * per] = fill
            if plan["lost"][r] and not plan["unk"][r]:
                mask_known[:, r] = 0.0
            continue
        win = xn[:, sl[0], sl[1]].astype(np.float64)
        for g in grans:
            per = M.PER_READOUT[g]
            banks[g][:, r * per:(r + 1) * per] = gran_feats(win, g)
    if cond in ("noise_s", "noise_l"):
        for g in grans:
            per = M.PER_READOUT[g]
            for r in range(M.NRG):
                s = float(plan["sigma"][r])
                if s > 0:
                    blk = banks[g][:, r * per:(r + 1) * per]
                    banks[g][:, r * per:(r + 1) * per] = blk + rng_noise(
                        n, per, s, seed + r)
    elif cond == "drift":
        for g in grans:
            per = M.PER_READOUT[g]
            for r in range(M.NRG):
                banks[g][:, r * per:(r + 1) * per] += plan["bias"][r]
    elif cond == "stuck":
        # 仅敏感性验证给 stuck_value 参数；默认 1.6 与冻结主结果逐位一致。
        for g in grans:
            per = M.PER_READOUT[g]
            banks[g][:] = np.where(mask_known[:, :, None].repeat(per, 2).reshape(n, -1) > 0,
                                   np.float32(stuck_value), banks[g])
    return banks, mask_known, plan


def rng_noise(n, per, sigma, seed):
    return np.random.RandomState(seed).randn(n, per).astype(np.float32) * np.float32(sigma)
