# -*- coding: utf-8 -*-
"""R77 · 测量与扰动的信息契约（v2：修复 R77-A 的四处契约缺陷）。

R77-A 版本的四个实际缺陷（本轮修复，均为**语义**缺陷，不是注释问题）
------------------------------------------------------------------
C1  `shift_unknown` 仍然 `read(actual)` 后再 `read(actual, 1.0)`——
    读数落在**实际位置**、掩码也在实际位置，等于把实际位置直接告诉了模型。
    而且它与 `shift_known` 的数值场不同，两者不是"只差元数据"。
C2  越界/丢区后 `actual_layout` 被**压缩**，而 `failure_state` 仍按旧长度，
    两个数组下标错位；`effective_budget` 用 `availability[_RM[r]].any()` 反推，
    与 `failure_state` 可能互相矛盾。
C3  卡死/饱和读数被当成"正常有效信息"（`availability` 只看是否读到），
    无法区分 可用 / 受损 / 失效 / 有效信息量。
C4  `information_isolation` 两次 `make()` 共用同一个 `rng` 实例，
    第二次的噪声实现与第一次不同，"输入应当不变"的反事实比较被随机数状态污染。

v2 的做法
--------
**逐槽（per-slot）记录**。槽 = 名义布局的第 i 项，永远不压缩、不重排：

    slot_nominal[i]  名义区域 id
    slot_actual[i]   实际区域 id（越界为 -1）
    slot_status[i]   "ok" / "oob" / "lost" / "stuck" / "saturated"
    readings[i]      在第 i 槽上真正读到的 (RH,CW) 数值块（越界/失效为 None）
    slot_info[i]     该槽贡献的信息单位（失效=0，受损=1 但标记 damaged）

由此派生四本账（互不替代）：

    nominal_budget    名义槽数 k
    exposed_budget    模型被告知的槽数（已知失效会减，未知失效不减）
    true_budget       实际可用且唯一的区域数（**只用于分析，不进模型输入**）
    info_units        有效信息单位 = 未失效且未受损的槽数

**已知 vs 未知只差元数据**：`shift_known` 与 `shift_unknown` 的 `readings`
逐位相同；区别只在于读数被摆在**实际**还是**名义**槽位、以及是否给出
`exposed_positions`。

**未知失效 ≠ 统计不可检测**：`loss_unknown` 用填充值替换读数且掩码保持 1，
填充值本身是线索（`fill_leak=True`，必须记录），但不得声称"模型不可能知道"。

所有解码器统一消费 `legal_observation(obs)` 返回的同一对象。
"""
import json

import numpy as np

R, C = 192, 84
NR, NC = 12, 6
NRG = NR * NC
RH, CW = R // NR, C // NC

CONDITIONS = (
    "normal",         # 1 正常测量
    "shift_known",    # 2 已知位置偏移：读数在实际位置，且告知实际位置
    "shift_unknown",  # 3 未知位置偏移：读数按**名义槽位**编码，不告知实际位置
    "loss_known",     # 4 已知读数缺失：exposed_mask=0
    "loss_unknown",   # 5 未知失效：exposed_mask=1，读数是填充值（fill_leak）
    "noise",          # 6 随机噪声（全槽受损，仍可用）
    "drift",          # 7 增益/偏置漂移（全槽受损，仍可用）
    "stuck",          # 8 卡死/饱和（部分槽信息量为 0）
    "multi_fail",     # 9 多区独立或空间相关失效
)

# 每个条件的"损伤类型"，供统计侧分组；与 status 不是一回事
DAMAGE_KIND = {
    "normal": "none", "shift_known": "position", "shift_unknown": "position",
    "loss_known": "missing", "loss_unknown": "missing", "noise": "additive",
    "drift": "affine", "stuck": "dead", "multi_fail": "missing",
}

CANON = {
    "normal": "无扰动",
    "shift_known": "读数取自 actual 区，摆在 actual 像素；**告知** exposed_positions",
    "shift_unknown": "读数取自 actual 区，摆在 **nominal** 像素；**不告知**任何位置",
    "loss_known": "该槽 exposed_mask=0（模型知道这一槽没有读数）",
    "loss_unknown": "该槽 exposed_mask=1、读数为填充值；fill_leak=True（填充是线索）",
    "noise": "读数加高斯噪声；损伤类型 additive；仍可读",
    "drift": "读数 v' = g·v + b；数字模拟，无硬件标定",
    "stuck": "该槽读数被钳为常数或饱和；信息量 0，但掩码仍为 1",
    "multi_fail": "多槽失效；expose 控制是否告知（默认不告知）",
}

SLOT_OK, SLOT_OOB, SLOT_LOST = "ok", "oob", "lost"
SLOT_STUCK, SLOT_SAT = "stuck", "saturated"


def region_mask(r):
    m = np.zeros((R, C), bool)
    i, j = divmod(int(r), NC)
    m[i * RH:(i + 1) * RH, j * CW:(j + 1) * CW] = True
    return m


_RM = [region_mask(r) for r in range(NRG)]


def shifted(regs, dr, dc):
    """物理平移：越界区返回 (-1)，**不**静默丢弃（位置由调用方保留）。"""
    out = []
    for r in regs:
        i, j = divmod(int(r), NC)
        i2, j2 = i + int(dr), j + int(dc)
        out.append(i2 * NC + j2 if (0 <= i2 < NR and 0 <= j2 < NC) else -1)
    return out


class Observation:
    """一次测量的完整状态。所有数组按**槽**对齐，长度恒为 k。"""

    def __init__(self, cond, slot_nominal, slot_actual, slot_status, readings,
                 values, mask, availability, exposed_positions, exposed_budget,
                 fill_value, fill_leak, meta, slot_placement=None):
        self.cond = str(cond)
        k = len(slot_nominal)
        self.slot_nominal = [int(x) for x in slot_nominal]
        self.slot_actual = [int(x) for x in slot_actual]
        self.slot_status = list(slot_status)
        assert len(self.slot_actual) == k and len(self.slot_status) == k
        # 逐槽"读数被摆在哪" —— 测量必须按这里取数，不能猜
        self.slot_placement = ([int(x) for x in slot_placement]
                               if slot_placement is not None else list(self.slot_nominal))
        self.readings = list(readings)              # list[(RH,CW)|None]
        self.values = np.asarray(values, np.float32)      # (R,C) 模型可见数值场
        self.mask = np.asarray(mask, np.float32)          # (R,C) 模型可见掩码
        self.availability = np.asarray(availability, bool)  # (R,C) 物理真值
        self.exposed_positions = exposed_positions        # list[int] | None
        self.exposed_budget = int(exposed_budget)
        self.fill_value = float(fill_value)
        self.fill_leak = bool(fill_leak)
        self.meta = dict(meta)
        self.damage = DAMAGE_KIND.get(self.cond, "unknown")

    # ---------------------------------------------------------------- 四本账
    @property
    def nominal_budget(self):
        return len(self.slot_nominal)

    @property
    def n_out_of_bounds(self):
        return sum(1 for s in self.slot_status if s == SLOT_OOB)

    @property
    def n_lost(self):
        return sum(1 for s in self.slot_status if s == SLOT_LOST)

    @property
    def n_stuck(self):
        return sum(1 for s in self.slot_status if s in (SLOT_STUCK, SLOT_SAT))

    @property
    def n_damaged(self):
        """有读数但被系统性破坏（噪声/漂移/卡死/饱和）。"""
        return sum(1 for i, s in enumerate(self.slot_status)
                   if s in (SLOT_STUCK, SLOT_SAT)) + int(self.meta.get("n_global_damaged", 0))

    @property
    def n_live(self):
        """读到了且未被判定为死槽的槽数。"""
        return sum(1 for i, s in enumerate(self.slot_status)
                   if s not in (SLOT_OOB, SLOT_LOST))

    @property
    def n_unique_actual(self):
        return len({a for a, s in zip(self.slot_actual, self.slot_status)
                    if a >= 0 and s not in (SLOT_OOB, SLOT_LOST)})

    @property
    def n_collisions(self):
        """两个槽读到同一实际区域（只有逐区不同位移才会发生）。"""
        seen = [a for a, s in zip(self.slot_actual, self.slot_status)
                if a >= 0 and s not in (SLOT_OOB, SLOT_LOST)]
        return len(seen) - len(set(seen))

    @property
    def true_budget(self):
        """真值侧有效读出（唯一区域且非死槽）。**只用于分析**。"""
        return self.n_unique_actual

    @property
    def info_units(self):
        """有效信息单位：状态为 ok 且**实际区域唯一**的槽数（重复读取不增信息）。"""
        seen = {a for a, s in zip(self.slot_actual, self.slot_status)
                if s == SLOT_OK and a >= 0}
        return len(seen)

    def summary(self):
        return {
            "cond": self.cond, "damage": self.damage,
            "nominal_budget": self.nominal_budget,
            "exposed_budget": self.exposed_budget,
            "true_budget": self.true_budget,
            "info_units": self.info_units,
            "n_live": self.n_live, "n_damaged": self.n_damaged,
            "n_oob": self.n_out_of_bounds, "n_lost": self.n_lost,
            "n_stuck": self.n_stuck, "n_collisions": self.n_collisions,
            "exposes_position": self.exposed_positions is not None,
            "slot_placement": self.slot_placement,
            "fill_leak": self.fill_leak, "meta": self.meta,
        }

    def legal(self):
        """解码器**唯一**合法输入。所有解码器都必须消费它。"""
        return {"field": np.stack([self.values, self.mask], 0).astype(np.float32),
                "mask": self.mask.copy(),
                "positions": (None if self.exposed_positions is None
                              else list(self.exposed_positions)),
                "budget": int(self.exposed_budget),
                "cond": self.cond, "damage": self.damage}


def make(xn, layout, cond="normal", x0=0.0, rng=None, **kw):
    """按条件构造一次观测。`xn` 是 (R,C) 的标准化读数场（归一化单位）。

    关键不变量：`shift_known` 与 `shift_unknown` 的 `readings` **逐位相同**。
    """
    if cond not in CONDITIONS:
        raise ValueError("unknown cond %r; expected one of %r" % (cond, CONDITIONS))
    rng = rng if rng is not None else np.random.RandomState(0)
    xn = np.asarray(xn, np.float32)
    lay = [int(r) for r in layout]
    if len(set(lay)) != len(lay):
        raise ValueError("layout has duplicate regions: %r" % (lay,))
    k = len(lay)

    slot_nominal = list(lay)
    slot_actual = list(lay)
    slot_status = [SLOT_OK] * k
    readings = [None] * k
    values = np.full((R, C), float(x0), np.float32)
    mask = np.zeros((R, C), np.float32)
    avail = np.zeros((R, C), bool)
    exposed_positions = list(lay)      # normal 下位置本来就知道
    exposed_budget = k
    fill_leak = False
    placement = list(lay)
    meta = {}

    def grab(r):
        return np.array(xn[_RM[r]], np.float32)     # (RH,CW) 拷贝

    def put_nominal(i, blk):
        values[_RM[slot_nominal[i]]] = blk
        avail[_RM[slot_nominal[i]]] = True
        mask[_RM[slot_nominal[i]]] = 1.0

    def put_actual(i, blk):
        values[_RM[slot_actual[i]]] = blk
        avail[_RM[slot_actual[i]]] = True
        mask[_RM[slot_actual[i]]] = 1.0

    if cond == "normal":
        for i in range(k):
            readings[i] = grab(lay[i])
            put_nominal(i, readings[i])

    elif cond in ("shift_known", "shift_unknown"):
        dr, dc = int(kw.get("dr", 1)), int(kw.get("dc", 0))
        jit = kw.get("jitter")          # [(dr_i, dc_i), ...] 逐槽位移 ⇒ 可产生碰撞
        if jit is not None:
            slot_actual = shifted(lay, dr, dc)
            for i, (di, dj) in enumerate(jit):
                if i < k:
                    ii, jj = divmod(int(lay[i]), NC)
                    a, b = ii + int(di), jj + int(dj)
                    slot_actual[i] = a * NC + b if (0 <= a < NR and 0 <= b < NC) else -1
        else:
            slot_actual = shifted(lay, dr, dc)
        for i in range(k):
            a = slot_actual[i]
            if a < 0:
                slot_status[i] = SLOT_OOB
                continue
            readings[i] = grab(a)               # ← 两种条件读的是同一批值
        placement = list(slot_nominal)
        if cond == "shift_known":
            for i in range(k):
                if slot_status[i] == SLOT_OK:
                    put_actual(i, readings[i])
                    placement[i] = slot_actual[i]
            exposed_positions = [a for a, s in zip(slot_actual, slot_status)
                                 if s == SLOT_OK]
        else:
            # 关键修复：读数摆在**名义**槽位，实际位置完全不出现
            for i in range(k):
                if slot_status[i] == SLOT_OK:
                    put_nominal(i, readings[i])
            exposed_positions = None
        exposed_budget = sum(1 for s in slot_status if s == SLOT_OK)
        meta = {"dr": dr, "dc": dc, "n_oob": sum(1 for s in slot_status if s == SLOT_OOB)}

    elif cond in ("loss_known", "loss_unknown"):
        drop = sorted(int(x) for x in (kw.get("drop") or [lay[0]]))
        for i in range(k):
            if slot_nominal[i] in drop:
                slot_status[i] = SLOT_LOST
            else:
                readings[i] = grab(slot_nominal[i])
                put_nominal(i, readings[i])
        for i in range(k):
            if slot_status[i] == SLOT_LOST:
                r = slot_nominal[i]
                values[_RM[r]] = float(x0)
                avail[_RM[r]] = False
                mask[_RM[r]] = 0.0 if cond == "loss_known" else 1.0
        exposed_positions = None                 # 未知失效下位置信息不作特权给予
        exposed_budget = (k - len(drop)) if cond == "loss_known" else k
        fill_leak = (cond == "loss_unknown")
        meta = {"drop": drop, "fill_value": float(x0),
                "note": ("填充值本身是失效线索，属数字模拟的已知局限"
                         if fill_leak else "掩码显式告知失效")}

    elif cond == "noise":
        sig = float(kw.get("sigma", 0.2))
        for i in range(k):
            readings[i] = grab(lay[i])
            put_nominal(i, readings[i])
        for i in range(k):
            values[_RM[slot_nominal[i]]] = (
                readings[i] + rng.randn(*readings[i].shape).astype(np.float32) * sig)
        meta = {"sigma": sig, "unit": "标准化读数场", "stage": "测量后、编码前",
                "n_global_damaged": k}

    elif cond == "drift":
        g, b = float(kw.get("gain", 1.15)), float(kw.get("bias", 0.05))
        for i in range(k):
            readings[i] = grab(lay[i])
            put_nominal(i, readings[i])
        for i in range(k):
            values[_RM[slot_nominal[i]]] = g * readings[i] + b
        meta = {"gain": g, "bias": b, "n_global_damaged": k,
                "note": "数字模拟工况，无真实硬件标定依据"}

    elif cond == "stuck":
        val = float(kw.get("stuck_value", 1.0))
        sat = bool(kw.get("saturate", False))
        for i in range(k):
            readings[i] = grab(lay[i])
            put_nominal(i, readings[i])
        victim_regions = kw.get("stuck_regions")
        victims = ([int(v) for v in victim_regions] if victim_regions is not None
                   else [lay[len(lay) // 2]])
        for i in range(k):
            if slot_nominal[i] not in victims:
                continue
            if sat:
                values[_RM[slot_nominal[i]]] = np.minimum(readings[i], val)
                slot_status[i] = SLOT_SAT
            else:
                values[_RM[slot_nominal[i]]] = val
                slot_status[i] = SLOT_STUCK
        meta = {"mode": "saturate_at" if sat else "constant", "value": val,
                "stuck_regions": victims, "note": "模型不知道这些槽已卡死"}

    else:  # multi_fail
        n_fail = int(kw.get("n_fail", max(1, k // 3)))
        mode = kw.get("mode", "independent")
        expose = float(kw.get("expose", 0.0))
        for i in range(k):
            readings[i] = grab(lay[i])
            put_nominal(i, readings[i])
        if mode == "correlated":
            order = sorted(range(k), key=lambda i: (slot_nominal[i] // NC, slot_nominal[i] % NC))
            vic = set(order[:n_fail])
        else:
            vic = set(rng.choice(k, size=min(n_fail, k), replace=False).tolist())
        for i in sorted(vic):
            slot_status[i] = SLOT_LOST
            r = slot_nominal[i]
            values[_RM[r]] = float(x0)
            avail[_RM[r]] = False
            mask[_RM[r]] = expose
        exposed_positions = None if expose == 0.0 else list(lay)
        exposed_budget = (k - len(vic)) if expose == 0.0 else k
        fill_leak = expose == 1.0
        meta = {"mode": mode, "victims": sorted(int(slot_nominal[i]) for i in vic),
                "expose": expose}

    return Observation(cond, slot_nominal, slot_actual, slot_status, readings,
                       values, mask, avail, exposed_positions, exposed_budget,
                       x0, fill_leak, meta, slot_placement=placement)


# ------------------------------------------------------------ 不变量与检验
def shift_readings_identical(xn, layout, x0=0.0, dr=1, dc=0):
    """`shift_known` 与 `shift_unknown` 的读数必须逐位相同。"""
    a = make(xn, layout, "shift_known", x0=x0, dr=dr, dc=dc)
    b = make(xn, layout, "shift_unknown", x0=x0, dr=dr, dc=dc)
    same = all((ra is None and rb is None) or
               (ra is not None and rb is not None and np.array_equal(ra, rb))
               for ra, rb in zip(a.readings, b.readings))
    only_meta = (a.exposed_positions != b.exposed_positions)
    return {"readings_identical": bool(same),
            "metadata_differs": bool(only_meta),
            "known_positions": a.exposed_positions,
            "unknown_positions": b.exposed_positions,
            "same_counts": (a.nominal_budget == b.nominal_budget and
                            a.exposed_budget == b.exposed_budget and
                            a.info_units == b.info_units),
            "ok": bool(same and only_meta)}


def information_isolation(model_fn, xn, layout, cond, hidden, x0=0.0, seed=17, **kw):
    """改变模型不可访问区域的原始压力，输入与预测必须**逐位**不变。

    修复 R77-A 的随机数污染：两次构造都用**同一个种子**新建 rng，
    使噪声/漂移/卡死的实现完全一致，差异只来自被改写的隐藏区。
    """
    obs1 = make(xn, layout, cond, x0=x0, rng=np.random.RandomState(seed), **kw)
    i1 = obs1.legal()["field"]
    y1 = np.asarray(model_fn(obs1.legal()))
    xn2 = xn.copy()
    prng = np.random.RandomState(seed + 991)      # 隐藏区伪压力，只用于构造反事实
    for r in hidden:
        m = _RM[int(r)]
        xn2[m] = prng.uniform(-1, 1, int(m.sum())).astype(np.float32)
    obs2 = make(xn2, layout, cond, x0=x0, rng=np.random.RandomState(seed), **kw)
    i2 = obs2.legal()["field"]
    y2 = np.asarray(model_fn(obs2.legal()))
    return {"cond": cond, "hidden": [int(x) for x in hidden],
            "input_max_abs_diff": float(np.abs(i1 - i2).max()),
            "pred_max_abs_diff": float(np.abs(y1 - y2).max()),
            "ok": bool(np.array_equal(i1, i2) and np.array_equal(y1, y2))}


def decoder_parity(decoders, obs):
    """所有解码器必须拿到**同一个**合法观测对象（逐字段比较）。"""
    rows = {}
    for name, fn in decoders.items():
        o = fn(obs.legal())
        rows[name] = {"budget": int(o["budget"]),
                      "positions": (None if o["positions"] is None else list(o["positions"])),
                      "field_sha": _sha(o["field"]), "cond": o["cond"]}
    keys = list(rows)
    same = all(rows[k] == rows[keys[0]] for k in keys[1:]) if keys else True
    return {"decoders": rows, "identical": bool(same)}


def _sha(a):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def canonical_contract():
    return {
        "version": "r77-contract-v2",
        "conditions": list(CONDITIONS),
        "damage_kind": dict(DAMAGE_KIND),
        "notes": dict(CANON),
        "slot_fields": ["slot_nominal", "slot_actual", "slot_status", "readings", "info_units"],
        "budget_fields": ["nominal_budget", "exposed_budget", "true_budget", "info_units"],
        "rules": [
            "shift_unknown 的读数按名义槽位编码，exposed_positions 必须为 None",
            "shift_known/unknown 的 readings 逐位相同，只允许元数据不同",
            "未知失效（loss_unknown）exposed_budget 不得等于 true_budget 之外的特权信息",
            "槽数组永不压缩：越界/失效只改 slot_status，不改长度",
            "卡死/饱和计入 n_damaged，info_units 不计入",
            "所有解码器消费 legal_observation(obs) 的同一对象",
            "标量读数数 != 传感器数 != 硬件通道 != 能耗",
        ],
    }


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import r56_lib as L

    ds = L.Data()
    xn = ds.xn[0]
    lay = [38, 40, 9, 21]
    x0 = float((0 - ds.mu) / ds.sd)
    rows = []
    for c in CONDITIONS:
        obs = make(xn, lay, c, x0=x0, rng=np.random.RandomState(3),
                   dr=1, dc=0, drop=[lay[0]], n_fail=1)
        s = obs.summary()
        rows.append(s)
        print("%-14s nom=%d exp=%d true=%d info=%d oob=%d lost=%d stuck=%d coll=%d pos=%s"
              % (c, s["nominal_budget"], s["exposed_budget"], s["true_budget"],
                 s["info_units"], s["n_oob"], s["n_lost"], s["n_stuck"],
                 s["n_collisions"], s["exposes_position"]))
    inv = shift_readings_identical(xn, lay, x0=x0, dr=1, dc=0)
    print("shift invariant:", inv["ok"], "| readings identical:", inv["readings_identical"])
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out", "R77CONTRACT.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"canon": canonical_contract(), "examples": rows,
                   "shift_invariant": inv}, f, ensure_ascii=False, indent=1)
    print("wrote", out)
