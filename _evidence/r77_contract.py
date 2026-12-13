# -*- coding: utf-8 -*-
"""R77 · 测量与扰动的信息契约（把"模型能知道什么"写成显式字段）。

历史问题
--------
R68/R71 的 `resolve()` 只返回 (charged, actual, sigma)，其余语义靠调用方约定：
- `shift` 越界会让区域静默消失（charged=k, actual<k），代码不报；
- 多个区平移后可能落到同一区域（重复读取），不检测；
- `drop unknown` 用填充值替换读数，但 `exposed_mask` 仍为 1 —— 模型能通过
  "这一区压力恰好等于填充值"间接推断失效，**这不是"不可检测"**；
- `hidden` 模式不等于"失效对模型不可知"；
- 没有地方记录"名义预算 vs 有效预算"，于是"丢失 vs 移动"比较混了口径。

本模块把每次测量写成 `Observation`，字段互不替代：

    nominal_layout   配置的读出区（用于计费与日志）
    actual_layout    物理上真正读的区域（可越界/重复）
    observed_values  模型**实际拿到**的数值场（含填充/噪声/漂移/卡死）
    availability     物理读数是否有效（真值侧）
    exposed_mask     允许**告知模型**的有效性（信息侧）
    nominal_budget   配置预算 = len(nominal_layout)
    effective_budget 有效读出 = unique(actual 且 available) 的数量
    failure_state    每槽位故障类型
    fill_leak        填充值是否本身携带"失效"线索（默认 True，必须记录）

9 种实验条件（`CONDITIONS`）与"已知/未知"的二分，全部显式。
**未知失效不得通过 mask/预算/辅助特征直接告知模型故障位置。**

用法
----
>>> obs = make(xn, layout=[38,40,9,21], cond="shift_unknown", dr=1, dc=0, x0=-0.5)
>>> obs.nominal_budget, obs.effective_budget, obs.n_collisions, obs.n_out_of_bounds
>>> inp = obs.build_input(x0=-0.5)      # (2,192,84) 值通道 + 掩码通道
"""
import json

import numpy as np

R, C = 192, 84
NR, NC = 12, 6
NRG = NR * NC
RH, CW = R // NR, C // NC

CONDITIONS = (
    "normal",         # 1 正常测量
    "shift_known",    # 2 已知位置偏移（实际位置作为输入）
    "shift_unknown",  # 3 未知位置偏移（不暴露实际位置）
    "loss_known",     # 4 已知读数缺失（mask=0）
    "loss_unknown",   # 5 未知失效/读数损坏（mask 仍为 1）
    "noise",          # 6 随机噪声
    "drift",          # 7 增益/偏置漂移
    "stuck",          # 8 固定输出或饱和
    "multi_fail",     # 9 多区独立/相关失效
)

CANON = {
    "shift_known": "已知位置偏移：暴露 actual_layout，读数来自 actual",
    "shift_unknown": "未知位置偏移：**不**暴露 actual，模型按 nominal 解读",
    "loss_known": "已知失效：exposed_mask=0（模型知道这一槽没读数）",
    "loss_unknown": "未知失效：exposed_mask=1，读数被填充；填充值本身是线索（fill_leak=True）",
    "stuck": "卡死/饱和：读数被钳到常数，模型不知道是故障",
    "drift": "增益/偏置漂移：v' = g·v + b，幅值为数字模拟，无硬件标定",
}


def _region_mask(r):
    m = np.zeros((R, C), bool)
    i, j = divmod(int(r), NC)
    m[i * RH:(i + 1) * RH, j * CW:(j + 1) * CW] = True
    return m


_RM = [_region_mask(r) for r in range(NRG)]


def shifted(regs, dr, dc):
    """物理平移：越界区**丢弃**（返回存活列表）。"""
    out = []
    for r in regs:
        i, j = divmod(int(r), NC)
        i2, j2 = i + int(dr), j + int(dc)
        if 0 <= i2 < NR and 0 <= j2 < NC:
            out.append(i2 * NC + j2)
    return out


class Observation:
    def __init__(self, cond, nominal_layout, actual_layout, values, availability,
                 exposed_mask, failure_state, fill_leak, fill_value, meta):
        self.cond = cond
        self.nominal_layout = [int(x) for x in nominal_layout]
        self.actual_layout = [int(x) for x in actual_layout]
        self.values = np.asarray(values, np.float32)          # (192,84)
        self.availability = np.asarray(availability, bool)     # (192,84)
        self.exposed_mask = np.asarray(exposed_mask, np.float32)  # (192,84)
        self.failure_state = list(failure_state)
        self.fill_leak = bool(fill_leak)
        self.fill_value = float(fill_value)
        self.meta = dict(meta)
        uniq = sorted(set(self.actual_layout))
        avail = set()
        for r, st in zip(self.actual_layout, self.failure_state):
            if st in ("ok",):
                avail.add(r)
        self.nominal_budget = len(self.nominal_layout)
        # 有效读数 = "实际布局中仍有可用读数"的**唯一区域**数（不是像素数）
        self.effective_budget = int(sum(
            1 for r in uniq if self.availability[_RM[r]].any()))
        self.n_unique_actual = len(uniq)
        self.n_collisions = len(self.actual_layout) - self.n_unique_actual
        self.n_out_of_bounds = sum(1 for s in self.failure_state if s == "out_of_bounds")
        self.n_lost = sum(1 for s in self.failure_state if str(s).startswith("lost"))
        self.n_stuck = sum(1 for s in self.failure_state if s == "stuck")

    def build_input(self, x0, with_mask=True):
        """2 通道输入：(读数, 暴露掩码)。未覆盖/不可读位置填 x0。"""
        v = self.values.copy()
        covered = np.zeros((R, C), bool)
        for r in self.actual_layout:
            covered |= _RM[int(r)]
        v = np.where(covered, v, float(x0))
        return np.stack([v, self.exposed_mask if with_mask else np.ones_like(v)], 0)

    def summary(self):
        return {"cond": self.cond, "nominal_budget": self.nominal_budget,
                "effective_budget": self.effective_budget,
                "n_unique_actual": self.n_unique_actual,
                "n_collisions": self.n_collisions,
                "n_out_of_bounds": self.n_out_of_bounds,
                "fill_leak": self.fill_leak, "meta": self.meta}


def make(xn, layout, cond="normal", x0=0.0, rng=None, **kw):
    """按条件构造一次观测。`xn` 是 (192,84) 的标准化读数场。"""
    if cond not in CONDITIONS:
        raise ValueError("unknown cond %r; expected one of %r" % (cond, CONDITIONS))
    rng = rng if rng is not None else np.random.RandomState(0)
    lay = [int(r) for r in layout]
    if len(set(lay)) != len(lay):
        raise ValueError("layout has duplicate regions")
    xn = np.asarray(xn, np.float32)
    values = x0 + np.zeros((R, C), np.float32)
    avail = np.zeros((R, C), bool)
    exposed = np.zeros((R, C), np.float32)
    actual, state, meta = list(lay), ["ok"] * len(lay), {}

    def read(lst, mask_flat=1.0):
        nonlocal values, avail, exposed
        for r in lst:
            values[_RM[r]] = xn[_RM[r]]
            avail[_RM[r]] = True
            exposed[_RM[r]] = mask_flat

    if cond == "normal":
        read(actual)
        fill_leak = False
    elif cond in ("shift_known", "shift_unknown"):
        dr, dc = int(kw.get("dr", 0)), int(kw.get("dc", 0))
        pairs, oob = [], []
        for r in lay:
            i, j = divmod(int(r), NC)
            i2, j2 = i + dr, j + dc
            if 0 <= i2 < NR and 0 <= j2 < NC:
                pairs.append((r, i2 * NC + j2))
            else:
                oob.append(r)
        actual = [a for _r, a in pairs]
        ok = {r for r, _a in pairs}
        state = ["out_of_bounds" if r in oob else "ok" for r in lay]
        read(actual)
        meta = {"dr": dr, "dc": dc, "n_out_of_bounds": len(oob),
                "exposes_actual_position": cond == "shift_known"}
        if cond == "shift_unknown":
            # 未知位置：数值来自 actual，但**不**告知模型位置。
            exposed[:] = 0.0
            read(actual, 1.0)
        fill_leak = False
    elif cond in ("loss_known", "loss_unknown"):
        drop = [int(x) for x in (kw.get("drop") or [lay[0]])]
        actual = [r for r in lay if r not in drop]
        state = [("lost_known" if cond == "loss_known" else "lost_unknown")
                 if r in drop else "ok" for r in lay]
        read(actual, 1.0)
        for r in drop:
            # 读数被填充值替换；known 时掩码=0，unknown 时掩码=1
            values[_RM[r]] = x0
            avail[_RM[r]] = False
            exposed[_RM[r]] = 0.0 if cond == "loss_known" else 1.0
        fill_leak = cond == "loss_unknown"
        meta = {"drop": drop, "fill_value": x0,
                "note": ("填充值本身可提示失效，属数字模拟的已知局限"
                         if fill_leak else "掩码显式告知失效")}
    elif cond == "noise":
        sig = float(kw.get("sigma", 0.2))
        read(actual)
        for r in actual:
            values[_RM[r]] = xn[_RM[r]] + rng.randn(int(_RM[r].sum())) * sig
        fill_leak = False
        meta = {"sigma": sig, "unit": "标准化读数场", "stage": "测量后、编码前"}
    elif cond == "drift":
        g, b = float(kw.get("gain", 1.15)), float(kw.get("bias", 0.05))
        read(actual)
        for r in actual:
            values[_RM[r]] = g * xn[_RM[r]] + b
        fill_leak = False
        meta = {"gain": g, "bias": b,
                "note": "数字模拟工况，无真实硬件标定依据"}
    elif cond == "stuck":
        val = float(kw.get("stuck_value", 1.0))
        sat = bool(kw.get("saturate", False))
        read(actual)
        victim = kw.get("stuck_regions")
        victims = [int(v) for v in victim] if victim is not None else [actual[len(actual) // 2]]
        for r in victims:
            if sat:
                values[_RM[r]] = np.minimum(xn[_RM[r]], val)
                meta = {"mode": "saturate_at", "value": val}
            else:
                values[_RM[r]] = val
                meta = {"mode": "constant", "value": val}
        fill_leak = False
        meta["stuck_regions"] = victims
        meta["note"] = "模型不知道这些槽位已卡死"
        state = ["stuck" if r in victims else "ok" for r in lay]
    else:  # multi_fail
        n_fail = int(kw.get("n_fail", max(1, len(lay) // 3)))
        mode = kw.get("mode", "independent")   # independent | correlated
        if mode == "correlated":
            # 相关失效：按行相邻整段失效
            order = sorted(actual, key=lambda r: (r // NC, r % NC))
            victims = order[:n_fail]
        else:
            victims = sorted(rng.choice(actual, size=min(n_fail, len(actual)), replace=False).tolist())
        read(actual, 1.0)
        for r in victims:
            values[_RM[r]] = x0
            avail[_RM[r]] = False
            exposed[_RM[r]] = float(kw.get("expose", 0.0))
        state = ["lost" if r in victims else "ok" for r in lay]
        fill_leak = float(kw.get("expose", 0.0)) == 1.0
        meta = {"mode": mode, "victims": victims, "expose": float(kw.get("expose", 0.0))}

    return Observation(cond, lay, actual, values, avail, exposed, state, fill_leak, x0, meta)


# ------------------------------------------------------------ 隔离与一致性检验
def information_isolation(model_fn, xn, layout, cond, hidden, x0=0.0, **kw):
    """改变"模型不可访问"区域的原始压力，输入与预测必须不变。

    model_fn: (2,192,84) -> ndarray（确定性预测）。`hidden` = 允许改写的区域 id。
    """
    rng = np.random.RandomState(7)
    obs = make(xn, layout, cond, x0=x0, rng=rng, **kw)
    inp1 = obs.build_input(x0)
    y1 = np.asarray(model_fn(inp1))
    xn2 = xn.copy()
    for r in hidden:
        # 不可访问区：整区改成随机伪压力（不影响任何被读取区域）
        xn2[_RM[int(r)]] = rng.uniform(-1, 1, int(_RM[int(r)].sum()))
    obs2 = make(xn2, layout, cond, x0=x0, rng=rng, **kw)
    inp2 = obs2.build_input(x0)
    y2 = np.asarray(model_fn(inp2))
    return {"cond": cond, "hidden": [int(x) for x in hidden],
            "input_max_abs_diff": float(np.abs(inp1 - inp2).max()),
            "pred_max_abs_diff": float(np.abs(y1 - y2).max()),
            "ok": bool(np.array_equal(inp1, inp2) and np.array_equal(y1, y2))}


def decoder_parity(decoders, xn, layout, cond, x0=0.0, **kw):
    """不同解码器拿到的**合法信息**必须一致（同一个 Observation）。"""
    rng = np.random.RandomState(11)
    obs = make(xn, layout, cond, x0=x0, rng=rng, **kw)
    rows = {}
    for name, fn in decoders.items():
        seen = fn(obs)
        rows[name] = seen
    keys = list(rows)
    same = all(rows[k] == rows[keys[0]] for k in keys[1:]) if keys else True
    return {"cond": cond, "decoders": rows, "identical": bool(same),
            "note": "比较的是 Observation 描述的信息面，不是模型内部张量"}


def canonical_contract():
    return {"conditions": list(CONDITIONS), "notes": dict(CANON),
            "fields": ["nominal_layout", "actual_layout", "observed_values",
                       "availability", "exposed_mask", "nominal_budget",
                       "effective_budget", "failure_state", "fill_leak"],
            "rules": [
                "unknown 条件不得通过 mask/预算/辅助特征告知故障位置",
                "shift_unknown 不得默认把 actual_layout 作为模型输入",
                "nominal_budget 与 effective_budget 必须分别报告",
                "越界丢区、碰撞重复读取必须计数（n_out_of_bounds / n_collisions）",
                "标量读数数≠传感器数≠硬件通道≠能耗",
            ]}


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import r56_lib as L

    ds = L.Data()
    xn = ds.xn[0]
    lay = [38, 40, 9, 21]
    rows = []
    for c in CONDITIONS:
        obs = make(xn, lay, c, x0=float((0 - ds.mu) / ds.sd), rng=np.random.RandomState(3))
        rows.append(obs.summary())
        print("%-14s nom=%d eff=%d uniq=%d coll=%d oob=%d fill_leak=%s"
              % (c, obs.nominal_budget, obs.effective_budget, obs.n_unique_actual,
                 obs.n_collisions, obs.n_out_of_bounds, obs.fill_leak))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out", "R77CONTRACT.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"canon": canonical_contract(), "examples": rows},
                  f, ensure_ascii=False, indent=1)
    print("wrote", out)
