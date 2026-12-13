# -*- coding: utf-8 -*-
"""R77 · 折内拟合预处理（训练折独立），替代 R55 的全局归一化。

问题（R55–R76）
--------------
`r56_lib.Data.__new__` 用**全数据集**（含测试折主体）算 mu/sd：
    x  = log1p(P) / log1p(64);  mu = x.mean();  sd = x.std();  xn = (x - mu)/sd
`r63_japi3.make_batch` 的填充值 `x0 = (0 - mu)/sd` 也来自全数据集。
影响：两个标量（mu, sd）与一个填充常数进入每个样本的输入。
性质：这是**弱泄漏**（不能用它反推标签），但严格说违反"变换只在训练主体上拟合"，
      且使"折间公平比较"依赖一个全局常数。R55–R76 的所有数字都带这个口径。

本模块
------
`fit(ds, train_idx, fold, scope)` 只用 `train_idx` 的压力与标注拟合
(mu, sd, prior, meanE)，并给出 `x0`。参数可存盘、带版本号，保证
"权重 ↔ 配置 ↔ 归一化参数"一一对应。

**铁律**：冻结权重（`JAPI3_*.pt`）是在全局 mu/sd 下训练的。
用折内参数加载旧权重 = 改变输入分布，得到的不是"泄漏修复后的性能"，
而是一个未训练的错配模型。要比较必须重训（R77-B）。

用法
----
>>> pr = fit(ds, tr_idx, fold=0, scope="outer_train")
>>> xn = pr.apply(ds.P)          # 折内标准化后的全场
>>> x0 = pr.x0                   # 缺失填充值（与 mu/sd 同源）
>>> pr.to_json("_evidence/r77_prep/f0_outer.json")
>>> audit = leakage_audit(ds, folds=5, seed=0)   # 全局 vs 折内的差异报告
"""
import hashlib
import json
import os

import numpy as np

R, C, NJ = 192, 84, 14
NRG = 72
LOG_SCALE = float(np.log1p(64.0))
VERSION = "r77-prep-v1"


def _log(P):
    return (np.log1p(np.asarray(P, np.float32)) / LOG_SCALE).astype(np.float32)


def fold_stats(P, idx):
    """只用 idx 行估 (mu, sd)。与 r55_data 同一变换，只是拟合集不同。"""
    x = _log(P[idx])
    return float(x.mean()), float(x.std())


def fold_prior(J, V, idx):
    """只用 idx 的可见标注算均值姿态先验（像素坐标，与 r63.build_prior 同式）。"""
    Jv = np.asarray(J, np.float32)[idx]
    Vv = np.asarray(V)[idx] > 0
    out = np.zeros((NJ, 2), np.float32)
    for j in range(NJ):
        m = Vv[:, j]
        out[j] = Jv[m, j].mean(0) if m.any() else Jv[:, j].mean(0)
    return out


def region_energy(P, idx):
    """72 区平均（对数）能量，只用 idx 行；与 r55_sparse.region_energy 同口径。

    用 reshape 求均值（分区是 12×6 的整齐块），避免对 72 个区各扫一遍全场。
    """
    x = _log(np.asarray(P)[idx])
    return x.reshape(len(x), 12, RH_, 6, CW_).mean((0, 2, 4)).reshape(-1).astype(np.float32)


RH_, CW_ = 16, 14


_RID = None


def _region_id():
    global _RID
    if _RID is None:
        rid = np.zeros((R, C), np.int32)
        rb = np.linspace(0, R, 13).astype(int)
        cb = np.linspace(0, C, 7).astype(int)
        for i in range(12):
            for j in range(6):
                rid[rb[i]:rb[i + 1], cb[j]:cb[j + 1]] = i * 6 + j
        _RID = rid
    return _RID


class Preproc:
    """一次拟合的预处理参数（不可变语义：把值复制进来）。"""

    def __init__(self, mu, sd, prior, meanE, fold, scope, subjects):
        self.version = VERSION
        self.mu = float(mu)
        self.sd = float(sd)
        self.prior = np.array(prior, np.float32)       # (14,2) 像素坐标
        self.meanE = np.array(meanE, np.float32)       # (72,)
        self.fold = int(fold)
        self.scope = str(scope)
        self.subjects = sorted(int(s) for s in subjects)
        self.x0 = float((0.0 - self.mu) / self.sd)     # 缺失填充值

    # ---- 变换
    def apply(self, P):
        """全场标准化：返回与输入同形状的 float32。"""
        return ((_log(P) - self.mu) / self.sd).astype(np.float32)

    def apply_idx(self, P, idx):
        return ((_log(np.asarray(P)[idx]) - self.mu) / self.sd).astype(np.float32)

    def fill(self, xn, keep):
        """按掩码填充：未读位置取 x0（"无接触"基线），其余保留读数。"""
        keep = keep.astype(np.float32)
        return (xn * keep + self.x0 * (1.0 - keep)).astype(np.float32)

    # ---- 序列化
    def to_dict(self):
        d = {"version": self.version, "fold": self.fold, "scope": self.scope,
             "mu": self.mu, "sd": self.sd, "x0": self.x0,
             "prior_px": self.prior.tolist(), "mean_energy": self.meanE.tolist(),
             "n_subjects": len(self.subjects),
             "subjects_sha256": hashlib.sha256(
                 (",".join(str(s) for s in self.subjects)).encode()).hexdigest()}
        return d

    def to_json(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        d = self.to_dict()
        d["subjects"] = self.subjects
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
        return path

    @classmethod
    def from_json(cls, path):
        d = json.load(open(path, encoding="utf-8"))
        if d.get("version") != VERSION:
            raise ValueError("preproc version mismatch: %r != %r" % (d.get("version"), VERSION))
        return cls(d["mu"], d["sd"], np.array(d["prior_px"], np.float32),
                   np.array(d["mean_energy"], np.float32), d["fold"], d["scope"],
                   d.get("subjects", []))


def fit(P, J, V, idx, sid, fold, scope):
    """在 idx 指定的主体/帧上拟合全部预处理量。"""
    mu, sd = fold_stats(P, idx)
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("degenerate sd=%r" % (sd,))
    return Preproc(mu, sd, fold_prior(J, V, idx), region_energy(P, idx),
                   fold, scope, np.unique(sid[idx]))


def fit_from_ds(ds, idx, fold, scope):
    return fit(ds.P, ds.J, ds.V, idx, ds.sid, fold, scope)


# ------------------------------------------------------------------ 嵌套协议
def outer_split(ds, folds=5, seed=0):
    """与 r55_data.SLP.folds 完全一致（受试者隔离）。返回 [(tr, te), ...]。"""
    subs = np.unique(ds.sid)
    perm = np.random.RandomState(seed).permutation(len(subs))
    out = []
    for f in range(folds):
        te_s = set(subs[perm[f::folds]].tolist())
        m = np.array([s in te_s for s in ds.sid])
        out.append((np.where(~m)[0], np.where(m)[0]))
    return out


def inner_split(ds, tr_idx, groups=4, seed=4321):
    """内层受试者分组（与 r69_lib.inner_groups 同义：按主体切，不按帧）。"""
    subs = np.unique(ds.sid[tr_idx])
    perm = np.random.RandomState(seed).permutation(len(subs))
    out = []
    for g in range(groups):
        te_s = set(subs[perm[g::groups]].tolist())
        m = np.array([s in te_s for s in ds.sid[tr_idx]])
        out.append((tr_idx[~m], tr_idx[m]))
    return out


def nested_preproc(ds, fold, groups=4, outer_seed=0, inner_seed=4321):
    """返回 (outer_preproc, [inner_preproc...])。

    - outer_preproc: 只用外层训练主体 → 用于外层模型训练/评估。
    - inner_preproc[g]: 只用内层训练主体（= 外层训练 − 内层留出组）→ 用于
      为 fold 选布局时的设计侧模型。**内层留出组的主体不参与任何统计量。**
    """
    tr, te = outer_split(ds)[fold]
    outer = fit_from_ds(ds, tr, fold, "outer_train")
    inner = []
    for g, (itr, ite) in enumerate(inner_split(ds, tr, groups, inner_seed)):
        inner.append(fit_from_ds(ds, itr, fold, "inner_train_g%d" % g))
    return outer, inner, (tr, te)


def nested_alpha(strict=True):
    """说明性常量：R72 的岭回归 α 选择口径。

    R72（`r72_xdec.cv_alpha`）在 fold F 的**外层训练集全部主体**上做 4 折 CV。
    对"报告 fold F 的测试折误差"是合法的（测试主体不参与）；但在 R69 的嵌套
    选点里，内层留出组 g 的主体**可能**进入 α 的 CV 训练部分（CV 分折 seed=11
    与内层 seed=4321 不同），属超参级弱污染。
    R77-B 必须用 `strict=True`：对每个内层折单独在 itr 上选 α。
    """
    return {"policy": "strict_inner" if strict else "outer_train_cv",
            "r72_actual": "outer_train_cv",
            "r72_note": "内层留出组可能参与 alpha 拟合；效应为超参级，非标签泄漏",
            "r72_needs_rerun": True}


# ------------------------------------------------------------------ 泄漏审计
def leakage_audit(ds, folds=5, seed=0):
    """量化"全局 vs 折内"预处理差异，并逐项标注已知泄漏通道的状态。

    不评估性能（不做"换参数后精度变化 = 泄漏影响"的错误归因）。
    """
    glob_mu, glob_sd = float(ds.mu), float(ds.sd)
    rows = []
    for f, (tr, te) in enumerate(outer_split(ds, folds, seed)):
        mu, sd = fold_stats(ds.P, tr)
        xn_g = (ds.x - glob_mu) / glob_sd     # 全局口径（R55–R76 实际使用）
        xn_f = (ds.x - mu) / sd               # 折内口径
        d_all = float(np.abs(xn_g - xn_f).mean())
        d_te = float(np.abs(xn_g[te] - xn_f[te]).mean())
        rows.append({"fold": f, "mu_train": mu, "sd_train": sd,
                     "d_mu_over_sd": (mu - glob_mu) / glob_sd,
                     "d_sd_over_sd": (sd - glob_sd) / glob_sd,
                     "mean_abs_dxn_all": d_all, "mean_abs_dxn_test": d_te,
                     "x0_global": (0.0 - glob_mu) / glob_sd,
                     "x0_fold": (0.0 - mu) / sd})
    channels = [
        {"id": "P1", "name": "归一化 mu/sd 用全数据集",
         "status": "LEAK(weak)", "fixed_in": "r77_prep.Preproc",
         "note": "两个标量 + 填充常数；不能反推标签，但违反训练折独立"},
        {"id": "P2", "name": "缺失填充值 x0 用全数据集 mu/sd",
         "status": "LEAK(weak)", "fixed_in": "r77_prep.Preproc.x0"},
        {"id": "P3", "name": "均值姿态先验用测试主体",
         "status": "OK", "fixed_in": "r63.build_prior 只用 tr；r77_prep 同",
         "note": "r63 build_prior(ds, tr) 已正确隔离"},
        {"id": "P4", "name": "区域能量 meanE 用测试主体",
         "status": "OK", "fixed_in": "r69_lib.build_cand 用折内压力场 (tr)",
         "note": "需逐脚本人工确认；r69_lib 用 ds.P[tr]"},
        {"id": "P5", "name": "候选布局成员资格读测试折评估结果",
         "status": "OK", "fixed_in": "r69_lib.build_cand 只用 ORD/OOF + 折内场",
         "note": "R67 已修；R72 复述"},
        {"id": "P6", "name": "内层 OOF 的 alpha 用内层留出组主体",
         "status": "SUSPECT", "fixed_in": "r77_prep.nested_alpha(strict=True) 未运行",
         "note": "超参级；R77-B 重跑"},
        {"id": "P7", "name": "同一姿态不同覆盖条件跨折",
         "status": "OK", "fixed_in": "folds 按 sid 分组",
         "note": "cov 条件不改变 sid，故不跨折"},
        {"id": "P8", "name": "从完整压力场算部署时不可得的特征",
         "status": "WATCH", "fixed_in": "r77_measure / r77_contract",
         "note": "仅允许读被测区域；聚合不得回传内部像素"},
    ]
    return {"version": VERSION, "global": {"mu": glob_mu, "sd": glob_sd},
            "folds": rows, "channels": channels,
            "n_leak_weak": sum(1 for c in channels if c["status"].startswith("LEAK")),
            "n_suspect": sum(1 for c in channels if c["status"] == "SUSPECT"),
            "policy": ("冻结权重必须继续配全局 mu/sd 才能复现 R55–R76 数字；"
                       "R77-B 新训练一律用 fold-内参数，二者不可混用。")}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import r56_lib as L

    ds = L.Data()
    rep = leakage_audit(ds)
    for r in rep["folds"]:
        print("fold%d  d_mu/sd=%+.4f  d_sd/sd=%+.4f  mean|Δxn| all=%.4f test=%.4f"
              % (r["fold"], r["d_mu_over_sd"], r["d_sd_over_sd"],
                 r["mean_abs_dxn_all"], r["mean_abs_dxn_test"]))
    print("weak leaks:", rep["n_leak_weak"], "suspect:", rep["n_suspect"])
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r62_out", "R77PREP.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print("wrote", out)
