# -*- coding: utf-8 -*-
"""R60 | 统一实验核：任务锁 / 显存准入 / 原子写入 / 可微软解码 / 骨长约束 / 统一评测

设计约束（对应 R60 指令 E 节）:
  * 任务锁: 一个 (algo, fold) 同一时刻只允许一个进程写，避免产物覆盖
  * 显存准入: 拿不到足够空闲显存就等待，不抢跑导致 OOM
  * 原子写入: 先写 .tmp 再 os.replace，重启后只可能看到完整 JSON
  * 独立 Run 目录: _runs_R60/<tag>/，每个 run 自带 cfg 与 result
  * 断点续训: checkpoint 每 N step 落盘，--resume 直接从最近 ckpt 继续

评测口径与 R55C/R56 完全一致（r55_data.joint_err，仅可见关节 nanmean），
以便与 plain 0.06126 / mask 0.08362 / gen-flow 0.0739 直接比较。
"""
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import r55_sparse as SP  # noqa: E402
import r56_lib as L  # noqa: E402
from r55_data import C, NJ, R, decode, joint_err  # noqa: E402

RUND = os.path.join(HERE, "..", "_runs_R60")
RUND = os.path.abspath(RUND)
os.makedirs(RUND, exist_ok=True)
LOCKD = os.path.join(RUND, ".locks")
os.makedirs(LOCKD, exist_ok=True)

# SLP 14 关节拓扑（j13 head - j12 neck; 左 j8/j7/j6, 右 j9/j10/j11;
# 髋 j2/j3, 膝 j1/j4, 踝 j0/j5）。顺序由 R55 数据扫描确认。
BONES = [(13, 12), (12, 8), (12, 9), (8, 7), (9, 10), (7, 6), (10, 11),
         (12, 2), (12, 3), (2, 1), (3, 4), (1, 0), (4, 5)]
BONE_NAMES = ["head-neck", "neck-shL", "neck-shR", "shL-elL", "shR-elR",
              "elL-wrL", "elR-wrR", "neck-hipL", "neck-hipR",
              "hipL-knL", "hipR-knR", "knL-anL", "knR-anR"]


def _dev():
    import torch
    return torch.device("cpu" if os.environ.get("R60_DEV") == "cpu"
                        else ("cuda" if torch.cuda.is_available() else "cpu"))


# ------------------------------------------------------------------ 基础设施
def atomic_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1,
                  default=lambda o: (float(o) if isinstance(o, np.floating)
                                     else int(o) if isinstance(o, np.integer)
                                     else list(o) if isinstance(o, np.ndarray) else str(o)))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class TaskLock:
    """跨进程任务锁。拿不到就抛，由调用方决定排队还是跳过。"""

    def __init__(self, name, timeout=0):
        self.p = os.path.join(LOCKD, name + ".lock")
        self.fd = None
        t0 = time.time()
        while True:
            try:
                self.fd = os.open(self.p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(self.fd, b"%d" % os.getpid())
                break
            except FileExistsError:
                # 陈旧锁清理（进程已死）
                try:
                    pid = int(open(self.p).read().strip() or 0)
                except Exception:
                    pid = 0
                alive = False
                if pid:
                    try:
                        os.kill(pid, 0)
                        alive = True
                    except OSError:
                        alive = False
                if not alive:
                    try:
                        os.remove(self.p)
                    except OSError:
                        pass
                    continue
                if time.time() - t0 > timeout:
                    raise RuntimeError("lock busy: %s (pid %d)" % (name, pid))
                time.sleep(20)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        try:
            if self.fd is not None:
                os.close(self.fd)
        except OSError:
            pass
        try:
            os.remove(self.p)
        except OSError:
            pass


def gpu_free_mb():
    """返回 (free_mb, total_mb)；无 GPU 返回 (0,0)。"""
    import subprocess
    try:
        o = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total",
             "--format=csv,noheader,nounits"], timeout=15).decode()
        f, t = o.strip().split("\n")[0].split(",")
        return int(f), int(t)
    except Exception:
        return 0, 0


def wait_gpu(need_mb=4000, max_wait_s=7200, verbose=True):
    if max_wait_s <= 0:
        return True
    t0 = time.time()
    while True:
        f, t = gpu_free_mb()
        if f >= need_mb:
            if verbose:
                print("[gpu] free %d/%d MB -> admit (waited %.0fs)" % (f, t, time.time() - t0),
                      flush=True)
            return True
        if time.time() - t0 > max_wait_s:
            if verbose:
                print("[gpu] timeout after %.0fs (free %d MB)" % (time.time() - t0, f), flush=True)
            return False
        if verbose and int(time.time() - t0) % 120 < 20:
            print("[gpu] waiting, free %d/%d MB, %.0fs" % (f, t, time.time() - t0), flush=True)
        time.sleep(20)


def run_dir(tag):
    d = os.path.join(RUND, tag)
    os.makedirs(d, exist_ok=True)
    return d


# ------------------------------------------------------------------ 数据/条件
def data():
    return L.Data()


def prep_fold(fold):
    ds = data()
    tr, te = ds.folds(5, 0)[fold]
    x0 = float((0.0 - ds.mu) / ds.sd)
    return ds, tr, te, x0


def keep_of(k, n, policy, meanE, energy=None, seed=0):
    if policy == "full" or k >= SP.NRG:
        return None
    if policy == "center":
        sel = np.tile(SP.sel_center(k, meanE), (n, 1))
    elif policy == "random":
        sel = SP.sel_random(k, n, np.random.RandomState(seed))
    elif policy == "oracle":
        sel = SP.sel_oracle(k, energy)
    else:
        raise ValueError(policy)
    return SP.mask_from_regions(sel)


def make_input(xn, keep, x0):
    if keep is None:
        return np.stack([xn, np.ones_like(xn)], 1)
    m = keep.astype(np.float32)
    return np.stack([xn * m + x0 * (1.0 - m), m], 1)


def budget_vec(k):
    """预算条件向量：读出份额 + log 份额（供 FiLM/专家路由）。"""
    f = k / float(SP.NRG)
    return np.array([f, np.log(max(f, 1e-3))], np.float32)


# ------------------------------------------------------------------ 可微组件
def soft_coords(hm, win=5, beta=1.0):
    """热图 -> 亚像素坐标（可微）。argmax 位置 detach，窗口内 softmax 质心。

    R58 已验证与真实 decode（argmax+thr 质心）差 0.11 px（beta 0.5~1.0）。
    hm (B,J,H,W) -> (B,J,2) 像素坐标。
    """
    import torch
    n, J, H, W = hm.shape
    flat = hm.reshape(n, J, -1)
    am = flat.detach().argmax(-1)
    ay, ax = torch.div(am, W, rounding_mode="floor"), am % W
    r = win // 2
    dy = torch.arange(-r, r + 1, device=hm.device)
    ys = (ay[..., None] + dy).clamp(0, H - 1)
    xs = (ax[..., None] + dy).clamp(0, W - 1)
    yy = ys[..., :, None].expand(n, J, win, win)
    xx = xs[..., None, :].expand(n, J, win, win)
    idx = (yy * W + xx).reshape(n, J, -1)
    v = flat.gather(-1, idx).reshape(n, J, win, win)
    w = torch.softmax(beta * v.reshape(n, J, -1), -1).reshape(n, J, win, win)
    cx = (w * xx.float()).sum((2, 3))
    cy = (w * yy.float()).sum((2, 3))
    return torch.stack([cx, cy], -1)


def bone_prior(J, V, idx=None):
    """训练集上每根骨的稳健均长与尺度。返回 (L, s, cv) 各 (nb,)。

    只在两端都可见的帧上统计（V=0 处 J 是占位值，参与会造成假的长尾）。
    尺度用 IQR/1.349 而非 MAD：骨长分布在 2D 投影下是重尾的，MAD 会低估。
    """
    if idx is None:
        idx = np.arange(len(J))
    vis = (V > 0)
    nb = len(BONES)
    Lp = np.ones(nb, np.float32)
    sp = np.ones(nb, np.float32)
    cv = np.ones(nb, np.float32)
    for i, (a, b) in enumerate(BONES):
        ok = vis[idx, a] & vis[idx, b]
        d = np.linalg.norm(J[idx][ok, a] - J[idx][ok, b], axis=-1)
        if len(d) < 30:
            continue
        q1, med, q3 = np.percentile(d, [25, 50, 75])
        Lp[i] = float(med)
        sp[i] = float(max((q3 - q1) / 1.349, 1e-2))
        cv[i] = float(sp[i] / max(med, 1e-2))
    return Lp, sp, cv


def bone_loss(pred, Lp, sp, vis=None, bones=None, wbone=1.0):
    """pred (B,J,2) 归一化坐标；按骨长稳健尺度归一化后惩罚偏差。

    vis (B,J) bool 时只在两端都可见的样本上计该项——与评测口径一致
    （不可见关节不参与任务误差，也不应被约束）。
    """
    import torch
    bidx = list(range(len(BONES))) if bones is None else list(bones)
    if not bidx:
        return torch.zeros((), device=pred.device)
    Lp_t = torch.as_tensor(Lp, device=pred.device, dtype=pred.dtype)
    sp_t = torch.as_tensor(sp, device=pred.device, dtype=pred.dtype)
    tot = 0.0
    nvalid = 0
    for i in bidx:
        a, b = BONES[i]
        d = torch.linalg.norm(pred[:, a] - pred[:, b], dim=-1)
        r2 = ((d - Lp_t[i]) / sp_t[i]) ** 2
        if vis is None:
            tot = tot + r2.mean()
            nvalid += 1
        else:
            m = (vis[:, a] & vis[:, b]).float()
            if float(m.sum()) < 1.0:
                continue
            tot = tot + (r2 * m).sum() / m.sum()
            nvalid += 1
    if nvalid == 0:
        return torch.zeros((), device=pred.device)
    return wbone * tot / nvalid


def task_loss(pred, gt, vis, w=None):
    """掩码 L2（像素单位），只在可见关节上平均。"""
    import torch
    m = (vis > 0).float()
    d2 = ((pred - gt) ** 2).sum(-1)
    if w is not None:
        d2 = d2 * w
    return (d2 * m).sum() / m.sum().clamp(min=1.0)


# ------------------------------------------------------------------ 统一评测
def eval_heatmap(model, fold, k, policy="center", bs=256, meanE=None, energy=None,
                 seed=0, limit=None):
    import torch
    ds, tr, te, x0 = prep_fold(fold)
    if limit:
        te = te[:limit]
    xn, J, V = ds.xn, ds.J, ds.V
    if meanE is None:
        meanE = SP.region_energy(ds.P[tr]).mean(0)
    if energy is None and policy == "oracle":
        energy = SP.region_energy(ds.P[te])
    keep = keep_of(k, len(te), policy, meanE, energy, seed)
    inp = make_input(xn[te], keep, x0)
    preds = []
    model.eval()
    import contextlib
    dv = _dev()
    with torch.no_grad():
        for i in range(0, len(te), bs):
            xb = torch.from_numpy(inp[i:i + bs]).to(dv)
            with (torch.autocast("cuda", dtype=torch.bfloat16) if dv.type == "cuda"
                  else contextlib.nullcontext()):
                hm = model(xb)
            preds.append(decode(hm.float().cpu().numpy()))
    p = np.concatenate(preds)
    e = joint_err(p, J[te], V[te])
    return float(np.nanmean(e)), int(np.sum(~np.isnan(e)))


def eval_coords(pred_fn, fold, k, policy="center", bs=256, seed=0, limit=None):
    """pred_fn(inp ndarray) -> (n,14,2) 像素坐标。"""
    ds, tr, te, x0 = prep_fold(fold)
    if limit:
        te = te[:limit]
    xn, J, V = ds.xn, ds.J, ds.V
    meanE = SP.region_energy(ds.P[tr]).mean(0)
    energy = SP.region_energy(ds.P[te]) if policy == "oracle" else None
    keep = keep_of(k, len(te), policy, meanE, energy, seed)
    inp = make_input(xn[te], keep, x0)
    p = pred_fn(inp)
    e = joint_err(p, J[te], V[te])
    return float(np.nanmean(e)), int(np.sum(~np.isnan(e)))


def per_joint_err(pred, fold):
    ds, tr, te, x0 = prep_fold(fold)
    e = joint_err(pred, ds.J[te], ds.V[te])
    return np.nanmean(e, 0)


def nparams(m):
    return int(sum(p.numel() for p in m.parameters()))
