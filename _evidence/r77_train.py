# -*- coding: utf-8 -*-
"""R77-B · 正式训练接口（折内预处理 + 严格内层选参 + 版本绑定）。

为什么需要这一层
----------------
R77-A 的 `r77_bench.py` 直接吃 `ds.xn`（**全数据集** mu/sd），只能做冒烟。
正式实验必须满足：

1. 外层训练主体拟合外层预处理；内层训练主体拟合内层预处理；
2. 超参数选择只准看内层训练/验证，**不得**接触外层测试主体；
3. 权重 ↔ 预处理参数 ↔ 训练主体 ↔ 测量协议 ↔ 缓存版本 一一绑定可核验；
4. `ckpt=None` 的随机初始化模型**不得**被当成有效算法结果。

本模块提供
----------
- `prep_for(ds, tr, fold, scope)`：折内预处理（薄封装 `r77_prep.fit_from_ds`）
- `field_batch(ds, idx, prep, layout)`：把测量场转成 JAPI 需要的 2 通道张量
- `train_japi(...)`：共享多预算/多布局 JAPI 训练（L/A/I 三种拓扑共用）
- `strict_alpha(...)`：严格内层 α 选择（每个内层折单独在 itr 上选）
- `train_ridge / train_mlp / train_cnn`：三个解码器，签名统一
- `TrainCard`：训练绑定卡（含 sha256），落盘后可核验

铁律写进代码
------------
- 所有训练/评价函数只接受 `tr`（训练索引），**永不**接受外层测试索引；
  测试集只在 `evaluate_*` 里出现，且只用于打分。
- `train_japi` 的布局采样只用 `prep.meanE`（= 训练折区域能量）。
"""
import hashlib
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import r55_sparse as SP
import r77_measure as M
import r77_prep as PR

R, C, NJ, DIAG = 192, 84, 14, float(np.hypot(192, 84))
VERSION = "r77-train-v1"
CACHE_TAG = "r77b-cache-v1"


# ------------------------------------------------------------------ 绑定卡
def _sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()[:16]


def _sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TrainCard:
    """一次训练的全部绑定信息。缺任何一项都不算可复现结果。"""

    def __init__(self, **kw):
        self.version = VERSION
        self.cache_tag = CACHE_TAG
        self.d = dict(kw)

    def add(self, **kw):
        self.d.update(kw)
        return self

    def seal(self, weights=None):
        if weights is not None:
            self.d["weights_sha256"] = _sha_arr(weights)
        self.d["version"] = self.version
        self.d["cache_tag"] = self.cache_tag
        self.d["sealed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        return self

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(self.d, f, ensure_ascii=False, indent=1)
        return path


def prep_for(ds, tr, fold, scope="outer_train"):
    """折内预处理；`tr` 必须是**该层**的训练主体索引（外层或内层）。"""
    return PR.fit_from_ds(ds, tr, fold, scope)


# ------------------------------------------------------------------ 场批构造
def field_batch(ds, idx, prep, layout, rng=None, cond="normal", device="cpu", **kw):
    """返回 (inp (n,2,R,C), rr (n,72), gt (n,14,2), vis (n,14))。

    `inp` = [标准化读数（未读位填 prep.x0）, 读出掩码]。
    `device` 只影响张量落点，不改变数值（同一 float32 计算图）。
    """
    idx = np.asarray(idx)
    xn = prep.apply_idx(ds.P, idx)
    rr = np.zeros((len(idx), SP.NRG), np.float32)
    lay = [int(r) for r in layout]
    rr[:, lay] = 1.0
    keep = np.take(rr, SP.RID, axis=1)
    v = xn * keep + prep.x0 * (1.0 - keep)
    inp = np.stack([v, keep], 1).astype(np.float32)
    gt = (ds.J[idx] / DIAG).astype(np.float32)
    vis = (ds.V[idx] > 0).astype(np.float32)
    d = torch.device(device) if device else torch.device("cpu")
    return (torch.from_numpy(inp).to(d), torch.from_numpy(rr).to(d),
            torch.from_numpy(gt).to(d), torch.from_numpy(vis).to(d))


def sample_layout(k, meanE, rng, center_p=0.5):
    """布局采样：以 `center_p` 概率用训练折能量最高 k 区，否则均匀随机 k 区。

    只用训练折的 `meanE` ⇒ 不碰测试主体。
    """
    k = int(max(1, min(SP.NRG, k)))
    if rng.rand() < center_p:
        return np.argsort(-np.asarray(meanE))[:k].tolist()
    return sorted(rng.choice(SP.NRG, k, replace=False).tolist())


# ------------------------------------------------------------------ JAPI
def train_japi(ds, tr, prep, topo="legacy", seed=0, epochs=14, bs=64, lr=2e-3,
               budget_ks=(1, 2, 4, 8, 12, 16, 24), center_p=0.5, threads=32,
               width=32, verbose=True, device="cpu"):
    """共享多预算/多布局 JAPI。三种拓扑共用同一训练循环（参数量完全一致）。

    `device` 只决定张量落点（cpu / cuda）；同一 device 内的所有变体严格可比。
    **不同 device 训练的模型不得混入同一对比**（数值路径不同）。
    """
    import r63_japi3 as J3
    dev = torch.device(device)
    torch.set_num_threads(int(threads))
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)
    net = J3.JAPI(w=width, ablate="ionly", rgrid=3, topo=topo).to(dev)
    net.refine = False
    prior = torch.from_numpy((prep.prior / DIAG).astype(np.float32)).to(dev)
    meanE = prep.meanE
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    spe = max(1, len(tr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr * 3,
                                                total_steps=epochs * spe, pct_start=0.25)
    t0 = time.time()
    hist = []
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(tr))
        run = 0.0
        for s in range(spe):
            ii = tr[perm[s * bs:(s + 1) * bs]]
            if len(ii) < 8:
                continue
            k = int(budget_ks[rng.randint(len(budget_ks))])
            lay = sample_layout(k, meanE, rng, center_p)
            x, rr, gt, vis = field_batch(ds, ii, prep, lay, device=dev)
            bvec = torch.full((len(ii),), k / 72.0, device=dev)
            pred, ls, _w, (mu, lv) = net(x, bvec, rr, prior)
            nll, l1 = J3.gauss_nll(pred, ls, gt, vis)
            kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
            loss = l1 + 0.2 * nll + 1e-3 * kl
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            run += float(loss.detach())
        hist.append(run / max(1, spe))
        if verbose:
            print("  [%s s%d] ep%02d loss=%.4f  %.0fs"
                  % (topo, seed, ep + 1, hist[-1], time.time() - t0), flush=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, {"hist": hist, "seconds": round(time.time() - t0, 1),
                 "epochs": epochs, "bs": bs, "lr": lr, "device": str(dev),
                 "budget_ks": list(budget_ks), "center_p": center_p,
                 "topo": topo, "params": int(sum(p.numel() for p in net.parameters()))}


@torch.no_grad()
@torch.no_grad()
def predict_japi(net, ds, idx, prep, layout, bs=256):
    """在给定布局上预测（布局只影响读出掩码，不重训）。"""
    dev = next(net.parameters()).device
    prior = torch.from_numpy((prep.prior / DIAG).astype(np.float32)).to(dev)
    out = []
    for s in range(0, len(idx), bs):
        ii = idx[s:s + bs]
        x, rr, _gt, _vis = field_batch(ds, ii, prep, layout, device=dev)
        y, _l, _w, _ = net(x, rr.sum(1) / 72.0, rr, prior)
        out.append(y.detach().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


# ------------------------------------------------------------------ 误差
def frame_err_px(pred_norm, gt_px, vis):
    """pred 归一化坐标 → 像素误差；不可见关节为 NaN。"""
    d = np.linalg.norm(pred_norm * DIAG - gt_px, axis=-1)
    return np.where(vis > 0, d, np.nan)


def subject_equal_error(err, sid):
    """主体等权平均误差（先按主体取均值，再对主体等权平均）。"""
    import r77_stats as ST
    sm = ST.subject_mean(err, sid)
    return float(np.mean(list(sm.values()))), sm


# ------------------------------------------------------------------ Ridge
class Ridge:
    """闭式岭（截距不惩罚）。与 R72 岭同族。

    `masked=True` 时按关节有效标签单独拟合（每关节只用 `V[:, j] > 0` 的行，
    各自标准化、各自截距）。R77-B 用的是“用训练折均值姿态补齐缺失关节再
    联合拟合”，两种做法都合法，但补齐会让缺失关节以先验值参与其它关节的
    系数估计；masked 版本完全不做这种跨关节信息借用，是 §2.3 要求的更严格
    对照。两种口径在本轮都会被报告，差异本身即证据。
    """

    def __init__(self, alpha=1.0, masked=False):
        self.alpha = float(alpha)
        self.masked = bool(masked)

    # ---- 联合拟合（R77-B 口径，保留以做对照）----
    def _fit_joint(self, X, Y):
        self.mu_ = X.mean(0)
        self.sd_ = X.std(0) + 1e-9
        Z = np.hstack([(X - self.mu_) / self.sd_, np.ones((len(X), 1))])
        A = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        A[-1, -1] -= self.alpha
        self.W_ = np.linalg.solve(A, Z.T @ Y)

    def fit(self, X, Y, V=None):             # noqa: N803
        X = np.asarray(X, np.float64)
        Y = np.asarray(Y, np.float64).reshape(len(X), -1)
        if not self.masked or V is None:
            self._fit_joint(X, Y)
            return self
        return self._fit_masked_per_joint(X, Y, V)

    def _fit_masked_per_joint(self, X, Y, V):
        """真正的逐关节模型：每个关节保存自己的 (mu, sd, W)。"""
        V = np.asarray(V)
        self.jm_, self.js_, self.jW_ = [], [], []
        for j in range(NJ):
            m = V[:, j] > 0
            if m.sum() < 2:
                self.jm_.append(None)
                self.js_.append(None)
                self.jW_.append(None)
                continue
            Xj, yj = X[m], Y[m, j * 2:(j + 1) * 2]
            mu, sd = Xj.mean(0), Xj.std(0) + 1e-9
            Z = np.hstack([(Xj - mu) / sd, np.ones((len(Xj), 1))])
            A = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
            A[-1, -1] -= self.alpha
            self.jm_.append(mu)
            self.js_.append(sd)
            self.jW_.append(np.linalg.solve(A, Z.T @ yj))
        return self

    def predict(self, X):                    # noqa: N803
        X = np.asarray(X, np.float64)
        if getattr(self, "jW_", None) is not None:
            out = np.zeros((len(X), NJ, 2))
            for j in range(NJ):
                if self.jW_[j] is None:
                    continue
                Z = np.hstack([(X - self.jm_[j]) / self.js_[j],
                               np.ones((len(X), 1))])
                out[:, j] = Z @ self.jW_[j]
            return out
        Z = np.hstack([(X - self.mu_) / self.sd_, np.ones((len(X), 1))])
        return (Z @ self.W_).reshape(len(X), NJ, 2)


ALPHAS = (1e-3, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def strict_alpha(ds, tr, fold, kind, layout, alphas=ALPHAS, groups=4, inner_seed=4321,
                 verbose=False, masked=False):
    """严格内层 α 选择。

    对每个内层折 g：只用 `itr_g` 拟合预处理、只用 `itr_g` 拟合模型、在 `ite_g` 打分。
    外层测试主体**完全不出现**。返回 (best_alpha, table)。

    实现要点：预处理与测量每个内层折只做**一次**（α 循环只重解闭式岭）。
    """
    from r77_prep import inner_split
    acc = {a: [] for a in alphas}
    for g, (itr, ite) in enumerate(inner_split(ds, tr, groups, inner_seed)):
        pg = PR.fit_from_ds(ds, itr, fold, "inner_train_g%d" % g)
        Xtr, _ = M.measure(pg.apply_idx(ds.P, itr), layout, kind, source="xn")
        Xte, _ = M.measure(pg.apply_idx(ds.P, ite), layout, kind, source="xn")
        pv = prior_targets(ds, itr)
        Ytr = impute_targets(ds.J[itr] / DIAG, ds.V[itr], pv)
        for a in alphas:
            dec = Ridge(a, masked=masked).fit(Xtr, Ytr, ds.V[itr])
            e = frame_err_px(dec.predict(Xte), ds.J[ite], ds.V[ite])
            acc[a].append(subject_equal_error(e, ds.sid[ite])[0])
    rows = {a: float(np.mean(v)) for a, v in acc.items()}
    best = min(rows, key=rows.get)
    if verbose:
        for a in alphas:
            print("    alpha=%-7g inner=%.3f px" % (a, rows[a]), flush=True)
    return best, {"inner_err_px": rows, "best": best, "groups": groups,
                  "seed": inner_seed, "policy": "strict_inner_train_only",
                  "masked": bool(masked)}


def prior_targets(ds, tr):
    """训练折可见关节均值姿态（归一化坐标）。"""
    J = np.asarray(ds.J[tr], np.float64)
    V = np.asarray(ds.V[tr]) > 0
    out = np.zeros((NJ, 2))
    for j in range(NJ):
        out[j] = J[V[:, j], j].mean(0) if V[:, j].any() else J[:, j].mean(0)
    return (out / DIAG).astype(np.float64)


def impute_targets(Y, V, prior):
    """不可见关节的目标用训练折均值姿态补齐（缺失标注的标准处理）。

    `ds.J` 在 V==0 处为精确 0；若直接参与最小二乘，会把 10–30% 的关节
    拉向图像原点（实测使岭从 19.9 恶化到 25.9 px）。补齐后岭等价于
    "无信息时回落到先验"，与 JAPI 的先验锚定同构。
    """
    Y = np.array(Y, np.float64, copy=True)
    m = np.asarray(V) <= 0
    for j in range(NJ):
        Y[m[:, j], j] = prior[j]
    return Y


# ------------------------------------------------------------------ MLP
class MLP:
    name = "mlp"

    def __init__(self, hidden=256, epochs=300, lr=2e-3, seed=0, wd=1e-4, bs=512):
        self.hidden, self.epochs, self.lr = hidden, epochs, lr
        self.seed, self.wd, self.bs = seed, wd, bs

    def fit(self, X, Y, V):                  # noqa: N803
        torch.manual_seed(self.seed)
        X = np.asarray(X, np.float64)
        Y = np.asarray(Y, np.float64).reshape(len(X), -1)
        V = np.asarray(V, np.float64).reshape(len(X), NJ)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        Xt = torch.from_numpy(((X - self.mu_) / self.sd_).astype(np.float32))
        Yt = torch.from_numpy(Y.astype(np.float32))
        Vt = torch.from_numpy(V.astype(np.float32))
        d = Xt.shape[1]
        self.net = nn.Sequential(nn.Linear(d, self.hidden), nn.SiLU(),
                                 nn.Linear(self.hidden, self.hidden), nn.SiLU(),
                                 nn.Linear(self.hidden, 2 * NJ))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        n = len(Xt)
        for _ in range(self.epochs):
            self.net.train()
            perm = torch.randperm(n)
            for s in range(0, n, self.bs):
                j = perm[s:s + self.bs]
                opt.zero_grad()
                p = self.net(Xt[j]).reshape(len(j), NJ, 2)
                m = (Vt[j] > 0)[..., None]
                loss = (((p - Yt[j].reshape(len(j), NJ, 2)) ** 2) * m).sum() / (m.sum() * 2 + 1e-6)
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def predict(self, X):                    # noqa: N803
        X = np.asarray(X, np.float64)
        Z = torch.from_numpy(((X - self.mu_) / self.sd_).astype(np.float32))
        return self.net(Z).numpy().reshape(len(X), NJ, 2).astype(np.float64)


# ------------------------------------------------------------------ CNN
class CNN:
    """独立非线性场解码器：吃 (n, c+1, R, C)，与 JAPI 无结构共享。"""

    name = "cnn"

    def __init__(self, epochs=60, lr=2e-3, seed=0, wd=1e-4, bs=64, width=32, ch=1):
        self.epochs, self.lr, self.seed = epochs, lr, seed
        self.wd, self.bs, self.width, self.ch = wd, bs, width, ch

    def _build(self):
        w = self.width
        self.net = nn.Sequential(
            nn.Conv2d(self.ch, w, 4, 4), nn.GroupNorm(4, w), nn.SiLU(),
            nn.Conv2d(w, w * 2, 3, 2, 1), nn.GroupNorm(8, w * 2), nn.SiLU(),
            nn.Conv2d(w * 2, w * 3, 3, 2, 1), nn.GroupNorm(8, w * 3), nn.SiLU(),
            nn.Conv2d(w * 3, w * 4, 3, 2, 1), nn.GroupNorm(8, w * 4), nn.SiLU(),
            nn.Flatten(), nn.Linear(w * 4 * 6 * 3, 256), nn.SiLU(),
            nn.Linear(256, 2 * NJ))

    def fit(self, F, Y, V):                  # noqa: N803
        torch.manual_seed(self.seed)
        F = np.asarray(F, np.float32)
        Y = np.asarray(Y, np.float64).reshape(len(F), -1)
        V = np.asarray(V, np.float64).reshape(len(F), NJ)
        self.ch = F.shape[1]
        self._build()
        Ft = torch.from_numpy(F)
        Yt = torch.from_numpy(Y.astype(np.float32))
        Vt = torch.from_numpy(V.astype(np.float32))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        n = len(Ft)
        nb = int(np.ceil(n / float(self.bs)))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr * 3,
                                                    total_steps=self.epochs * nb,
                                                    pct_start=0.25)
        for _ in range(self.epochs):
            self.net.train()
            perm = torch.randperm(n)
            for s in range(0, n, self.bs):
                j = perm[s:s + self.bs]
                opt.zero_grad()
                p = self.net(Ft[j]).reshape(len(j), NJ, 2)
                m = (Vt[j] > 0)[..., None]
                loss = (((p - Yt[j].reshape(len(j), NJ, 2)) ** 2) * m).sum() / (m.sum() * 2 + 1e-6)
                loss.backward()
                opt.step()
                sched.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def predict(self, F):                    # noqa: N803
        return self.net(torch.from_numpy(np.asarray(F, np.float32))).numpy() \
            .reshape(len(F), NJ, 2).astype(np.float64)


class GridCNN:
    """区域格卷积解码器：吃 (n, c+1, 12, 6)。

    与 `CNN` 相比只把空间分辨率从 192×84 降到 12×6 —— 对 point / region_mean /
    sub2x2 / region_stats 这四种区域级测量，这是**无损**的（信息本来就落在格上），
    但算力便宜两个数量级。`full` 不能用（格表示有损），故不比。
    """

    name = "gcnn"

    def __init__(self, epochs=120, lr=3e-3, seed=0, wd=1e-4, bs=256, width=64):
        self.epochs, self.lr, self.seed = epochs, lr, seed
        self.wd, self.bs, self.width = wd, bs, width
        self.ch = None

    def _build(self):
        w = self.width
        self.net = nn.Sequential(
            nn.Conv2d(self.ch, w, 3, 1, 1), nn.GroupNorm(8, w), nn.SiLU(),
            nn.Conv2d(w, w, 3, 1, 1), nn.GroupNorm(8, w), nn.SiLU(),
            nn.Conv2d(w, w * 2, 3, 1, 1), nn.GroupNorm(8, w * 2), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(w * 2, 128), nn.SiLU(), nn.Linear(128, 2 * NJ))

    def fit(self, G, Y, V):                  # noqa: N803
        torch.manual_seed(self.seed)
        G = np.asarray(G, np.float32)
        Y = np.asarray(Y, np.float64).reshape(len(G), -1)
        V = np.asarray(V, np.float64).reshape(len(G), NJ)
        self.ch = G.shape[1]
        self._build()
        Gt = torch.from_numpy(G)
        Yt = torch.from_numpy(Y.astype(np.float32))
        Vt = torch.from_numpy(V.astype(np.float32))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        n = len(Gt)
        nb = int(np.ceil(n / float(self.bs)))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr * 3,
                                                    total_steps=self.epochs * nb,
                                                    pct_start=0.25)
        for _ in range(self.epochs):
            self.net.train()
            perm = torch.randperm(n)
            for s in range(0, n, self.bs):
                j = perm[s:s + self.bs]
                opt.zero_grad()
                p = self.net(Gt[j]).reshape(len(j), NJ, 2)
                m = (Vt[j] > 0)[..., None]
                loss = (((p - Yt[j].reshape(len(j), NJ, 2)) ** 2) * m).sum() / (m.sum() * 2 + 1e-6)
                loss.backward()
                opt.step()
                sched.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def predict(self, G):                    # noqa: N803
        return self.net(torch.from_numpy(np.asarray(G, np.float32))).numpy() \
            .reshape(len(G), NJ, 2).astype(np.float64)


def make_nl(kind, seed=0, **kw):
    if kind == "mlp":
        return MLP(seed=seed, **kw)
    if kind == "cnn":
        return CNN(seed=seed, **kw)
    if kind in ("gcnn", "gridcnn"):
        return GridCNN(seed=seed, **kw)
    raise ValueError(kind)


# ------------------------------------------------------------------ 自检
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import r56_lib as L

    ds = L.Data()
    tr, te = ds.folds(5, 0)[0]
    prep = prep_for(ds, tr, 0)
    print("prep", prep.mu, prep.sd, "x0", prep.x0, "subjects", len(prep.subjects))
    # 内层严格 α
    a, tab = strict_alpha(ds, tr, 0, "region_mean", [38, 40, 9, 21], verbose=True)
    print("best alpha", a, tab["inner_err_px"])
    # 小规模 JAPI 训练冒烟（2 epoch）
    t0 = time.time()
    net, info = train_japi(ds, tr, prep, topo="legacy", seed=0, epochs=2,
                           budget_ks=(4, 8, 12), threads=32)
    print("smoke train", info["params"], info["seconds"], "s")
    pred = predict_japi(net, ds, te[:128], prep, [38, 40, 9, 21])
    e = frame_err_px(pred, ds.J[te[:128]], ds.V[te[:128]])
    print("smoke err", round(subject_equal_error(e, ds.sid[te[:128]])[0], 2), "px")
