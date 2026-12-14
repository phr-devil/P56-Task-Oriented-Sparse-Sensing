# -*- coding: utf-8 -*-
"""R77 · 统一解码器接口（为 R77-B 的公平对照准备）。

三件事
------
1. 把"测量"与"解码器"解耦：同一个 `Measurement` 输出，可以喂给线性/非线性/
   卷积模型；模型**只看得到测量暴露的信息**（`to_field` 广播，不泄露区内细节）。
2. 提供 5 个解码器，签名统一：
       fit(Xtr, Ytr, Vtr) -> self
       predict(Xte) -> (n,14,2) 归一化坐标
   `needs_field=True` 的模型（JAPI 系列）要求 X 已经是 (n,2,192,84) 场。
3. 明确 `pretrained` 与 `topology`：
   - `japi_legacy` 可加载 30 个冻结权重（R72 基线，**冻结索引结构**）
   - `japi_anatomical` / `japi_independent` **没有训练过的权重**，
     只能随机初始化做冒烟/结构验证；不得用它们报性能。

用法
----
>>> dec = RidgeDecoder()
>>> dec.fit(Xtr, Ytr, Vtr).predict(Xte)
>>> dec = JAPIDecoder(topo="legacy", ckpt="_evidence/r62_out/JAPI3_rep_m_f0.pt")
>>> dec.fit(field_tr, Ytr, Vtr)      # JAPI 不训练（冻结），fit 只做 eval 准备
"""
import json
import os

import numpy as np

R, C, NJ = 192, 84, 14
DIAG = float(np.hypot(R, C))


def _masked_mse(pred, y, v):
    m = (v > 0).astype(np.float64)[..., None]
    n = max(1.0, float(m.sum()) * 2.0)
    return float((((pred - y) ** 2) * m).sum() / n)


class BaseDecoder:
    name = "base"
    needs_field = False
    topology = None
    pretrained = True
    trainable = True

    def fit(self, X, Y, V):        # noqa: N803
        return self

    def predict(self, X):          # noqa: N803
        raise NotImplementedError

    def info(self):
        return {"name": self.name, "needs_field": self.needs_field,
                "topology": self.topology, "pretrained": self.pretrained,
                "trainable": self.trainable}


# ------------------------------------------------------------------ Ridge
class RidgeDecoder(BaseDecoder):
    """闭式岭回归（与 R72 岭同族），主体级 α 由内层 CV 给（bench 层注入）。"""

    name = "ridge"

    def __init__(self, alpha=1.0):
        self.alpha = float(alpha)
        self.mu_ = None
        self.sd_ = None
        self.W_ = None
        self.b_ = None

    def fit(self, X, Y, V):        # noqa: N803
        X = np.asarray(X, np.float64)
        Y = np.asarray(Y, np.float64).reshape(len(X), -1)
        self.mu_ = X.mean(0)
        self.sd_ = X.std(0) + 1e-9
        Z = (X - self.mu_) / self.sd_
        Z = np.hstack([Z, np.ones((len(Z), 1))])
        A = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        A[-1, -1] -= self.alpha                     # 不惩罚截距
        self.W_ = np.linalg.solve(A, Z.T @ Y)
        self.n_out_ = Y.shape[1]
        return self

    def predict(self, X):          # noqa: N803
        X = np.asarray(X, np.float64)
        Z = (X - self.mu_) / self.sd_
        Z = np.hstack([Z, np.ones((len(Z), 1))])
        return (Z @ self.W_).reshape(len(X), NJ, 2)


# ------------------------------------------------------------------ MLP
class MLPDecoder(BaseDecoder):
    """独立非线性基线（不共享 JAPI 结构）。"""

    name = "mlp"

    def __init__(self, hidden=128, epochs=120, lr=2e-3, seed=0, wd=1e-4):
        self.hidden, self.epochs, self.lr = hidden, epochs, lr
        self.seed, self.wd = seed, wd
        self.net = None
        self.mu_ = None
        self.sd_ = None

    def fit(self, X, Y, V):        # noqa: N803
        import torch
        import torch.nn as nn
        torch.manual_seed(self.seed)
        X = np.asarray(X, np.float64)
        Y = np.asarray(Y, np.float64).reshape(len(X), -1)
        V = np.asarray(V, np.float64).reshape(len(X), NJ)
        self.mu_ = X.mean(0)
        self.sd_ = X.std(0) + 1e-9
        Xt = torch.from_numpy(((X - self.mu_) / self.sd_).astype(np.float32))
        Yt = torch.from_numpy(Y.astype(np.float32))
        Vt = torch.from_numpy(V.astype(np.float32))
        d = Xt.shape[1]
        self.net = nn.Sequential(nn.Linear(d, self.hidden), nn.SiLU(),
                                 nn.Linear(self.hidden, self.hidden), nn.SiLU(),
                                 nn.Linear(self.hidden, 2 * NJ))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        for _ in range(self.epochs):
            self.net.train()
            opt.zero_grad()
            p = self.net(Xt).reshape(len(Xt), NJ, 2)
            m = (Vt > 0)[..., None]
            loss = (((p - Yt.reshape(len(Xt), NJ, 2)) ** 2) * m).sum() / (m.sum() * 2 + 1e-6)
            loss.backward()
            opt.step()
        self.net.eval()
        return self

    def predict(self, X):          # noqa: N803
        import torch
        X = np.asarray(X, np.float64)
        with torch.no_grad():
            Z = torch.from_numpy(((X - self.mu_) / self.sd_).astype(np.float32))
            return self.net(Z).numpy().reshape(len(X), NJ, 2).astype(np.float64)


# ------------------------------------------------------------------ JAPI
class JAPIDecoder(BaseDecoder):
    """包装 r63_japi3.JAPI，暴露 legacy / anatomical / independent 三模式。"""

    name = "japi"
    needs_field = True

    def __init__(self, topo="legacy", ckpt=None, ablate="ionly", refine=False,
                 prior=None):
        self.topo = str(topo)
        self.ckpt = ckpt
        self.ablate = ablate
        self.refine = bool(refine)
        self.prior = prior
        self.net = None
        self.pretrained = bool(ckpt)
        self.trainable = False          # 本包装器不训练；训练走 r77_train.train_japi
        self.fitted = False             # 只有加载了真实权重才算可预测
        self.name = "japi_" + self.topo

    def _build(self):
        import r63_japi3 as J3
        net = J3.JAPI(w=32, ablate=self.ablate, rgrid=3, topo=self.topo)
        net.refine = self.refine
        if self.ckpt:
            import torch
            net.load_state_dict(torch.load(self.ckpt, map_location="cpu"), strict=False)
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net
        return net

    def fit(self, X, Y, V):        # noqa: N803
        self._build()
        self.fitted = bool(self.pretrained)
        return self

    def predict(self, X, rr=None, allow_untrained=False):
        """X: (n,2,192,84) 场；rr: (n,72) 读出指示（缺省从通道 1 推）。

        **铁律**：`ckpt=None` 且未训练时，网络是随机初始化的，
        其输出不得作为算法结果。默认直接拒绝（`allow_untrained=True` 仅供结构测试）。
        """
        import torch
        if self.net is None:
            self._build()
        if not self.fitted and not allow_untrained:
            raise RuntimeError(
                "%s 没有加载任何权重也没有训练：`ckpt=None` 的随机初始化模型"
                "不得用于报性能。要训练请用 r77_train.train_japi。" % self.name)
        X = np.asarray(X, np.float32)
        if rr is None:
            # 通道 1 是掩码：按区域取均值即得 0/1 指示
            rr = X[:, 1].reshape(len(X), 12, 16, 6, 14).mean((2, 4)).reshape(len(X), 72)
        rr = np.asarray(rr, np.float32)
        prior = self.prior
        if prior is None:
            raise ValueError("JAPIDecoder 需要 prior (14,2)，由 bench 从训练折注入")
        out = []
        with torch.no_grad():
            for s in range(0, len(X), 256):
                xb = torch.from_numpy(X[s:s + 256])
                rb = torch.from_numpy(rr[s:s + 256])
                y, _l, _w, _ = self.net(xb, rb.sum(1) / 72.0, rb, prior)
                out.append(y.numpy())
        return np.concatenate(out).astype(np.float64)


# ------------------------------------------------------------------ 输入桥
def make_decoder(kind, **kw):
    k = kind.lower()
    if k == "ridge":
        return RidgeDecoder(**kw)
    if k == "mlp":
        return MLPDecoder(**kw)
    if k.startswith("japi"):
        topo = k.split("_", 1)[1] if "_" in k else "legacy"
        return JAPIDecoder(topo=topo, **kw)
    raise ValueError("unknown decoder %r" % (kind,))


def field_input(X, meta, x0=0.0, keep_mask=True):
    """把测量读数**无损**转成场模型输入 (n, c+1, R, C)。

    末通道是覆盖掩码；前 c 个通道是 `r77_measure.to_field` 的无损重编码
    （region_stats 为 mean/max/std 三通道，sub2x2 为四象限四通道）。
    区域内常数 ⇒ 高分辨率信息不可回收。
    """
    import r77_measure as M
    F, mask = M.to_field(X, meta, fill=x0)
    v = np.where(mask > 0, F, x0)
    m = mask if keep_mask else np.ones_like(mask)
    return np.concatenate([v, m], 1).astype(np.float32)


def smoke_matrix():
    """R77-B 的对照矩阵草案（本轮只做冒烟，不训练）。"""
    return [
        {"decoder": "ridge", "measurement": "region_mean", "purpose": "线性基线（k 标量）"},
        {"decoder": "ridge", "measurement": "region_stats", "purpose": "线性基线（3k 标量）"},
        {"decoder": "mlp", "measurement": "region_mean", "purpose": "独立非线性（同 k 标量）"},
        {"decoder": "mlp", "measurement": "region_stats", "purpose": "独立非线性（同 3k 标量）"},
        {"decoder": "japi_legacy", "measurement": "full", "purpose": "R72 主模型（原口径）"},
        {"decoder": "japi_legacy", "measurement": "region_mean", "purpose": "同信息对照（区域常数场）"},
        {"decoder": "japi_anatomical", "measurement": "full", "purpose": "正确拓扑（待 R77-B 训练）"},
        {"decoder": "japi_independent", "measurement": "full", "purpose": "无链对照（待 R77-B 训练）"},
    ]


if __name__ == "__main__":
    rng = np.random.RandomState(0)
    X = rng.randn(200, 8)
    Y = np.stack([X[:, :2] * 0.1 + 0.5, X[:, 2:4] * 0.1 + 0.5], 1).reshape(200, 4)
    Y = np.hstack([Y, np.zeros((200, 24))])
    V = np.ones((200, 14))
    for d in (RidgeDecoder(), MLPDecoder(epochs=30)):
        d.fit(X, Y, V)
        p = d.predict(X[:5])
        print(d.name, p.shape, "mse", round(_masked_mse(p, Y[:5].reshape(5, NJ, 2), V[:5]), 6))
    print(json.dumps(smoke_matrix(), ensure_ascii=False)[:200])
