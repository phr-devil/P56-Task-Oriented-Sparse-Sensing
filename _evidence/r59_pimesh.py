"""R59 · PIMesh 忠实架构迁移（BedPress 统一协议）

依据 _vendor/PIMesh-main 源码逐层重建，参数与损失权重按作者发布值：
  encoder   : ResNet50, conv1 -> Conv2d(1,64,k=5,s=2,p=3), fc -> feature_len(768)
  temporal  : TemporalTransEncoder(depth=2, heads=8, mlp=512, drop=0.1, drop_path=0.2)
  regressor : SPIN 迭代回归 n_iter=3, 6D 旋转, betas=10, trans=3
  loss      : 100*L1(rotmat) + 100*L1(betas) + 300*L1(trans) + 10*MSE(kp3d)
              （发布版已注释掉 pressure 投影项与 2D 项；seqlen=1 时平滑项自动为 0）
  preprocess: 零填充到 img_size -> clip(512) -> /(512-min)   [InBedPressureDataset.py:120-135]

强制偏离（必须显式标注，不得伪装为论文设置）：
  D1 数据：TIP 为邮件申请制不可得 -> 用 BedPress（本仓库唯一 pressure+SMPL 配对数据）
  D2 时序：BedPress 为静态姿态记录，按硬约束不得伪造连续时序 -> seqlen=1
  D3 权重：作者权重站 210.45.71.78:8888 连接超时 -> 从零训练（另设 ImageNet 初始化变体作上界）
  D4 关节：作者 49 关节 smplx 不可得 -> 用本地 SMPL v1.0.0 的 24 关节
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from r58_smpl import get as smpl_get  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "_DATA_STAGING", "R58", "bedpress_j3d.npz")
OUT = os.path.join(ROOT, "_evidence", "r59_out")
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- SMPL (rotmat)
class SMPLRot(nn.Module):
    """pose2rot=False 路径：直接接受 (B,24,3,3) 旋转矩阵"""

    def __init__(self, gender="m", dtype=torch.float32):
        super().__init__()
        M = smpl_get(gender)
        self.parents = list(M.parents)
        for name in ("v_template", "shapedirs", "posedirs", "J_reg", "weights"):
            self.register_buffer(name, torch.as_tensor(getattr(M, name), dtype=dtype))
        self.register_buffer("eye3", torch.eye(3, dtype=dtype))

    def forward(self, R, betas, trans):
        """R:(B,24,3,3) betas:(B,10) trans:(B,3) -> verts (B,V,3), joints (B,24,3)"""
        B = R.shape[0]
        D = R.dtype
        dev = R.device
        v_shaped = self.v_template[None] + torch.einsum("vcb,nb->nvc", self.shapedirs, betas)
        J = torch.einsum("kv,nvc->nkc", self.J_reg, v_shaped)          # (B,24,3)

        G = []
        for k in range(24):
            Tk = torch.zeros((B, 4, 4), dtype=D, device=dev)
            Tk[:, :3, :3] = R[:, k]
            pa = self.parents[k]
            Tk[:, :3, 3] = J[:, k] if pa < 0 else (J[:, k] - J[:, pa])
            Tk[:, 3, 3] = 1.0
            G.append(Tk if pa < 0 else torch.bmm(G[pa], Tk))
        G = torch.stack(G, 1)                                          # (B,24,4,4)

        Gp = G.clone()
        Gp[:, :, :3, 3] = G[:, :, :3, 3] - torch.einsum("nkij,nkj->nki", G[:, :, :3, :3], J)

        Tm = torch.einsum("vk,nkij->nvij", self.weights, Gp)
        vh = torch.cat([v_shaped, torch.ones((B, v_shaped.shape[1], 1), dtype=D, device=dev)], -1)
        v = torch.einsum("nvij,nvj->nvi", Tm, vh)[..., :3]

        pf = (R[:, 1:] - self.eye3).reshape(B, -1)                     # (B,207)
        v = v + torch.einsum("vcb,nb->nvc", self.posedirs, pf)
        v = v + trans[:, None]

        Jh = torch.cat([J, torch.ones((B, 24, 1), dtype=D, device=dev)], -1)
        j = torch.einsum("nkij,nkj->nki", Gp, Jh)[..., :3] + trans[:, None]
        return v, j


def rot6d_to_rotmat(x):
    """(B,24,6) -> (B,24,3,3)，与 PIMesh utils/geometry 同式"""
    a1, a2 = x[..., :3], x[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


# ---------------------------------------------------------------- encoder
class _Bottleneck(nn.Module):
    """与 torchvision.models.resnet.Bottleneck 同构、同名（strict load 兼容）"""

    def __init__(self, cin, cmid, cout, stride=1, groups=1, base_width=64, dilation=1):
        super().__init__()
        width = int(cmid * (base_width / 64.)) * groups
        self.conv1 = nn.Conv2d(cin, width, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, stride=stride, padding=dilation,
                               groups=groups, bias=False, dilation=dilation)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, cout * 4, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(cout * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or cin != cout * 4:
            self.downsample = nn.Sequential(
                nn.Conv2d(cin, cout * 4, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout * 4))

    def forward(self, x):
        idn = x if self.downsample is None else self.downsample(x)
        o = self.relu(self.bn1(self.conv1(x)))
        o = self.relu(self.bn2(self.conv2(o)))
        o = self.bn3(self.conv3(o))
        return self.relu(o + idn)


class _ResNet50(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        cfg = [(64, 64, 3), (128, 128, 4), (256, 256, 6), (512, 512, 3)]
        cin = 64
        for i, (cmid, cout, n) in enumerate(cfg):
            blocks = []
            for b in range(n):
                stride = 2 if (b == 0 and i > 0) else 1
                blocks.append(_Bottleneck(cin, cmid, cout, stride))
                cin = cout * 4
            setattr(self, f"layer{i+1}", nn.Sequential(*blocks))
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512 * 4, num_classes)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        for i in range(1, 5):
            x = getattr(self, f"layer{i}")(x)
        return self.fc(torch.flatten(self.avgpool(x), 1))


class _BasicBlock(nn.Module):
    """torchvision resnet18/34 的 BasicBlock，同名以便加载官方权重"""

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        idn = x if self.downsample is None else self.downsample(x)
        o = self.relu(self.bn1(self.conv1(x)))
        o = self.bn2(self.conv2(o))
        return self.relu(o + idn)


class _ResNetSmall(nn.Module):
    """resnet18 结构（BasicBlock×[2,2,2,2]），容量对照用"""

    def __init__(self, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        cfg = [(64, 2), (128, 2), (256, 2), (512, 2)]
        cin = 64
        for i, (cout, n) in enumerate(cfg):
            blocks = []
            for b in range(n):
                stride = 2 if (b == 0 and i > 0) else 1
                blocks.append(_BasicBlock(cin, cout, stride))
                cin = cout
            setattr(self, f"layer{i+1}", nn.Sequential(*blocks))
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        for i in range(1, 5):
            x = getattr(self, f"layer{i}")(x)
        return self.fc(torch.flatten(self.avgpool(x), 1))


RESNET_CKPT = {
    "v1": "https://download.pytorch.org/models/resnet50-0676ba61.pth",
    "v2": "https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
    "r18": "https://download.pytorch.org/models/resnet18-5c106cde.pth",
}


class RESNETEncoder(nn.Module):
    def __init__(self, feature_len=768, pretrained=False, backbone="resnet50"):
        super().__init__()
        w = _ResNet50() if backbone == "resnet50" else _ResNetSmall()
        if pretrained:
            key = "v1" if backbone == "resnet50" else "r18"
            try:
                src = torch.hub.load_state_dict_from_url(
                    RESNET_CKPT[key], map_location="cpu", progress=False)
                own = w.state_dict()
                keep = {k: v for k, v in src.items()
                        if k in own and own[k].shape == v.shape and not k.startswith("fc.")}
                own.update(keep)
                w.load_state_dict(own)
            except Exception as e:      # 无网时不阻断训练，但必须显式说明
                print(f"  [warn] ImageNet 权重不可得，改为随机初始化: {e}", flush=True)
        w.conv1 = nn.Conv2d(1, 64, kernel_size=5, stride=2, padding=3, bias=False)
        n_in = w.fc.in_features
        w.fc = nn.Linear(n_in, feature_len)
        self.model = w

    def forward(self, x):                       # (B,T,H,W)
        b, t, h, w = x.shape
        return self.model(x.reshape(b * t, 1, h, w)).reshape(b, t, -1)


class TemporalTransEncoder(nn.Module):
    """等价于作者 TemporalTransEncoder(depth=2)：pos_embed + 2 层 pre-LN Transformer"""

    def __init__(self, seqlen, dim=768, depth=2, heads=8, mlp=512,
                 drop=0.1, drop_path=0.2):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, seqlen, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=dim, nhead=heads, dim_feedforward=mlp,
                dropout=drop, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.drops = nn.ModuleList([nn.Dropout(drop_path) for _ in range(depth)])

    def forward(self, x):
        x = x + self.pos_embed
        for blk, dp in zip(self.blocks, self.drops):
            x = x + dp(blk(x))
        return self.norm(x)


# ---------------------------------------------------------------- regressor
class Regressor(nn.Module):
    def __init__(self, smpl, feature_len=768, n_iter=3):
        super().__init__()
        npose = 24 * 6
        self.smpl = smpl
        self.n_iter = n_iter
        self.fc1 = nn.Linear(feature_len + npose + 10 + 3, 1024)
        self.drop1 = nn.Dropout()
        self.fc2 = nn.Linear(1024, 1024)
        self.drop2 = nn.Dropout()
        self.decpose = nn.Linear(1024, npose)
        self.decshape = nn.Linear(1024, 10)
        self.deccam = nn.Linear(1024, 3)
        for m in (self.decpose, self.decshape, self.deccam):
            nn.init.xavier_uniform_(m.weight, gain=0.01)
            nn.init.zeros_(m.bias)
        self.register_buffer("init_pose", torch.zeros(1, npose))
        self.register_buffer("init_shape", torch.zeros(1, 10))
        self.register_buffer("init_trans", torch.zeros(1, 3))

    def forward(self, x):
        B = x.shape[0]
        pose = self.init_pose.expand(B, -1)
        shape = self.init_shape.expand(B, -1)
        trans = self.init_trans.expand(B, -1)
        for _ in range(self.n_iter):
            h = self.drop2(self.fc2(self.drop1(self.fc1(
                torch.cat([x, pose, shape, trans], 1)))))
            pose = self.decpose(h) + pose
            shape = self.decshape(h) + shape
            trans = self.deccam(h) + trans
        R = rot6d_to_rotmat(pose.reshape(B, 24, 6))
        R = R + 1e-8 * torch.eye(3, device=R.device, dtype=R.dtype)[None, None]
        v, j = self.smpl(R, shape, trans)
        return {"R": R, "betas": shape, "trans": trans, "verts": v, "kp_3d": j}


class PIMeshNet(nn.Module):
    def __init__(self, seqlen=1, feature_len=768, trans_depth=2, n_iter=3,
                 pretrained=False, backbone="resnet50"):
        super().__init__()
        self.seqlen = seqlen
        self.feature_len = feature_len
        self.smpl = SMPLRot()
        self.encoder = RESNETEncoder(feature_len, pretrained, backbone)
        self.temp_encoder = TemporalTransEncoder(seqlen, feature_len, trans_depth)
        self.regressor = Regressor(self.smpl, feature_len, n_iter)

    def forward(self, x):
        b, t = x.shape[0], x.shape[1]
        z = self.temp_encoder(self.encoder(x)).reshape(b * t, self.feature_len)
        out = self.regressor(z)
        return {k: (v.reshape(b, t, *v.shape[1:]) if torch.is_tensor(v) else v)
                for k, v in out.items()}


# ---------------------------------------------------------------- data
def load_data(img=224):
    z = np.load(SRC)
    J = z["J"].astype(np.float64)
    P = z["P"].astype(np.float64)
    n, h, w = P.shape
    canvas = np.zeros((n, img, img), np.float32)
    vm, hm = (img - h) // 2, (img - w) // 2
    canvas[:, vm:vm + h, hm:hm + w] = P
    # 作者预处理：clip 512 -> /(512-min)
    canvas[canvas > 512] = 512
    lo = canvas.min()
    canvas = canvas / (512.0 - lo)
    return canvas, J, z["sid"], z["matt"]


def splits_of(sid, matt):
    return {"loso": sid, "lomo": matt,
            "joint": sid.astype(np.int64) * 100 + matt.astype(np.int64)}


def mpjpe_rootrel(pred, gt):
    """与 R58 基准完全一致：根相对 + 排除 pelvis -> 23 关节，单位 mm"""
    p = (pred - pred[:, :1])[:, 1:]
    g = (gt - gt[:, :1])[:, 1:]
    return float(np.linalg.norm(p - g, axis=-1).mean() * 1000)


def mpjpe_abs(pred, gt):
    return float(np.linalg.norm(pred - gt, axis=-1).mean() * 1000)


PIMESH11 = [15, 16, 17, 18, 19, 20, 21, 4, 5, 7, 8]   # nose(head)-proxy + 肩肘腕 + 膝踝


def mpjpe_11(pred, gt):
    return float(np.linalg.norm(pred[:, PIMESH11] - gt[:, PIMESH11], axis=-1).mean() * 1000)


# ---------------------------------------------------------------- train
def run_fold(canvas, Jt, tr, te, args, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = args._dev
    net = PIMeshNet(1, args.feature_len, args.trans_depth, args.n_iter,
                    args.pretrained, args.backbone).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=5e-3)
    steps = args.epochs * max(1, len(tr) // args.bs)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))

    Xtr = torch.from_numpy(canvas[tr][:, None]).float()
    Jtr = torch.from_numpy(Jt[tr]).float()

    for ep in range(args.epochs):
        net.train()
        perm = np.random.permutation(len(tr))
        tot = 0.0
        for i in range(0, len(tr) - args.bs + 1, args.bs):
            idx = perm[i:i + args.bs]
            xb = Xtr[idx].to(dev)
            jb = Jtr[idx].to(dev)
            out = net(xb)
            Rb, bt, ts, kp = out["R"][:, 0], out["betas"][:, 0], out["trans"][:, 0], out["kp_3d"][:, 0]
            # GT 旋转矩阵（从轴角）
            gtR = torch.from_numpy(_aa_to_rotmat_np(Jt_aa[idx])).float().to(dev)
            loss = (100.0 * F.l1_loss(Rb, gtR)
                    + 100.0 * F.l1_loss(bt, torch.from_numpy(Jt_bt[idx]).float().to(dev))
                    + 300.0 * F.l1_loss(ts, torch.from_numpy(Jt_ts[idx]).float().to(dev))
                    + 10.0 * F.mse_loss(kp, jb))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sch.step()
            tot += float(loss)
        if args.verbose and (ep % 10 == 0 or ep == args.epochs - 1):
            print(f"    ep{ep:3d} loss {tot / max(1, len(tr) // args.bs):.4f}", flush=True)

    net.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(te), 64):
            xb = torch.from_numpy(canvas[te[i:i + 64]][:, None]).float().to(dev)
            preds.append(net(xb)["kp_3d"][:, 0].cpu().numpy())
    pred = np.concatenate(preds).astype(np.float64)
    return pred


_AA = None
Jt_aa = None
Jt_bt = None
Jt_ts = None


def _aa_to_rotmat_np(aa):
    th = np.linalg.norm(aa, axis=-1, keepdims=True)
    k = aa / np.maximum(th, 1e-8)
    K = np.zeros(aa.shape[:-1] + (3, 3), np.float64)
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    I = np.eye(3)
    s = np.sin(th)[..., None]
    c = np.cos(th)[..., None]
    return I + s * K + (1 - c) * (K @ K)


def main():
    global Jt_aa, Jt_bt, Jt_ts
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="loso")
    ap.add_argument("--fold", type=int, default=-1, help="-1 表示全部折")
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--feature_len", type=int, default=768)
    ap.add_argument("--trans_depth", type=int, default=2)
    ap.add_argument("--n_iter", type=int, default=3)
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--backbone", default="resnet50", choices=["resnet50", "resnet18"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="强制 CPU（仅用于冒烟）")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    dev = "cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu"
    args._dev = dev

    canvas, J, sid, matt = load_data(args.img)
    z = np.load(SRC)
    Jt_aa = z["aa"].astype(np.float64)
    Jt_bt = z["betas"].astype(np.float64)
    Jt_ts = z["tr"].astype(np.float64)

    if args.smoke:
        print("smoke: forward only", flush=True)
        dev = args._dev
        net = PIMeshNet(1, args.feature_len, args.trans_depth, args.n_iter,
                        False, args.backbone).to(dev)
        n_par = sum(p.numel() for p in net.parameters())
        x = torch.from_numpy(canvas[:2][:, None]).float().to(dev)
        t0 = time.time()
        out = net(x)
        print(f"  params {n_par/1e6:.2f} M  fwd {time.time()-t0:.2f}s  dev {dev}")
        print(f"  kp3d {tuple(out['kp_3d'].shape)} verts {tuple(out['verts'].shape)} "
              f"betas {tuple(out['betas'].shape)}")
        pr = out["kp_3d"][:, 0].detach().cpu().numpy().astype(np.float64)
        print(f"  init MPJPE rootrel {mpjpe_rootrel(pr, J[:2]):.1f} mm"
              f"  abs {mpjpe_abs(pr, J[:2]):.1f} mm")
        # 梯度健全性
        loss = out["kp_3d"].pow(2).mean()
        loss.backward()
        gnorm = sum(float(p.grad.norm()) for p in net.parameters() if p.grad is not None)
        print(f"  grad norm {gnorm:.3f}")
        return

    g = splits_of(sid, matt)[args.split]
    heads = sorted(np.unique(g))
    if args.fold >= 0:
        heads = [heads[args.fold]]
    res = []
    for h in heads:
        te = np.where(g == h)[0]
        tr = np.where(g != h)[0]
        if len(te) < 2 or len(tr) < 20:
            continue
        t0 = time.time()
        pred = run_fold(canvas, J, tr, te, args, args.seed)
        gt = J[te]
        base = np.repeat(J[tr].mean(0, keepdims=True), len(te), 0)
        r = {"hold": int(h), "n_te": int(len(te)), "sec": round(time.time() - t0, 1),
             "mpjpe_rootrel": round(mpjpe_rootrel(pred, gt), 2),
             "mpjpe_abs": round(mpjpe_abs(pred, gt), 2),
             "mpjpe_11": round(mpjpe_11(pred, gt), 2),
             "baseline_rootrel": round(mpjpe_rootrel(base, gt), 2)}
        res.append(r)
        print(f"  hold={h:>3d} n={len(te):3d} rootrel {r['mpjpe_rootrel']:7.2f} "
              f"abs {r['mpjpe_abs']:7.2f} j11 {r['mpjpe_11']:7.2f} "
              f"base {r['baseline_rootrel']:7.2f} ({r['sec']}s)", flush=True)

    if res:
        agg = {"split": args.split, "tag": args.tag, "seed": args.seed,
               "folds": res,
               "mean_rootrel": round(float(np.mean([r["mpjpe_rootrel"] for r in res])), 2),
               "std_rootrel": round(float(np.std([r["mpjpe_rootrel"] for r in res])), 2),
               "mean_abs": round(float(np.mean([r["mpjpe_abs"] for r in res])), 2),
               "mean_11": round(float(np.mean([r["mpjpe_11"] for r in res])), 2),
               "baseline": round(float(np.mean([r["baseline_rootrel"] for r in res])), 2),
               "cfg": vars(args)}
        p = os.path.join(OUT, f"PIMESH_{args.split}_{args.tag}_s{args.seed}.json")
        json.dump(agg, open(p, "w"), ensure_ascii=False, indent=1)
        print(f" -> {p}  mean rootrel {agg['mean_rootrel']}±{agg['std_rootrel']} mm", flush=True)


if __name__ == "__main__":
    main()
