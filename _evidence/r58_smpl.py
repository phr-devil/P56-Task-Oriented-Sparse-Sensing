# -*- coding: utf-8 -*-
"""R58 | SMPL v1.0.0 加载器 + LBS 正运动学（numpy / torch 双实现）

数据: D:\\workbuddy-work\\56-data\\SMPL_python_v.1.0.0 (SMPL v1.0.0, 10 PCs, 6890 verts, 24 joints)
pkl 内含 chumpy 对象，此处用 FakeCh 反序列化后取 .x 原始数组，不依赖 chumpy 包。

对外:
  M = Model('m'|'f')            # 单例
  v, j = M.lbs(pose24x3, betas10, trans3)          # numpy
  v, j = M.lbs_t(pose, betas, trans)               # torch (differentiable)
  part = M.part_of_vertex()                        # (6890,) 0..23, 由蒙皮权重 argmax
"""
import io
import os
import pickle
import zipfile

import numpy as np

SMPL_DIR = r"D:\workbuddy-work\56-data\SMPL_python_v.1.0.0\smpl\models"
GENDER_FILE = {"m": "basicModel_m_lbs_10_207_0_v1.0.0.pkl",
               "f": "basicModel_f_lbs_10_207_0_v1.0.0.pkl"}

# SMPL 24 关节名（与 kintree 顺序一致）
JOINTS = ["pelvis", "lhip", "rhip", "spine1", "lknee", "rknee", "spine2", "lankle", "rankle",
          "spine3", "lfoot", "rfoot", "neck", "lclav", "rclav", "head", "lshoulder",
          "rshoulder", "lelbow", "relbow", "lwrist", "rwrist", "lhand", "rhand"]


class _FakeCh(object):
    """chumpy 占位类：pickle NEWOBJ 需要真类型；state 为 (__dict__, dterms, ids)。"""

    def __new__(cls, *a, **k):
        return object.__new__(cls)

    def __setstate__(self, state):
        if isinstance(state, tuple) and state and isinstance(state[0], dict):
            for k, v in state[0].items():
                setattr(self, k, v)
        elif isinstance(state, dict):
            self.__dict__.update(state)

    def __array__(self, dtype=None):
        return np.asarray(getattr(self, "x", np.zeros(0)), dtype=dtype)


class _Unp(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.startswith("chumpy"):
            return _FakeCh
        return super().find_class(mod, name)


def _read_pkl(path):
    raw = open(path, "rb").read()
    if raw[:4] == b"PK\x03\x04":  # 少数分发版本是 zip 包裹
        z = zipfile.ZipFile(io.BytesIO(raw))
        cand = [n for n in z.namelist() if n.endswith(".pkl")]
        raw = z.read(cand[0])
    return _Unp(io.BytesIO(raw), encoding="latin1").load()


def _arr(v):
    x = getattr(v, "x", v)
    return np.asarray(x)


class Model(object):
    def __init__(self, gender="m"):
        p = os.path.join(SMPL_DIR, GENDER_FILE[gender])
        d = _read_pkl(p)
        self.gender = gender
        self.v_template = _arr(d["v_template"]).astype(np.float64)          # (6890,3)
        self.shapedirs = _arr(d["shapedirs"]).astype(np.float64)            # (6890,3,10)
        self.posedirs = _arr(d["posedirs"]).astype(np.float64)              # (6890,3,207)
        self.weights = _arr(d["weights"]).astype(np.float64)                # (6890,24)
        self.faces = _arr(d["f"]).astype(np.int64)                          # (13776,3)
        self.kintree = _arr(d["kintree_table"]).astype(np.int64)            # (2,24)
        jr = d["J_regressor"]
        self.J_reg = np.asarray(jr.todense() if hasattr(jr, "todense") else _arr(jr),
                                np.float64)                                 # (24,6890)
        self.parents = self.kintree[0].copy()
        self.parents[0] = -1
        self.verts0 = self.v_template + np.einsum("vcb,b->vc", self.shapedirs, np.zeros(10))
        # 静止姿态关节
        self.J0 = self.J_reg @ self.v_template

    # ---------- 基本量 ----------
    def shaped(self, betas):
        return self.v_template + np.einsum("vcb,b->vc", self.shapedirs, np.asarray(betas)[:10])

    def part_of_vertex(self):
        return self.weights.argmax(1)

    # ---------- numpy LBS ----------
    def lbs(self, pose, betas=None, trans=None, return_J=True):
        pose = np.asarray(pose, np.float64).reshape(24, 3)
        betas = np.zeros(10) if betas is None else np.asarray(betas, np.float64).reshape(-1)[:10]
        trans = np.zeros(3) if trans is None else np.asarray(trans, np.float64).reshape(3)
        v_shaped = self.shaped(betas)
        J = self.J_reg @ v_shaped
        R = _rodrigues(pose)                                    # (24,3,3)
        G = np.zeros((24, 4, 4))
        for k in range(24):
            if self.parents[k] < 0:
                G[k, :3, :3] = R[k]
                G[k, :3, 3] = J[k]
            else:
                pa = self.parents[k]
                G[k, :3, :3] = G[pa, :3, :3] @ R[k]
                G[k, :3, 3] = G[pa, :3, 3] + G[pa, :3, :3] @ (J[k] - J[pa])
            G[k, 3, 3] = 1.0
        # 去掉静止姿态：Gp = G @ inv([I | J_k])  <=>  平移列减 R_glob @ J_k
        Gp = G.copy()
        Gp[:, :3, 3] = G[:, :3, 3] - np.einsum("kij,kj->ki", G[:, :3, :3], J)
        T = np.einsum("vk,kij->vij", self.weights, Gp)
        vh = np.concatenate([v_shaped, np.ones((len(v_shaped), 1))], 1)
        v = np.einsum("vij,vj->vi", T, vh)[:, :3]
        # posedirs
        pf = (R[1:] - np.eye(3)).reshape(-1)                     # (207,)
        v = v + np.einsum("vcb,b->vc", self.posedirs, pf)
        v = v + trans
        if not return_J:
            return v, None
        Jh = np.concatenate([J, np.ones((24, 1))], 1)
        j = np.einsum("kij,kj->ki", Gp, Jh)[:, :3] + trans
        return v, j

    # ---------- torch LBS ----------
    def lbs_t(self, pose, betas=None, trans=None):
        import torch
        pose = pose.reshape(24, 3)
        betas = torch.zeros(10, dtype=pose.dtype, device=pose.device) if betas is None else betas.reshape(-1)[:10]
        trans = torch.zeros(3, dtype=pose.dtype, device=pose.device) if trans is None else trans.reshape(3)
        D = pose.dtype
        sh = torch.as_tensor(self.shapedirs, dtype=D, device=pose.device)
        v_shaped = torch.as_tensor(self.v_template, dtype=D, device=pose.device) + torch.einsum("vcb,b->vc", sh, betas)
        J = torch.as_tensor(self.J_reg, dtype=D, device=pose.device) @ v_shaped
        R = _rodrigues_t(pose)
        I4 = torch.eye(4, dtype=D, device=pose.device)
        G = []
        for k in range(24):
            Tk = torch.zeros((4, 4), dtype=D, device=pose.device)
            Tk[:3, :3] = R[k]
            if self.parents[k] < 0:
                Tk[:3, 3] = J[k]
                Tk[3, 3] = 1.0
                G.append(Tk)
            else:
                pa = self.parents[k]
                Tk[:3, :3] = R[k]
                Tk[:3, 3] = J[k] - J[pa]
                Tk[3, 3] = 1.0
                G.append(G[pa] @ Tk)
        G = torch.stack(G)
        Gp = G.clone()
        Gp[:, :3, 3] = G[:, :3, 3] - torch.einsum("kij,kj->ki", G[:, :3, :3], J)
        W = torch.as_tensor(self.weights, dtype=D, device=pose.device)
        Tm = torch.einsum("vk,kij->vij", W, Gp)
        vh = torch.cat([v_shaped, torch.ones((len(v_shaped), 1), dtype=D, device=pose.device)], 1)
        v = torch.einsum("vij,vj->vi", Tm, vh)[:, :3]
        pf = (R[1:] - torch.eye(3, dtype=D, device=pose.device)).reshape(-1)
        v = v + torch.einsum("vcb,b->vc", torch.as_tensor(self.posedirs, dtype=D, device=pose.device), pf)
        v = v + trans
        Jh = torch.cat([J, torch.ones((24, 1), dtype=D, device=pose.device)], 1)
        j = torch.einsum("kij,kj->ki", Gp, Jh)[:, :3] + trans
        return v, j


def _rest(M, k):
    """静止姿态下关节 k 的局部变换 (J_k 平移)。"""
    T = np.eye(4)
    if M.parents[k] >= 0:
        T[:3, 3] = M.J0[k] - M.J0[M.parents[k]]
    else:
        T[:3, 3] = M.J0[k]
    return T


def _rodrigues(pose):
    th = np.linalg.norm(pose, axis=1)
    k = pose / np.maximum(th[:, None], 1e-12)
    K = np.zeros((len(pose), 3, 3))
    K[:, 0, 1] = -k[:, 2]; K[:, 0, 2] = k[:, 1]
    K[:, 1, 0] = k[:, 2]; K[:, 1, 2] = -k[:, 0]
    K[:, 2, 0] = -k[:, 1]; K[:, 2, 1] = k[:, 0]
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    I = np.eye(3)[None]
    return I + s * K + (1 - c) * (K @ K)


def _rodrigues_t(pose):
    import torch
    th = pose.norm(dim=1, keepdim=True)
    k = pose / th.clamp(min=1e-12)
    K = torch.zeros((len(pose), 3, 3), dtype=pose.dtype, device=pose.device)
    K[:, 0, 1] = -k[:, 2]; K[:, 0, 2] = k[:, 1]
    K[:, 1, 0] = k[:, 2]; K[:, 1, 2] = -k[:, 0]
    K[:, 2, 0] = -k[:, 1]; K[:, 2, 1] = k[:, 0]
    s, c = th.sin()[:, :, None], th.cos()[:, :, None]
    I = torch.eye(3, dtype=pose.dtype, device=pose.device)[None]
    return I + s * K + (1 - c) * (K @ K)


_M = {}


def get(gender="m"):
    if gender not in _M:
        _M[gender] = Model(gender)
    return _M[gender]


if __name__ == "__main__":
    M = get("m")
    print("verts", M.v_template.shape, "faces", M.faces.shape, "joints", M.J0.shape)
    v, j = M.lbs(np.zeros((24, 3)), np.zeros(10), np.zeros(3))
    print("T-pose z-range", round(float(v[:, 2].min()), 3), round(float(v[:, 2].max()), 3),
          "height", round(float(v[:, 1].max() - v[:, 1].min()), 3))
    # 与 pkl 自带 J (T-pose) 对比
    print("J0 max dev vs J field:", float(np.abs(M.J0 - _arr(_read_pkl(os.path.join(SMPL_DIR, GENDER_FILE["m"]))["J"])).max()))
    import torch
    vt, jt = M.lbs_t(torch.zeros(24, 3), torch.zeros(10), torch.zeros(3))
    print("torch/numpy max dev:", float((vt - torch.as_tensor(v)).abs().max()))
