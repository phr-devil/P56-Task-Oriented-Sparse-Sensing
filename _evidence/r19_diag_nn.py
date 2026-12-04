"""1-NN 基线诊断（单折，只读）：为什么 B5 比常数先验还差。"""
import sys
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "p_b"))
sys.path.insert(0, str(HERE))

import exp_core as EC
import protocol as P
import r19_a0 as A

act, region_pos, ns, na = EC.load_geom()
saved = A.json.loads((A.S0_RUN / "folds.json").read_text(encoding="utf-8"))
ST = A.build_stats(act, region_pos, ns, na, A.NN_POOL_PER_RECORD)
pool = ST["pool"]
s_star = 0
train = [s for s in range(ns) if s != s_star]
sel = np.array(saved[s_star]["layouts"]["region1"])

Rt_by_act, X_by_act = {}, {}
for j, xa, _ in EC.iter_subject(s_star, act):
    Rt_by_act[j] = P.region_mass(xa, region_pos)
    X_by_act[j] = xa

mask = pool["s"] != s_star
sd = pool["X"][mask][:, sel].astype(np.float64).std(axis=0)
sd[sd <= 0] = 1.0

num = ST["Rt_ok"][train].sum(axis=0)
den = ST["N_ok"][train].sum(axis=0)
m_pop = num.sum(axis=0) / max(float(den.sum()), 1.0)
nf = {j: Rt_by_act[j].shape[1] for j in Rt_by_act}

B0 = A.m4a_of(Rt_by_act, {j: np.repeat(m_pop[:, None], nf[j], 1) for j in Rt_by_act})
R5 = {j: A.knn1_predict(pool, mask, X_by_act[j][sel, :].astype(np.float64), sel, sd)
      for j in X_by_act}
B5 = A.m4a_of(Rt_by_act, R5)
R5r = {j: A.knn1_predict(pool, mask, X_by_act[j][sel, :].astype(np.float64), sel, None)
       for j in X_by_act}
B5r = A.m4a_of(Rt_by_act, R5r)
print("B0", round(B0["M4a"], 4), "B5(std)", round(B5["M4a"], 4),
      "B5(raw)", round(B5r["M4a"], 4))

# 逐帧诊断
tm, pm, zero_nn = [], [], []
for j in X_by_act:
    Rt = Rt_by_act[j]
    Rh = R5[j]
    cs_t, cs_h, ok = A._cs(Rt, Rh)
    tm.append(cs_t.sum(axis=0))
    pm.append(cs_h.sum(axis=0))
    zero_nn.append((Rh.sum(axis=0)[ok] <= 0).astype(float))
tm = np.concatenate(tm)
pm = np.concatenate(pm)
zn = np.concatenate(zero_nn)
print("true tot share sum: mean %.4f  | pred tot: mean %.4f  median %.4f"
      % (tm.mean(), pm.mean(), np.median(pm)))
print("frac pred mass==0 : %.4f   frac true mass==0: %.4f"
      % (zn.mean(), (tm <= 0).mean()))
# 分区 L1 误差分解：多少来自尺度错、多少来自形状错
err_shape = []
for j in X_by_act:
    cs_t, cs_h, ok = A._cs(Rt_by_act[j], R5[j])
    err_shape.append(np.abs(cs_h - cs_t).mean(axis=0))
err_shape = np.concatenate(err_shape)
print("frame loss mean %.4f  p90 %.4f" % (err_shape.mean(), np.quantile(err_shape, .9)))

# 1-NN 邻域距离分布 vs 池内典型距离
Xtr = pool["X"][mask][:, sel].astype(np.float64) / sd
tst = X_by_act[0][sel, :].astype(np.float64).T / sd
d = np.sqrt(((tst[:200, None, :] - Xtr[None, ::200, :]) ** 2).sum(-1))
print("nearest-neighbour distance (subset): median %.3f ; pool typical %.3f"
      % (np.median(d.min(axis=1)), np.median(d)))
