"""R19 交叉检验：逐帧失败是否由"歧义"驱动，且非线性（1-NN）比线性（岭）更敏感。

属 G18-5（逐帧误差 vs 盲/歧义）与 G18-2（1-NN）的交叉项，不新增模型族、不新增数据。

    python _evidence/r19b_nonlin_amb.py

问法：对同一批帧、同一批歧义标记，比较
  - 岭（B3, region1）：M2 较差、M4a 较好（尾部受控）
  - 1-NN（B5, region1）：M2 更好、M4a 更差（尾部失控）
若 1-NN 的尾部失败在**歧义帧**上显著集中、而岭不集中，则"歧义"就是二者分化的机制，
而不是两条互不相干的观察。
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "p_b"))
sys.path.insert(0, str(HERE))

import exp_core as EC       # noqa: E402
import protocol as P        # noqa: E402
import r19_a0 as A          # noqa: E402

act, region_pos, ns, na = EC.load_geom()
saved = json.loads((A.S0_RUN / "folds.json").read_text(encoding="utf-8"))
ST = A.build_stats(act, region_pos, ns, na, A.NN_POOL_PER_RECORD)
pool = ST["pool"]
G = EC.build_grams()
Gv, Nv = G["G_S0"], G["N_S0"]

acc = {m: {"loss": [], "amb": [], "blind": []} for m in ("B3", "B5")}
for s_star in range(ns):
    train = [s for s in range(ns) if s != s_star]
    Aug_total = Gv[train].sum(axis=0)
    chunks = EC.chunks_of(train, 5)
    Aug_chunks = [Gv[c].sum(axis=0) for c in chunks]
    nfr = [int(Nv[c].sum()) for c in chunks]
    sel = np.array(saved[s_star]["layouts"]["region1"])
    alpha, _, _ = EC.select_hyper(Aug_total, Aug_chunks, sel, nfr, A.ALPHAS_S0,
                                  mode="alpha", penalize_intercept=True)
    Wb = EC.fit_from_gram(Aug_total, sel, alpha, penalize_intercept=True)
    mask = pool["s"] != s_star
    sd = pool["X"][mask][:, sel].astype(np.float64).std(axis=0)
    sd[sd <= 0] = 1.0

    for j, xa, _ in EC.iter_subject(s_star, act):
        Rt = P.region_mass(xa, region_pos)
        Rh3 = P.region_mass(EC.predict(Wb, sel, xa), region_pos)
        Rh5 = A.knn1_predict(pool, mask, xa[sel, :].astype(np.float64), sel, sd)
        cs_t, cs_h3, ok = A._cs(Rt, Rh3)
        _, cs_h5, _ = A._cs(Rt, Rh5)
        T = cs_t.shape[1]
        if T == 0:
            continue
        y = xa[sel, :][:, ok]
        rng = np.random.default_rng([A.PAIR_SEED, s_star, j])
        perm = rng.permutation(T)
        i1, i2 = perm[0::2], perm[1::2]
        m = min(i1.size, i2.size)
        i1, i2 = i1[:m], i2[:m]
        dy = np.linalg.norm(y[:, i1] - y[:, i2], axis=0)
        dF = np.abs(cs_t[:, i1] - cs_t[:, i2]).sum(axis=0)
        ap = (dy <= 2 * A.EPS_KPA) & (dF >= A.DELTA)
        av = np.zeros(T, dtype=np.int8)
        av[i1[ap]] = 1
        av[i2[ap]] = 1
        bl = (np.abs(y).sum(axis=0) == 0).astype(np.int8)
        for name, cs_h in (("B3", cs_h3), ("B5", cs_h5)):
            acc[name]["loss"].append(np.abs(cs_h - cs_t).mean(axis=0))
        acc["B3"]["amb"].append(av)
        acc["B3"]["blind"].append(bl)
        acc["B5"]["amb"].append(av)
        acc["B5"]["blind"].append(bl)
    print(f"  fold {s_star} ok", flush=True)

out = {}
for name in ("B3", "B5"):
    loss = np.concatenate(acc[name]["loss"])
    amb = np.concatenate(acc[name]["amb"]).astype(bool)
    blind = np.concatenate(acc[name]["blind"]).astype(bool)
    obs = ~blind
    tail = loss >= np.quantile(loss, 0.90)
    # 尾部质量集中度：最高 10% 的帧占全部损失的比例
    top = np.argsort(-loss)[:max(int(0.1 * loss.size), 1)]
    out[name] = {
        "M2": float(loss.mean()),
        "p90": float(np.quantile(loss, 0.90)),
        "cvar90_frame": float(loss[top].mean()),
        "tail_mass_share": float(loss[top].sum() / loss.sum()),
        "tail_rate_if_amb": float(tail[amb].mean()),
        "tail_rate_if_noamb": float(tail[~amb].mean()),
        "ratio": float(tail[amb].mean() / max(tail[~amb].mean(), 1e-12)),
        "loss_if_amb": float(loss[amb].mean()),
        "loss_if_noamb": float(loss[~amb].mean()),
        "loss_if_amb_observed": float(loss[amb & obs].mean()),
        "loss_if_noamb_observed": float(loss[~amb & obs].mean()),
        "tail_rate_if_amb_observed": float(tail[amb & obs].mean()),
        "tail_rate_if_noamb_observed": float(tail[~amb & obs].mean()),
    }
    print(name, {k: (round(v, 4) if isinstance(v, float) else v)
                 for k, v in out[name].items()}, flush=True)

ob = HERE / "R19B_NONLIN_AMB.json"
ob.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("written", ob)
