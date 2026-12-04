"""R17-B：两条"先验基线" + 盲/歧义随预算 k 的相变（纯描述统计，零拟合、零 Run）。

三件事：

(1) **先验基线**。`M4a` 的聚合方式（活动等权 + 区内 18 区等权 CVaR）原样复刻，
    但把"预测"换成不含任何布局信息的常数向量：
      (a) `pop_prior`：训练折 21 个受试者的平均份额向量 F̄（跨受试者先验）；
      (b) `subj_prior`：该受试者自己的平均份额向量（个体先验，**用了测试侧数据，
          只是上界参照，不是可部署结果**）。
    若 (a) 已经接近各臂实测 `M4a`，则 18 节点布局的贡献落在"先验之上很小的增量"上——
    这会直接改变对全部历史比较的解读，必须先测。

(2) **盲率 vs 歧义率随 k 的相变**。k 从 3 到 24，三条选点链：
      `hot`  = 训练折活动等权热度前 k（＝ `freq` 臂的嵌套延拓）
      `dopt` = 训练折 Gram 上的贪心主元（＝ `dopt` 臂的嵌套延拓）
      `rand` = 固定种子随机（空对照）
    同一批固定帧、同一批固定跨活动样本对。
    盲判据：`min(||y_i||,||y_j||) < f`；歧义判据：`||y_i−y_j|| ≤ 2ε` 且 `d_F ≥ δ`。

(3) **A2 在歧义主导区重测**。k=18 时歧义对几乎为空（A1 实测 0.03%），故"低压力高辨识
    价值节点"在那里不可检验；改在 k∈{4,6} 重测，并用**秩**而非比值统计压力水平。

只做计数、分位数与代数平均；不拟合任何解码器；布局全部来自训练折。
输出 `_evidence/R17B_REGIME.json`。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "p_b"))
import protocol as P  # noqa: E402
import exp_core as EC  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NFOLD = 22
N_PER_ACT = 40
EPS = 5.0
FLOORS = [1.0, 3.0, 5.0]
DELTA = 0.4
KS = [3, 4, 6, 8, 10, 12, 15, 18, 21, 24]
MIN_TOTAL = 20.0
CACHE = ROOT / "_evidence/r17_frames_cache.npz"


def load_grams():
    z = np.load(ROOT / "_evidence/r14_subject_grams_v2.npz")
    return z["G_S0"][:, :361, :361]


def greedy_chain(G361, kmax):
    """贪心主元链（Schur 补 + argmax），返回长度 kmax 的**有序**位置序列。"""
    A = np.array(G361, dtype=np.float64, copy=True)
    order = []
    for _ in range(kmax):
        j = int(np.argmax(np.diag(A)))
        order.append(j)
        d = A[j, j]
        if d <= 0:
            break
        p = A[:, j].copy()
        A -= np.outer(p, p) / d
        A[j, :] = 0.0
        A[:, j] = 0.0
    return np.array(order, dtype=int)


def pass_a():
    """收集：逐位置热度、逐活动平均份额、全帧份额（先验基线用）、抽样索引。"""
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        print("  复用缓存", CACHE.name)
        return z
    _, region_pos, ns, _ = EC.load_geom()
    act = EC.load_geom()[0]      # 修正：原始 725 行中只有 361 行有效且**非连续**
    mass = np.zeros((ns, 361))
    actF = np.zeros((ns, 21, 18))
    Fs, As, Idx = [], [], []
    for s in range(ns):
        acc = np.zeros(361)
        nact = 0
        Ff, Af, Ix = [], [], []
        base = 0                                  # 该受试者已累计帧数（全局索引偏移）
        for j, xa, keep in EC.iter_subject(s, act):
            x = np.maximum(xa[:, keep], 0.0).astype(np.float64)
            T = x.shape[1]
            if T == 0:
                Af.append(np.zeros(0, dtype=np.int8)); Ff.append(np.zeros((18, 0), dtype=np.float32))
                continue
            tot = x.sum(axis=0)
            cs = P.region_shares(x, region_pos)
            ok = np.all(np.isfinite(cs), axis=0) & (tot >= MIN_TOTAL)
            if ok.sum() >= 5:
                acc += x[:, ok].mean(axis=1)
                actF[s, j, :] = cs[:, ok].mean(axis=1)
                nact += 1
            else:
                actF[s, j, :] = np.nan
            good = np.where(ok)[0]
            pick = np.unique(np.linspace(0, good.size - 1, min(N_PER_ACT, good.size)).astype(int)) \
                if good.size else np.zeros(0, dtype=int)
            Ix.append(base + good[pick])
            Ff.append(cs.astype(np.float32))
            Af.append(np.full(T, j, dtype=np.int8))
            base += T
        mass[s] = acc / max(nact, 1)
        Fs.append(np.hstack(Ff) if Ff else np.zeros((18, 0), np.float32))
        As.append(np.concatenate(Af) if Af else np.zeros(0, np.int8))
        Idx.append(np.concatenate(Ix) if Ix else np.zeros(0, int))
        print(f"  s{s:02d} T={As[-1].size} sub={Idx[-1].size}", flush=True)
    ioff = np.cumsum([0] + [ix.size for ix in Idx])
    np.savez_compressed(CACHE, mass=mass, actF=actF,
                        F=np.hstack(Fs), act=np.concatenate(As),
                        idx=np.concatenate(Idx), ioff=ioff,
                        off=np.cumsum([0] + [f.shape[1] for f in Fs]))
    return np.load(CACHE, allow_pickle=True)


def prior_baseline(z):
    """复刻 M4a 聚合，预测换成常数先验。"""
    F, act, off = z["F"], z["act"], z["off"]
    actF = z["actF"]
    ns = 22
    rows = []
    for s in range(ns):
        sl = slice(off[s], off[s + 1])
        Fs, As = F[:, sl].astype(np.float64), act[sl]
        tr = [t for t in range(ns) if t != s]
        pop = np.nanmean(actF[tr].reshape(-1, 18), axis=0)
        pop = pop / pop.sum()
        own = actF[s]
        own = np.nanmean(own, axis=0)
        own = own / own.sum()
        r = {"subject": s}
        for name, vec in (("pop_prior", pop), ("subj_prior", own)):
            by_act = {}
            for a in np.unique(As):
                m = As == a
                if m.sum() < P.CVAR_MIN_N:
                    continue
                by_act[int(a)] = np.abs(vec[:, None] - Fs[:, m])
            agg = P.cvar_region_activity(by_act)
            r[name] = float(agg["primary"])
        # 按活动的人群先验（知道"这是什么活动"，但不知道这一帧）
        by_act = {}
        for a in np.unique(As):
            m = As == a
            if m.sum() < P.CVAR_MIN_N:
                continue
            v = actF[tr][:, int(a), :]
            v = np.nanmean(v, axis=0)
            if not np.isfinite(v).all() or v.sum() <= 0:
                continue
            v = v / v.sum()
            by_act[int(a)] = np.abs(v[:, None] - Fs[:, m])
        r["pop_prior_act"] = float(P.cvar_region_activity(by_act)["primary"])
        rows.append(r)
    return rows


def main():
    z = pass_a()
    actF, mass, off, idx, ioff = z["actF"], z["mass"], z["off"], z["idx"], z["ioff"]
    G = load_grams()
    _, region_pos, ns, _ = EC.load_geom()
    act_all = EC.load_geom()[0]  # 修正：见上

    print("\n== 先验基线 ==")
    pb = prior_baseline(z)
    pop = np.array([r["pop_prior"] for r in pb])
    own = np.array([r["subj_prior"] for r in pb])
    pact = np.array([r["pop_prior_act"] for r in pb])
    print(f"  pop_prior  mean={pop.mean():.4f}  sd={pop.std():.4f}")
    print(f"  pop_prior_act mean={pact.mean():.4f}  sd={pact.std():.4f}")
    print(f"  subj_prior mean={own.mean():.4f}  sd={own.std():.4f}")

    pj = {}
    for run, tag in [("PB_S0_20261123", "S0"), ("EXP_E1_DOPT_20261124", "E1")]:
        d = json.load(open(ROOT / f"_runs/{run}/per_subject.json", encoding="utf-8"))
        for si, rec in enumerate(d):
            for a, ag in rec["aggregate"].items():
                pj[(tag, si, a)] = float(ag["M4a"])
    arms = {}
    for a in ["region1", "freq", "freq_matched", "dopt"]:
        tag = "E1" if a == "dopt" else "S0"
        v = np.array([pj[(tag, s, a)] for s in range(ns)])
        arms[a] = {"mean": float(v.mean()), "sd": float(v.std())}
        print(f"  {a:13s} mean={v.mean():.4f}")
    # 逐受试者：先验 vs 各臂的差
    gaps = {}
    for a in arms:
        tag = "E1" if a == "dopt" else "S0"
        v = np.array([pj[(tag, s, a)] for s in range(ns)])
        gaps[a] = {"vs_pop_prior": float((pop - v).mean()),
                   "vs_subj_prior": float((own - v).mean()),
                   "win_vs_pop": int((v < pop).sum())}
    print("  逐臂相对 pop_prior 的改善:", json.dumps(gaps, ensure_ascii=False))

    # ---------- k 相变 ----------
    print("\n== k 相变 ==")
    out_rows = {str(f): {c: [] for c in ("hot", "dopt", "rand")} for f in FLOORS}
    rng = np.random.default_rng(20261124)
    for s in range(ns):
        sl = slice(off[s], off[s + 1])
        F = z["F"][:, sl].astype(np.float64)
        Xs_idx = idx[ioff[s]:ioff[s + 1]]
        A = z["act"][sl][Xs_idx]      # 抽样帧的活动号（必须与 X 对齐）
        F = F[:, Xs_idx]              # 抽样帧的份额
        X = _frames(s, act_all, Xs_idx)
        iu, ju = np.triu_indices(A.size, k=1)
        m = A[iu] != A[ju]
        iu, ju = iu[m], ju[m]
        dF = np.abs(F[:, iu] - F[:, ju]).sum(axis=0)

        tr = [t for t in range(ns) if t != s]
        hot = np.argsort(-mass[tr].mean(axis=0))
        Gtr = G[tr].sum(axis=0)
        dch = greedy_chain(Gtr, max(KS))
        chains = {"hot": hot, "dopt": dch, "rand": rng.permutation(361)}
        for cname, ch in chains.items():
            d2 = np.zeros(iu.size); qi = np.zeros(iu.size); qj = np.zeros(iu.size)
            res = []
            for step in range(max(KS)):
                p = int(ch[step])
                xi, xj = X[p, iu], X[p, ju]
                d2 += (xi - xj) ** 2
                qi += xi ** 2; qj += xj ** 2
                k = step + 1
                if k in KS:
                    dy = np.sqrt(d2); bi = np.sqrt(qi); bj = np.sqrt(qj)
                    rec = {"k": k}
                    for f in FLOORS:
                        blind = np.minimum(bi, bj) < f
                        amb = (~blind) & (dy <= 2 * EPS) & (dF >= DELTA)
                        rec[str(f)] = [float(blind.mean()), float(amb.mean())]
                    res.append(rec)
            for f in FLOORS:
                out_rows[str(f)][cname].append(
                    {r["k"]: r[str(f)] for r in res})
        print(f"  s{s:02d} done", flush=True)

    summary = {}
    for f in FLOORS:
        summary[str(f)] = {}
        for c in ("hot", "dopt", "rand"):
            summary[str(f)][c] = {
                str(k): [
                    float(np.mean([r[k][0] for r in out_rows[str(f)][c]])),
                    float(np.mean([r[k][1] for r in out_rows[str(f)][c]])),
                ] for k in KS
            }

    out = {
        "meta": {
            "script": "_evidence/r17b_regime.py",
            "kind": "DESCRIPTIVE_ONLY_NO_FIT_NO_RUN",
            "eps_kpa": EPS, "radius_kpa": 2 * EPS, "floors_kpa": FLOORS,
            "delta": DELTA, "ks": KS, "frames_per_act": N_PER_ACT,
            "frames_per_subject": "21 activities x <=40 evenly spaced informative frames",
            "pair_population": "cross-activity only",
            "chains": {"hot": "training-fold activity-equal mass, top-k prefix",
                       "dopt": "training-fold Gram greedy pivot prefix",
                       "rand": "fixed seed permutation prefix (null control)"},
        },
        "prior_baseline": {"rows": pb, "mean_pop": float(pop.mean()),
                           "mean_subj": float(own.mean()), "arms": arms, "gaps": gaps, "mean_pop_act": float(pact.mean())},
        "regime": {"rows": out_rows, "summary": summary},
    }
    dst = ROOT / "_evidence/R17B_REGIME.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=_d), encoding="utf-8")
    print(f"\n写出 {dst}")

    for f in FLOORS:
        print(f"\n-- floor={f} kPa：blind / amb --")
        print("  k   " + "  ".join(f"{c:>13s}" for c in ("hot", "dopt", "rand")))
        for k in KS:
            line = f"  {k:3d} "
            for c in ("hot", "dopt", "rand"):
                b, a = summary[str(f)][c][str(k)]
                line += f"  {b:.3f}/{a:.4f}"
            print(line)


def _frames(s, act, want):
    """重读受试者，按抽样索引取帧（非负、float64）。"""
    buf, off = [], 0
    for j, xa, keep in EC.iter_subject(s, act):
        x = np.maximum(xa[:, keep], 0.0).astype(np.float64)
        buf.append(x); off += x.shape[1]
    X = np.hstack(buf) if buf else np.zeros((361, 0))
    return X[:, want]


def _d(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(type(o))


if __name__ == "__main__":
    main()
