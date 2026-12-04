"""R18-A（v2）：事件定义审计 + 修正口径（纯计数，零拟合、零 Run、零下载）。

R17 用「盲率 0.97 vs 歧义率 0.008，差两个数量级」否定 AATS 前提。复核后发现**四处口径错误**：

  (E1) 事件空间不对。`amb = (dY<=2ε) & (~blind)`，即歧义率**已经条件化在盲的补集上**；
       把它与 `blind_rate` 并列比较数量级，等于比较 P(A|¬B) 与 P(B)。二者不可比。
  (E2) 判据语义错位。`blind` 是 18 通道 L2 < 3 kPa —— 这在帧总压力中位数 ~250 kPa、
       单帧接触只落在约 5 个 sensel 上的数据里，测的是"这一帧有没有接触到所选点"，
       不是"布局覆盖了哪些区"。覆盖必须用区级质量份额单独测（本脚本的 `U`）。
  (E3) δ 的量纲误读。`d_F` 是 18 区份额的 **L1 和**，范围 [0,2]。δ=0.4 折合每区平均
       差 0.022 —— 这是极松的判据，不是"明显不同"。δ 必须同时按 L1 与每区平均报。
  (E4) 除零。`amb_pairs / n_both_observed` 在多数受试者分母为 0 时爆掉（R17 未报该量，
       本脚本 v1 首跑即出现 33839 这类伪值）。本版改为**池化分子分母**并记录有效受试者数。

本脚本只定义事件与分母，**不拟合任何解码器**。布局取自训练折落盘结果。

四个事件（各自分母）：
  O  观测事件     : ‖y_t‖₂ > τ（分帧；τ=0 即严格非零）        分母 = 帧
  C  质量捕获     : Σ_t‖y_t‖₁ / Σ_t‖x_t‖₁（无量纲）            分母 = 帧（质量加权）
  U  未覆盖质量   : U_t = Σ_{r: A_r∩S=∅} w_{t,r}（真值份额）   分母 = 帧
  A  歧义事件     : d_y ≤ 2ε 且 d_F ≥ δ                        三个分母，见下

歧义的三个分母（这是 AATS 争议的核心，必须分开报）：
  A1 全对           ：所有跨活动帧对
  A2 双方观测非零   ：两帧都 ‖y‖>0 的对（"看到了却分不开"）
  A3 帧级覆盖       ：该帧是否存在歧义伙伴（分帧事件，可与 O/U 并列）

输出 `_evidence/R18A_EVENTS.json`。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "p_b"))
import protocol as P  # noqa: E402
import exp_core as EC  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NFOLD = 22
N_PER_ACT = 60
EPS = 5.0
MIN_TOTAL = 20.0
DELTAS = [0.2, 0.4, 0.6, 1.0, 1.4]
TAUS = [0.0, 1.0, 3.0, 5.0]
REL_TAU = 0.05
ARMS = ["region1", "freq", "freq_matched", "dopt"]


def load_layouts():
    s0 = json.load(open(ROOT / "_runs/PB_S0_20261123/folds.json", encoding="utf-8"))
    e1 = json.load(open(ROOT / "_runs/EXP_E1_DOPT_20261124/folds.json", encoding="utf-8"))
    out = []
    for a, b in zip(s0, e1):
        assert a["held_out"] == b["held_out"]
        lay = {k: np.asarray(a["layouts"][k], dtype=int) for k in ARMS[:3]}
        lay["dopt"] = np.asarray(b["layouts"]["dopt"], dtype=int)
        out.append({"held_out": int(a["held_out"]), "layout": lay})
    assert len(out) == NFOLD
    return out


def subject_frames(s, region_pos):
    act = EC.load_geom()[0]      # 修正：原始 725 行中只有 361 行有效且**非连续**
    Xs, Fs, As = [], [], []
    acc_mass = np.zeros(EC.DIM)
    acc_on = np.zeros(EC.DIM)
    n_all = 0
    for j, xa, keep in EC.iter_subject(s, act):
        x = np.maximum(xa[:, keep], 0.0).astype(np.float64)
        if x.shape[1] == 0:
            continue
        acc_mass += x.sum(axis=1)
        acc_on += (x > 0).sum(axis=1)
        n_all += x.shape[1]
        tot = x.sum(axis=0)
        cs = P.region_shares(x, region_pos)
        ok = np.all(np.isfinite(cs), axis=0) & (tot >= MIN_TOTAL)
        if ok.sum() < 5:
            continue
        x, cs = x[:, ok], cs[:, ok]
        idx = np.unique(np.linspace(0, x.shape[1] - 1, min(N_PER_ACT, x.shape[1])).astype(int))
        Xs.append(x[:, idx])
        Fs.append(cs[:, idx])
        As.append(np.full(idx.size, j, dtype=int))
    return (np.concatenate(Xs, 1), np.concatenate(Fs, 1), np.concatenate(As),
            acc_on / max(n_all, 1), acc_mass, n_all)


def uncovered_mask(sel, region_pos):
    return np.array([not np.isin(np.asarray(idx), sel).any() for idx in region_pos])


def main():
    _, region_pos, ns, _ = EC.load_geom()
    assert ns == NFOLD and len(region_pos) == 18
    folds = load_layouts()

    frames, act_freq_own, n_all = {}, np.zeros((ns, EC.DIM)), np.zeros(ns, dtype=int)
    for s in range(ns):
        X, F, A, af, _ms, nn = subject_frames(s, region_pos)
        frames[s] = (X, F, A)
        act_freq_own[s], n_all[s] = af, nn
        print(f"  load s{s:02d}: T={A.size} frames_all={nn}", flush=True)

    rows = {a: [] for a in ARMS}
    # 池化累计器：{arm: {...}}，全部为跨受试者求和
    pool = {a: {"pairs_all": 0, "pairs_seen": 0, "pairs_rel": 0, "frames": 0,
                "frames_obs": 0, "frames_zero": 0, "mass_num": 0.0, "mass_den": 0.0,
                "amb": {str(d): {"all": 0, "seen": 0, "rel": 0, "zero_pair": 0,
                                 "cov_frames": 0, "match": 0, "dF_sum": 0.0}
                        for d in DELTAS}} for a in ARMS}

    for s in range(ns):
        X, F, A = frames[s]
        T = A.size
        nx = np.sqrt((X * X).sum(axis=0)) + 1e-12
        tr = np.array([t for t in range(ns) if t != s])
        p_train = act_freq_own[tr].mean(axis=0)
        iu, ju = np.triu_indices(T, k=1)
        m = A[iu] != A[ju]
        iu, ju = iu[m], ju[m]
        dF = np.abs(F[:, iu] - F[:, ju]).sum(axis=0)

        for a in ARMS:
            sel = folds[s]["layout"][a]
            Y = X[sel, :]
            by = np.sqrt((Y * Y).sum(axis=0))
            rho = by / nx
            unc = uncovered_mask(sel, region_pos)
            U = F[unc].sum(axis=0) if unc.any() else np.zeros(T)
            obs = {f"tau_{t:g}": float((by > t).mean()) for t in TAUS}
            obs_rel = float((rho > REL_TAU).mean())
            pi = p_train[sel]
            obs_indep = float(1.0 - np.prod(1.0 - pi))

            dY = np.empty(iu.size)
            for c0 in range(0, iu.size, 200_000):
                c1 = min(c0 + 200_000, iu.size)
                d = Y[:, iu[c0:c1]] - Y[:, ju[c0:c1]]
                dY[c0:c1] = np.sqrt((d * d).sum(axis=0))
            amb_raw = dY <= 2 * EPS
            seen_i, seen_j = by[iu] > 0, by[ju] > 0
            both_seen = seen_i & seen_j
            both_rel = (rho[iu] > REL_TAU) & (rho[ju] > REL_TAU)

            pl = pool[a]
            pl["pairs_all"] += int(iu.size)
            pl["pairs_seen"] += int(both_seen.sum())
            pl["pairs_rel"] += int(both_rel.sum())
            pl["frames"] += int(T)
            pl["frames_obs"] += int((by > 0).sum())
            pl["mass_num"] += float(Y.sum())
            pl["mass_den"] += float(X.sum())

            per_delta = {}
            for dd in DELTAS:
                amb = amb_raw & (dF >= dd)
                n_amb = int(amb.sum())
                n_seen = int((amb & both_seen).sum())
                n_rel = int((amb & both_rel).sum())
                zero_pair = int((amb & (~seen_i) & (~seen_j)).sum())
                cov = np.zeros(T, dtype=bool)
                cov[iu[amb]] = True
                cov[ju[amb]] = True
                order = np.argsort(-dF[amb]) if n_amb else np.zeros(0, dtype=int)
                ii, jj = iu[amb][order], ju[amb][order]
                used = np.zeros(T, dtype=bool)
                nm = 0
                for x1, x2 in zip(ii, jj):
                    if not used[x1] and not used[x2]:
                        used[x1] = used[x2] = True
                        nm += 1
                per_delta[str(dd)] = {
                    "amb_pairs": n_amb, "amb_seen": n_seen, "amb_rel": n_rel,
                    "amb_both_zero": zero_pair,
                    "rate_all_pairs": n_amb / max(iu.size, 1),
                    "rate_given_both_observed": n_seen / both_seen.sum() if both_seen.any() else None,
                    "rate_given_both_rel_observed": n_rel / both_rel.sum() if both_rel.any() else None,
                    "zero_pair_share": zero_pair / n_amb if n_amb else None,
                    "frame_coverage": float(cov.mean()),
                    "matching_frac": float(nm / T),
                    "mean_dF_when_amb": float(dF[amb].mean()) if n_amb else 0.0,
                }
                q = pl["amb"][str(dd)]
                q["all"] += n_amb; q["seen"] += n_seen; q["rel"] += n_rel
                q["zero_pair"] += zero_pair; q["cov_frames"] += int(cov.sum())
                q["match"] += nm; q["dF_sum"] += float(dF[amb].sum())

            rows[a].append({
                "subject": s, "n_frames": int(T), "n_pairs": int(iu.size),
                "obs": obs, "obs_rel": obs_rel, "obs_indep_pred": obs_indep,
                "obs_excess_over_indep": obs["tau_0"] - obs_indep,
                "mass_capture": float(Y.sum() / (X.sum() + 1e-12)),
                "uncovered_mass_mean": float(U.mean()),
                "uncovered_mass_p90": float(np.quantile(U, 0.9)),
                "uncovered_regions": int(unc.sum()),
                "uncovered_frames_frac": float((U > 0).mean()),
                "rho_median": float(np.median(rho)),
                "ambiguity": per_delta,
            })
            print(f"  s{s:02d} {a:13s} obs={obs['tau_0']:.3f} cap={Y.sum()/X.sum():.4f} "
                  f"U={U.mean():.3f} amb/all(0.4)={per_delta['0.4']['rate_all_pairs']:.4f} "
                  f"amb|seen={(per_delta['0.4']['rate_given_both_observed'] or float('nan')):.4f}",
                  flush=True)

    def agg(a):
        R = rows[a]
        return {
            "n_subjects": len(R),
            "obs_tau0": float(np.mean([r["obs"]["tau_0"] for r in R])),
            "obs_tau1": float(np.mean([r["obs"]["tau_1"] for r in R])),
            "obs_tau3": float(np.mean([r["obs"]["tau_3"] for r in R])),
            "obs_tau5": float(np.mean([r["obs"]["tau_5"] for r in R])),
            "obs_sd_tau0": float(np.std([r["obs"]["tau_0"] for r in R])),
            "obs_rel": float(np.mean([r["obs_rel"] for r in R])),
            "obs_indep_pred": float(np.mean([r["obs_indep_pred"] for r in R])),
            "obs_excess_over_indep": float(np.mean([r["obs_excess_over_indep"] for r in R])),
            "mass_capture": float(np.mean([r["mass_capture"] for r in R])),
            "uncovered_mass_mean": float(np.mean([r["uncovered_mass_mean"] for r in R])),
            "uncovered_mass_p90": float(np.mean([r["uncovered_mass_p90"] for r in R])),
            "uncovered_regions": float(np.mean([r["uncovered_regions"] for r in R])),
            "uncovered_frames_frac": float(np.mean([r["uncovered_frames_frac"] for r in R])),
            "rho_median": float(np.mean([r["rho_median"] for r in R])),
            "n_subjects_with_both_observed": int(sum(
                1 for r in R if r["ambiguity"]["0.4"]["rate_given_both_observed"] is not None)),
            "ambiguity_pooled": {
                str(d): {
                    "rate_all_pairs": pool[a]["amb"][str(d)]["all"] / max(pool[a]["pairs_all"], 1),
                    "rate_given_both_observed":
                        pool[a]["amb"][str(d)]["seen"] / max(pool[a]["pairs_seen"], 1),
                    "rate_given_both_rel_observed":
                        pool[a]["amb"][str(d)]["rel"] / max(pool[a]["pairs_rel"], 1),
                    "zero_pair_share": pool[a]["amb"][str(d)]["zero_pair"]
                                       / max(pool[a]["amb"][str(d)]["all"], 1),
                    "frame_coverage": pool[a]["amb"][str(d)]["cov_frames"] / max(pool[a]["frames"], 1),
                    "matching_frac": pool[a]["amb"][str(d)]["match"] / max(pool[a]["frames"], 1),
                    "mean_dF_when_amb": pool[a]["amb"][str(d)]["dF_sum"]
                                        / max(pool[a]["amb"][str(d)]["all"], 1),
                    "delta_per_region": d / 18.0,
                } for d in DELTAS},
        }

    out = {
        "meta": {
            "script": "_evidence/r18a_events.py",
            "kind": "DESCRIPTIVE_ONLY_NO_FIT_NO_RUN_NO_DOWNLOAD",
            "supersedes": "_evidence/r17a_ambiguity_scan.py 的 blind-vs-amb 数量级论证",
            "errors_found_in_r17": {
                "E1_event_space": "amb 已条件化在 ~blind 上，不可与 blind_rate 比数量级",
                "E2_semantics": "blind = 18 通道 L2 < 3 kPa，测的是'本帧有无接触'，不是区级覆盖",
                "E3_scale": "d_F 是 18 区份额 L1 和；δ=0.4 折合每区平均差 0.022，判据极松",
                "E4_division": "amb|both_observed 在分母为 0 时爆掉（v1 首跑出现 33839）",
            },
            "eps_kpa": EPS, "radius_kpa": 2 * EPS, "min_total_kpa": MIN_TOTAL,
            "frame_population": f"21 activities x <= {N_PER_ACT} evenly spaced frames, total >= {MIN_TOTAL} kPa",
            "pair_population": "cross-activity only (time-far by construction)",
            "aggregation": "歧义率全部为池化分子/分母（先跨受试者求和再相除），非比值均值",
            "layout_source": "S0 folds.json (region1/freq/freq_matched) + E1 folds.json (dopt)",
        },
        "arms": rows,
        "summary": {a: agg(a) for a in ARMS},
    }
    dst = ROOT / "_evidence/R18A_EVENTS.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=_d), encoding="utf-8")
    print(f"\n写出 {dst}")

    print("\n== 修正口径后（池化）==")
    print(f"{'arm':13s} {'obs>0':>6s} {'indep':>6s} {'cap':>7s} {'U':>6s} "
          f"{'amb/all':>8s} {'amb|seen':>9s} {'zero%':>6s} {'cov':>6s} {'match':>6s}")
    for a in ARMS:
        v = out["summary"][a]
        d4 = v["ambiguity_pooled"]["0.4"]
        print(f"{a:13s} {v['obs_tau0']:6.3f} {v['obs_indep_pred']:6.3f} {v['mass_capture']:7.4f} "
              f"{v['uncovered_mass_mean']:6.3f} {d4['rate_all_pairs']:8.4f} "
              f"{d4['rate_given_both_observed']:9.4f} {d4['zero_pair_share']:6.3f} "
              f"{d4['frame_coverage']:6.3f} {d4['matching_frac']:6.3f}")


def _d(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


if __name__ == "__main__":
    main()
