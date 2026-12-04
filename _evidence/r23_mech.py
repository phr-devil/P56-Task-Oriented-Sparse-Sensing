"""R23D：用真实几何量化"定位误差"机制（R22 的机制主张首次被直接测量）。

R22 断言"误差来自代表点不在当前受载位置"，但当时没有几何，只能用数据二阶矩做代理，
且据此否证了"分散取点"。R23A 修正了几何（29×25 列主序，17/18 区为严格矩形），
于是三件事可以直接做：

M1 距离–损失关系：逐区逐帧算**接触质心**（按区内压强加权）与所读节点的网格距离 d，
   分箱看份额误差；并算尾帧（每记录每区最差 10%）与非尾帧的 d 分布差。
M2 几何定义的区内分散（R22 用数据二阶矩的做法被否证，这里用真几何重测）：
   k=1 单点 / k=2 单点+最远点 / k=2 单点+质心最近点 / k=4 四角 / k=4 贪心最大最小距离。
M3 损失是否被"过渡帧"主导：逐区逐帧的 |Δmass| 与损失的关系，以及尾帧中过渡帧占比。
   若过渡帧占主导，则"定位误差"只是部分解释，需与"状态切换"并列。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import r23_lib as L          # noqa: E402

BINS = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 99.0])
BIN_LABEL = ["d<0.5", "0.5-1", "1-2", "2-3", ">3"]


def static_rh(recs, subsets, a, b):
    Rt_by, Rh_by = {}, {}
    for j, Rt, X in recs:
        Rh = np.repeat(np.asarray(b, float)[:, None], Rt.shape[1], axis=1)
        for r, arr in subsets.items():
            arr = np.asarray(arr, int)
            if arr.size:
                Rh[r] = np.maximum(a[r] * X[arr, :].sum(0) + b[r], 0.0)
        Rt_by[j] = Rt; Rh_by[j] = Rh
    return Rt_by, Rh_by


def spread_designs(region_pos, rc, top1):
    """五种区内取点设计（全部用真几何；k=1/2/4）。"""
    d = {}
    d["k1_top"] = {r: np.array([top1[r][0]]) for r in range(18)}
    k2f, k2c, k4c, k4s = {}, {}, {}, {}
    for r, idx in enumerate(region_pos):
        cells = rc[idx]
        t = top1[r][0]
        loc = int(np.where(idx == t)[0][0])
        dist = ((cells - cells[loc]) ** 2).sum(1)
        far = int(np.argmax(dist))
        ctr = cells.mean(0)
        near = int(np.argmin(((cells - ctr) ** 2).sum(1)))
        k2f[r] = np.array([t, int(idx[far])])
        k2c[r] = np.array([t, int(idx[near])])
        # 四角：在 bbox 四角各取最近的实际单元（去重后补足 4 个）
        r0, r1 = cells[:, 0].min(), cells[:, 0].max()
        c0, c1 = cells[:, 1].min(), cells[:, 1].max()
        corners = [(r0, c0), (r0, c1), (r1, c0), (r1, c1)]
        pick, used = [], set()
        for (rr, cc) in corners:
            k = int(np.argmin(((cells - np.array([rr, cc])) ** 2).sum(1)))
            if k not in used:
                pick.append(int(idx[k])); used.add(k)
        # 贪心最大最小距离补到 4
        cur = list(used)
        while len(pick) < min(4, len(idx)):
            best, bv = None, -1
            for k in range(len(idx)):
                if k in used:
                    continue
                v = min(((cells[k] - cells[j]) ** 2).sum() for j in cur)
                if v > bv:
                    bv, best = v, k
            pick.append(int(idx[best])); used.add(best); cur.append(best)
        k4c[r] = np.array(pick[:4])
        # 贪心最大最小距离（从 top 点出发）
        pick2, cur2 = [t], [loc]
        while len(pick2) < min(4, len(idx)):
            best, bv = None, -1
            for k in range(len(idx)):
                if k in cur2:
                    continue
                v = min(((cells[k] - cells[j]) ** 2).sum() for j in cur2)
                if v > bv:
                    bv, best = v, k
            pick2.append(int(idx[best])); cur2.append(best)
        k4s[r] = np.array(pick2[:4])
    d["k2_topfar"] = k2f; d["k2_topcenter"] = k2c
    d["k4_corners"] = k4c; d["k4_spread"] = k4s
    return d


def main() -> int:
    t0 = time.time()
    act, region_pos, ns, na, rc = L.geom()
    _ = L.mass_data()
    stats = [L.accum_subject(s, act, region_pos) for s in range(ns)]
    print(f"[0] 预处理 {time.time()-t0:.0f}s", flush=True)

    # ---------------- M1/M3 累计
    bin_sum = np.zeros(len(BIN_LABEL)); bin_cnt = np.zeros(len(BIN_LABEL))
    tail_sum = np.zeros(len(BIN_LABEL)); tail_cnt = np.zeros(len(BIN_LABEL))
    d_tail, d_rest = [], []
    trans = {"tail": 0, "tail_high_delta": 0, "n_tail": 0, "n": 0, "n_high_delta": 0}
    corr_x, corr_y = [], []
    rows = {}

    for s in range(ns):
        tot = L.merge([stats[t] for t in range(ns) if t != s])
        recs = L.recs_cached(s, region_pos)
        n1 = L.top_nodes(tot, region_pos, 1)
        a1, b1 = L.fit_affine_subset(tot, region_pos, n1)
        top1 = {r: n1[r] for r in range(18)}
        Rt_by, Rh_by = static_rh(recs, n1, a1, b1)
        rows.setdefault("r1", []).append(L._score(Rt_by, Rh_by)["M4a"])
        if s % 2 == 0:                 # M2 只用偶折 ⇒ 必须同时记录偶折子集的 r1
            rows.setdefault("r1_even", []).append(L._score(Rt_by, Rh_by)["M4a"])

        for j, Rt, X in recs:
            cs_t, cs_h, ok = L.A0._cs(Rt, Rh_by[j])
            Lm = np.abs(cs_h - cs_t)
            if Lm.shape[1] == 0:
                continue
            Rt_ok = Rt[:, ok]
            Xok = X[:, ok]
            W = Lm.shape[1]
            for r, idx in enumerate(region_pos):
                idx = np.asarray(idx)
                x = Xok[idx, :]                        # (n_r, W)
                m = x.sum(0)
                live = m > 1e-9
                if not live.any():
                    continue
                cells = rc[idx].astype(float)
                cr = np.zeros(W); cc = np.zeros(W)
                wsum = np.where(live, m, 1.0)
                cr[live] = (cells[:, 0:1] * x)[:, live].sum(0) / wsum[live]
                cc[live] = (cells[:, 1:2] * x)[:, live].sum(0) / wsum[live]
                p = rc[idx[np.where(idx == n1[r][0])[0][0]]].astype(float)
                dd = np.sqrt((cr - p[0]) ** 2 + (cc - p[1]) ** 2)
                dd = dd[live]
                loss = Lm[r, live]
                if dd.size < 20:
                    continue
                bi = np.clip(np.digitize(dd, BINS) - 1, 0, len(BIN_LABEL) - 1)
                for b in range(len(BIN_LABEL)):
                    sel = bi == b
                    if sel.any():
                        bin_sum[b] += loss[sel].sum(); bin_cnt[b] += sel.sum()
                # 尾帧（该记录该区最差 10%）
                k = max(1, int(np.ceil(0.1 * loss.size)))
                thr = np.sort(loss)[-k]
                istail = loss >= thr
                for b in range(len(BIN_LABEL)):
                    sel = (bi == b) & istail
                    if sel.any():
                        tail_sum[b] += sel.sum()
                tail_cnt_all = istail.sum()
                tail_cnt[0] += 0
                d_tail.append(float(dd[istail].mean()))
                d_rest.append(float(dd[~istail].mean()))
                trans["n_tail"] += int(istail.sum()); trans["n"] += int(dd.size)
                # 过渡帧
                dm = np.abs(np.diff(Rt_ok[r], prepend=Rt_ok[r, 0]))[live]
                dmq = np.quantile(dm, 0.9)
                hi = dm >= dmq
                trans["n_high_delta"] += int(hi.sum())
                trans["tail_high_delta"] += int((hi & istail).sum())
                corr_x.append(dd); corr_y.append(loss)
        if s % 5 == 0:
            print(f"  [M1 fold {s}] {time.time()-t0:.0f}s", flush=True)

    mean_by_bin = np.where(bin_cnt > 0, bin_sum / np.maximum(bin_cnt, 1), np.nan)
    tail_share = tail_sum / max(tail_sum.sum(), 1)
    xs = np.concatenate(corr_x); ys = np.concatenate(corr_y)
    rho = float(np.corrcoef(xs, ys)[0, 1])
    print("\n[M1] 距离–损失")
    for b in range(len(BIN_LABEL)):
        print(f"  {BIN_LABEL[b]:>8}  帧占比 {100*bin_cnt[b]/bin_cnt.sum():5.1f}%  "
              f"平均损失 {mean_by_bin[b]:.4f}  尾帧占尾集 {100*tail_share[b]:5.1f}%")
    print(f"  尾帧平均距离 {np.mean(d_tail):.3f} vs 非尾帧 {np.mean(d_rest):.3f}；"
          f"逐帧相关 ρ(d,loss)={rho:.3f}")
    print(f"  尾集中高 Δmass 帧占比 {100*trans['tail_high_delta']/max(trans['n_tail'],1):.1f}%"
          f"（全体高 Δ 帧占 {100*trans['n_high_delta']/max(trans['n'],1):.1f}%）")

    # ---------------- M2 分散设计
    print("\n[M2] 几何定义的区内分散（每帧仍 18 点 ⇒ 每区 k 点需 18/k 个区）", flush=True)
    # 统一用 k=1 的全覆盖结构做"单点"参照；k=2 用 9 区；k=4 用 4 区（+2 点给最大区）
    disp = {}
    for s in range(0, ns, 2):          # 11 折子集（机制诊断，不进入主判定）
        tot = L.merge([stats[t] for t in range(ns) if t != s])
        recs = L.recs_cached(s, region_pos)
        n1 = L.top_nodes(tot, region_pos, 1)
        a1, b1 = L.fit_affine_subset(tot, region_pos, n1)
        des = spread_designs(region_pos, rc, n1)
        sub1 = {r: n1[r] for r in range(18)}
        disp.setdefault("k1_top_all18", []).append(
            L._score(*static_rh(recs, sub1, a1, b1))["M4a"])
        # k=2：选 9 个区（按 b+0.5σ 与 q90 的并集取 9）
        h, sd = L.region_stats(tot)
        sel9 = np.argsort(-(b1 + 0.5 * sd))[:9]
        for tag in ("k2_topfar", "k2_topcenter"):
            sub = {int(r): des[tag][int(r)] for r in sel9}
            a_, b_ = L.fit_affine_subset(tot, region_pos, sub)
            disp.setdefault(tag, []).append(L._score(*static_rh(recs, sub, a_, b_))["M4a"])
        # 对照：同 9 区、每区 2 个"最热"节点（= R22 的做法）
        n2 = L.top_nodes(tot, region_pos, 2)
        sub = {int(r): n2[int(r)] for r in sel9}
        a_, b_ = L.fit_affine_subset(tot, region_pos, sub)
        disp.setdefault("k2_hot", []).append(L._score(*static_rh(recs, sub, a_, b_))["M4a"])
        # k=4：选 4 个区（+2 点补给最热区）→ 4*4+2
        sel4 = np.argsort(-(b1 + 0.5 * sd))[:4]
        for tag in ("k4_corners", "k4_spread"):
            sub = {int(r): des[tag][int(r)][:4] for r in sel4}
            sub[int(sel4[0])] = np.concatenate([sub[int(sel4[0])], n2[int(sel4[0])]])
            a_, b_ = L.fit_affine_subset(tot, region_pos, sub)
            disp.setdefault(tag, []).append(L._score(*static_rh(recs, sub, a_, b_))["M4a"])
        sub = {int(r): n2[int(r)] for r in sel4}
        sub[int(sel4[0])] = np.concatenate([sub[int(sel4[0])], n2[int(sel4[0])]])
        a_, b_ = L.fit_affine_subset(tot, region_pos, sub)
        disp.setdefault("k4_hot", []).append(L._score(*static_rh(recs, sub, a_, b_))["M4a"])
        print(f"  [fold {s:2d}] " + " ".join(f"{k}={np.mean(v):.4f}" for k, v in disp.items()), flush=True)

    summ = {k: {"M4a": float(np.mean(v)), "n_folds": len(v)} for k, v in disp.items()}
    base11 = float(np.mean(rows["r1_even"]))
    for k, v in summ.items():
        dv = np.asarray(disp[k]) - np.asarray(rows["r1_even"])
        v["delta_vs_r1_same11"] = float(dv.mean())
        v["se_delta"] = float(dv.std(ddof=1) / np.sqrt(len(dv)))
        v["win_folds_vs_r1"] = int((dv < 0).sum())
        v["per_fold"] = [float(x) for x in disp[k]]
    # k=2 / k=4 内部：分散 vs 最热
    for a, b in (("k2_topfar", "k2_hot"), ("k2_topcenter", "k2_hot"),
                 ("k4_spread", "k4_hot"), ("k4_corners", "k4_hot")):
        dv = np.asarray(disp[a]) - np.asarray(disp[b])
        summ[a].setdefault("contrast", {})[b] = {
            "delta": float(dv.mean()),
            "se": float(dv.std(ddof=1) / np.sqrt(len(dv))),
            "win_folds": int((dv < 0).sum()),
        }
    for k, v in summ.items():
        print(f"  {k:16s} M4a={v['M4a']:.4f}  d={v['delta_vs_r1_same11']:+.4f} "
              f"se={v['se_delta']:.4f}  win={v['win_folds_vs_r1']}/11")

    out = {
        "label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
        "M1_distance_loss": {
            "bins": BIN_LABEL,
            "frame_share": [float(x) for x in bin_cnt / bin_cnt.sum()],
            "mean_loss_by_bin": [None if not np.isfinite(v) else float(v) for v in mean_by_bin],
            "tail_frame_share_by_bin": [float(x) for x in tail_share],
            "mean_dist_tail": float(np.mean(d_tail)),
            "mean_dist_nontail": float(np.mean(d_rest)),
            "corr_dist_loss": rho,
            "tail_high_delta_share": float(trans["tail_high_delta"] / max(trans["n_tail"], 1)),
            "all_high_delta_share": float(trans["n_high_delta"] / max(trans["n"], 1)),
        },
        "M2_spread_designs": summ,
        "r1_M4a_all22": float(np.mean(rows["r1"])),
        "r1_M4a_same_folds_11": base11,
        "note_folds": "M2_spread_designs 与 r1_M4a_same_folds_11 同为 11 个偶折（s=0,2,...,20）；"
                      "r1_M4a_all22 为 22 折，仅供与 R23B/R23C 对照，不得与 M2 直接相减",
        "runtime_s": round(time.time() - t0, 1),
    }
    Path(HERE / "R23D_MECH.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\n[done] {time.time()-t0:.0f}s -> R23D_MECH.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
