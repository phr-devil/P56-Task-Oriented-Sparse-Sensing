"""R14-C：主体自适应布局的**上界**（design-time proxy，不是性能估计）。

问题：作者要求探索"面向跨受试者接触信息恢复的尾部风险感知鲁棒布局算法"。
在做任何新臂之前，必须先回答一个更便宜、也更决定性的问题：

    **如果允许针对每个受试者单独选点，最多能好多少？**

若这个上界与"最好的固定布局"相差无几，那么任何"跨受试者鲁棒/自适应选点"算法
在本数据上都拿不到可测的收益——再精巧的算法也只是把噪声重新排列。
若上界差距大，则说明存在真实的可分配方差，鲁棒选点值得立项。

做法（全部训练侧、无测试标签、不产生任何 M4a）：
  1. 每折用**训练受试者**的合并 Gram 拟合池化解码器（与主协议同式），
     再用同一解码器算**每个训练受试者自己**的样本内残差 SSE_s；
  2. 对四种固定布局各算一遍 → 得到"固定布局下的跨受试者风险剖面"；
  3. oracle：对每个训练受试者，用**它自己的 Gram** 拟合、并用**它自己的 D-最优**选点，
     得到 SSE_s^oracle —— 这是"知道这个受试者是谁"时能达到的水平，是一个**乐观上界**；
  4. 比较两者的均值与 CVaR（最差 10%）。

明确边界：样本内 SSE 系统性低于泛化误差；oracle 同时用了受试者的布局与参数，
因此它只能读作**上界的上界**。本节不做任何"M4a 能到多少"的推断。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p_b"))
import protocol as P          # noqa: E402
import exp_core as EC         # noqa: E402

ARMS = ["region1", "freq", "freq_matched", "dopt"]


def main() -> int:
    act, region_pos, ns, na = EC.load_geom()
    G = EC.build_grams()["G_S0"]
    folds = json.loads((ROOT / "_runs" / "EXP_E1_DOPT_20261124" / "folds.json")
                       .read_text(encoding="utf-8"))

    rows = []
    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        Aug = G[train].sum(axis=0)
        rec = {"held_out": s_star}
        for arm in ARMS:
            sel = np.array(folds[s_star]["layouts"][arm])
            Wb = EC.fit_from_gram(Aug, sel, 100.0, penalize_intercept=True)
            e = np.array([EC.sse_from_gram(Wb, G[s], sel) / (EC.DIM * G[s][EC.DIM, EC.DIM])
                          for s in train])
            rec[arm] = {"mean": float(e.mean()),
                        "cvar10": P.cvar_tail(e, min_n=2),
                        "per_subject_cv": float(e.std(ddof=1) / e.mean())}
        # oracle：逐受试者自己的 D-最优 + 自己的拟合
        eo = []
        for s in train:
            d_s = EC.greedy_dopt(G[s][:EC.DIM, :EC.DIM], P.K_BUDGET)
            Wb_s = EC.fit_from_gram(G[s], d_s, 100.0, penalize_intercept=True)
            eo.append(EC.sse_from_gram(Wb_s, G[s], d_s) / (EC.DIM * G[s][EC.DIM, EC.DIM]))
        eo = np.array(eo)
        rec["oracle_subject_specific"] = {"mean": float(eo.mean()),
                                          "cvar10": P.cvar_tail(eo, min_n=2)}
        # 2x2 分解：把"换布局"与"换解码器（主体校准）"分开，否则上界无法归因
        ef = np.array([EC.sse_from_gram(
            EC.fit_from_gram(G[s], np.array(folds[s_star]["layouts"]["freq"]), 100.0),
            G[s], np.array(folds[s_star]["layouts"]["freq"]))
            / (EC.DIM * G[s][EC.DIM, EC.DIM]) for s in train])
        rec["own_decoder_fixed_freq_layout"] = {"mean": float(ef.mean()),
                                                "cvar10": P.cvar_tail(ef, min_n=2)}
        rows.append(rec)
        print(f"  fold {s_star:2d}  " + "  ".join(
            f"{a}={rec[a]['mean']:.4f}" for a in ARMS) +
            f"  oracle={rec['oracle_subject_specific']['mean']:.4f}", flush=True)

    def agg(key):
        return {k: float(np.mean([r[key][k] for r in rows])) for k in ("mean", "cvar10")}

    summary = {a: agg(a) for a in ARMS}
    summary["oracle_subject_specific"] = agg("oracle_subject_specific")
    summary["own_decoder_fixed_freq_layout"] = agg("own_decoder_fixed_freq_layout")
    best_fixed = min(ARMS, key=lambda a: summary[a]["mean"])
    summary["_headroom"] = {
        "best_fixed_arm": best_fixed,
        "gap_mean": summary["oracle_subject_specific"]["mean"] - summary[best_fixed]["mean"],
        "gap_mean_rel": (summary["oracle_subject_specific"]["mean"]
                         / summary[best_fixed]["mean"] - 1.0),
        "gap_cvar10": summary["oracle_subject_specific"]["cvar10"] - summary[best_fixed]["cvar10"],
        "gap_cvar10_rel": (summary["oracle_subject_specific"]["cvar10"]
                           / summary[best_fixed]["cvar10"] - 1.0),
        "decomp_freq": {
            "pooled_decoder_fixed_layout": summary["freq"]["mean"],
            "own_decoder_fixed_layout": summary["own_decoder_fixed_freq_layout"]["mean"],
            "own_decoder_own_layout": summary["oracle_subject_specific"]["mean"],
            "share_from_decoder": float(
                1 - summary["own_decoder_fixed_freq_layout"]["mean"] / summary["freq"]["mean"]),
            "share_from_layout": float(
                1 - summary["oracle_subject_specific"]["mean"]
                / summary["own_decoder_fixed_freq_layout"]["mean"]),
            "note": "同一 freq 布局下换成受试者自己的解码器能降多少；再换成自己的布局再降多少。",
        },
        "note": ("oracle = 每个受试者用自己的 D-最优布局 + 自己的解码器，样本内。"
                 "这是'知道测试受试者是谁'时的**乐观上界**，不是可达性能。"
                 "gap 小 ⇒ 主体自适应/鲁棒选点在本数据上没有可分配空间。"),
    }
    out = {"per_fold": rows, "summary": summary,
           "caveat": "样本内 SSE，非 M4a；只用于判断'布局自适应'的上界量级。"}
    p = ROOT / "_evidence" / "R14C_HEADROOM.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("WROTE", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
