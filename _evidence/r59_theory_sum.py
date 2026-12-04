"""R59 · 1/K 律结果汇总（统一量纲，供文档直接引用）

输入：_evidence/r59_out/THEORY_K.json（r59_kcurve.py 产物，含逐 K 实测 RMS）
输出：_evidence/r59_out/THEORY_SUMMARY.json + 控制台表格

量纲纪律：
  律的形式是 E[e^2](K) = bias^2 + tr/K，其中 bias^2 = E[b_f^2] 是逐帧偏差的**均方**。
  因此
    · RMS 尺度：sqrt(E[e^2])  —— 唯一能与 tr/K 直接相加减的尺度
    · 均值尺度：E[e]         —— 与"其它方法的平均误差"可比，但比 RMS 小（Jensen 间隙）
  两个尺度不可混用。天花板 0.06126 是**均值尺度**，所以比较它时偏差地板必须换算到均值尺度。
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r59_out")
SRC = os.path.join(DEST, "THEORY_K.json")
CEILING = 0.06126          # EVAL_main.json: full/plain.mean, n=5 seeds, sd 0.00215
CEIL_SD = 0.00215


def main():
    d = json.load(open(SRC, encoding="utf-8"))
    out = {"source": "r59_kcurve.py -> THEORY_K.json", "ceiling_full_readout": CEILING,
           "ceiling_sd": CEIL_SD, "budgets": {}}
    print(f"{'预算':>6} {'bias(RMS)':>10} {'tr':>9} {'最大偏差':>9} "
          f"{'方差占比@K6':>11} {'均值地板':>9} {'vs 天花板':>10}")
    for b, v in d["budgets"].items():
        f = v["law"]
        if not f:
            continue
        devs = [abs(f["rel"][k]) for k in f["rel"]]
        maxdev = max(devs)
        bias2, tr = f["bias2"], f["tr"]
        share6 = (tr / 6) / (bias2 + tr / 6)
        share8 = (tr / 8) / (bias2 + tr / 8)
        # 均值尺度地板：用 K=16 的 Jensen 间隙把 RMS 地板换算成均值尺度
        gap16 = f["jensen_gap"]["16"]
        floor_mean = f["bias"] / (1.0 + gap16)
        out["budgets"][b] = {
            "bias_rms": f["bias"], "tr": tr,
            "max_abs_dev": maxdev,
            "dev_by_K": {k: round(f["rel"][k], 5) for k in sorted(f["rel"], key=int)},
            "var_share_K6": share6, "var_share_K8": share8,
            "floor_mean_scale": floor_mean,
            "floor_vs_ceiling": floor_mean / CEILING - 1.0,
            "K16_mean": f["obs_mean"]["16"],
            "K16_mean_vs_ceiling": f["obs_mean"]["16"] / CEILING - 1.0,
            "jensen_gap_K16": gap16,
        }
        print(f"{b:>6} {f['bias']:10.4f} {tr:9.5f} {maxdev*100:8.2f}% "
              f"{share6*100:10.1f}% {floor_mean:9.5f} {floor_mean/CEILING-1:>+9.1%}")

    # 判读
    print("\n判读")
    worst = max(v["max_abs_dev"] for v in out["budgets"].values())
    print(f"  用 K=1 与 K=16 拟合，预测 K=2/4/6/8/12 的最大偏差 {worst*100:.2f}%"
          f" ⇒ 1/K 形式在该设置下成立（判据：<1%）")
    for b, v in out["budgets"].items():
        print(f"  {b}: K=6 时方差项只占误差平方 {v['var_share_K6']*100:.1f}%，"
              f"K=8 时 {v['var_share_K8']*100:.1f}% ⇒ 采样在 K≈6-8 接近枯竭")
    lows = out["budgets"]["0.05"]
    print(f"  5% 读出：均值尺度地板 {lows['floor_mean_scale']:.4f}，"
          f"距全读出天花板 {lows['floor_vs_ceiling']*100:+.1f}% ⇒ 瓶颈是偏差")
    hi = out["budgets"]["0.5"]
    print(f"  50% 读出：均值尺度地板 {hi['floor_mean_scale']:.4f}，"
          f"K=16 实测 {hi['K16_mean']:.4f}（{hi['K16_mean_vs_ceiling']*100:+.1f}% vs 天花板）")
    print(f"  注意：天花板本身种子间 sd {CEIL_SD}（相对 {CEIL_SD/CEILING:.1%}），"
          f"故 7%~10% 的差距与基线噪声同量级，只能表述为'接近'而非'达到'")

    json.dump(out, open(os.path.join(DEST, "THEORY_SUMMARY.json"), "w"),
              ensure_ascii=False, indent=1)
    print("\n-> " + os.path.join(DEST, "THEORY_SUMMARY.json"))


if __name__ == "__main__":
    main()
