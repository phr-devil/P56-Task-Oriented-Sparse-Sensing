"""R59 · 后验分散度 -> 任务风险的逐帧可预测律

数据来源：_evidence/r56_out/PAGG_stats_f0.npz（折 0，K=16，2835 帧，4 个读出预算）
  spread    = K 个样本两两距离的均值 / DIAG   (无量纲)
  mean_err  = K 个样本到真值的平均误差 / DIAG
  best_err  = 16 个样本里最好的那个误差 / DIAG

要检验的命题（逐帧，而非聚合）：
  P1  e^2(f) = a + c * spread^2(f)     误差平方对后验分散度线性
      - c 应符合"后验各向同性"预言 1/(2K) = 0.03125
      - a 为逐帧偏差地板，若不显著异于 0 则说明该预算下无系统性残差
  P2  相对采样惩罚 g = (mean_err - best_err)/mean_err 与 spread/best_err 成正比
      （log-log 斜率 ≈ 1）=> "多采样能挽回的比例"由 后验分散/当前偏差 之比决定
  P3  用 5%/14%/28% 拟合的 P2 律外推预测 50% 的 g 与 e^2

措辞约束：以下均为经验标度关系，不称"固有信息损失"，不称"理论极限"。
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "_evidence", "r56_out", "PAGG_stats_f0.npz")
OUT = os.path.join(ROOT, "_evidence", "r59_out")
os.makedirs(OUT, exist_ok=True)

BUDGETS = ["0.05", "0.14", "0.28", "0.5"]
K = 16


def fit_lin(x, y):
    A = np.stack([np.ones_like(x), x], 1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    yh = A @ coef
    ss = 1.0 - ((y - yh) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-30)
    return float(coef[0]), float(coef[1]), float(ss)


def main():
    z = np.load(SRC)
    res = {}
    print(f"{'budget':>7} {'mean_err':>9} {'best_err':>9} {'spread':>8} "
          f"{'a':>9} {'c':>8} {'R2':>6} {'c/(1/2K)':>9}")
    for b in BUDGETS:
        se = z[f"b{b}_spread"].astype(np.float64)
        me = z[f"b{b}_mean_err"].astype(np.float64)
        be = z[f"b{b}_best_err"].astype(np.float64)
        a, c, r2 = fit_lin(se ** 2, me ** 2)
        res[b] = {"mean_err": float(me.mean()), "best_err": float(be.mean()),
                  "spread": float(se.mean()),
                  "a": a, "c": c, "r2": r2,
                  "c_over_iso": c / (1.0 / (2 * K))}
        print(f"{b:>7} {me.mean():9.5f} {be.mean():9.5f} {se.mean():8.5f} "
              f"{a:9.6f} {c:8.5f} {r2:6.3f} {c/(1/(2*K)):9.3f}")

    # P2：相对采样惩罚 vs 后验分散/偏差
    print("\nP2  相对采样惩罚 g=(mean-best)/mean  对  spread/best_err")
    print(f"{'budget':>7} {'g_mean':>9} {'slope':>8} {'R2':>6} {'loglog_slope':>13}")
    gp = {}
    for b in BUDGETS:
        se = z[f"b{b}_spread"].astype(np.float64)
        me = z[f"b{b}_mean_err"].astype(np.float64)
        be = z[f"b{b}_best_err"].astype(np.float64)
        g = (me - be) / np.maximum(me, 1e-12)
        r = se / np.maximum(be, 1e-12)
        _, sl, r2 = fit_lin(r, g)
        ok = (g > 1e-6) & (r > 1e-6)
        _, lsl, lr2 = fit_lin(np.log(r[ok]), np.log(g[ok]))
        gp[b] = {"g": float(g.mean()), "ratio": float(r.mean()),
                 "slope": sl, "r2": r2, "loglog_slope": lsl, "loglog_r2": lr2}
        print(f"{b:>7} {g.mean():9.5f} {sl:8.4f} {r2:6.3f} {lsl:13.3f} (R2 {lr2:.3f})")

    # P3：用 5/14/28 的 g~spread/best 关系（截距+斜率）外推 50%
    xs = np.concatenate([z[f"b{b}_spread"] / np.maximum(z[f"b{b}_best_err"], 1e-12)
                         for b in BUDGETS[:3]])
    ys = np.concatenate([(z[f"b{b}_mean_err"] - z[f"b{b}_best_err"])
                         / np.maximum(z[f"b{b}_mean_err"], 1e-12) for b in BUDGETS[:3]])
    a3, c3, r23 = fit_lin(xs, ys)
    x50 = z["b0.5_spread"] / np.maximum(z["b0.5_best_err"], 1e-12)
    y50 = (z["b0.5_mean_err"] - z["b0.5_best_err"]) / np.maximum(z["b0.5_mean_err"], 1e-12)
    g_pred = a3 + c3 * x50
    mae = float(np.abs(g_pred - y50).mean())
    rel = mae / float(y50.mean())
    print(f"\nP3  外推 50%: g_true {y50.mean():.5f}  g_pred {g_pred.mean():.5f}  "
          f"逐帧MAE {mae:.5f} (相对 {rel*100:.1f}%)")
    # 由 g 反推 mean_err = best_err/(1-g)
    me_pred = z["b0.5_best_err"] / np.maximum(1.0 - g_pred, 1e-6)
    me_true = z["b0.5_mean_err"]
    rel2 = float(np.abs(me_pred - me_true).mean() / me_true.mean())
    print(f"     反推 mean_err: true {me_true.mean():.5f}  pred {me_pred.mean():.5f}  "
          f"逐帧相对误差 {rel2*100:.1f}%")
    res["extrap_50"] = {"g_true": float(y50.mean()), "g_pred": float(g_pred.mean()),
                        "g_mae": mae, "g_rel": rel,
                        "mean_err_true": float(me_true.mean()),
                        "mean_err_pred": float(me_pred.mean()),
                        "mean_err_rel": rel2,
                        "fit": {"a": a3, "c": c3, "r2": r23}}

    # 判读：a 是否显著
    print("\n判读")
    for b in BUDGETS:
        r = res[b]
        sgn = "偏差主导" if r["a"] > 0.25 * r["mean_err"] ** 2 else "方差主导"
        print(f"  {b}: a={r['a']:.6f} vs mean^2={r['mean_err']**2:.6f} "
              f"-> a 占 {100*r['a']/r['mean_err']**2:5.1f}%  ({sgn}); "
              f"c/(1/2K)={r['c_over_iso']:.2f}")

    json.dump(res, open(os.path.join(OUT, "CALIB_f0.json"), "w"),
              ensure_ascii=False, indent=1)
    print(f"\n-> {os.path.join(OUT, 'CALIB_f0.json')}")


if __name__ == "__main__":
    main()
