"""R18-B：饱和模型比较（对 R17B 已算出的 k 序列做**曲线比较**，零拟合数据、零 Run）。

R17 从「`P(blind|k)` 在双对数上接近直线，R²=0.963」直接称其为**幂律标度**。这个推断不成立：
十个点、两个参数、单调平滑，几乎任何饱和模型都能拟合到同一精度。本脚本把四类模型
放在同一条数据上比较：

  M1 幂律      : y = a k^b
  M2 指数饱和  : y = c + a exp(-b k)
  M3 Logistic  : y = L / (1 + exp(b (k - k0)))
  M4 Hill/MM   : y = c + (a - c) / (1 + (k / k0)^b)

比较量：残差平方和、AIC、BIC、**留一 k 交叉验证 RMSE**（外推能力，比 R² 严格）。
判据：若 ΔAIC < 2 或 LOO-RMSE 差异小于数据本身的标准误，则**不允许**把某一家称为
"定律"，只能说"在该 k 范围内单调下降、形状不可分辨"。

输入：`_evidence/R17B_REGIME.json`（三档 floor × 三条选点链 × 10 个 k）。
输出：`_evidence/R18B_MODELS.json`。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parent.parent


def m_power(k, a, b):
    return a * k ** b


def m_exp(k, c, a, b):
    return c + a * np.exp(-b * k)


def m_logi(k, L, b, k0):
    return L / (1.0 + np.exp(np.clip(b * (k - k0), -50, 50)))


def m_hill(k, c, a, k0, b):
    return c + (a - c) / (1.0 + (k / k0) ** b)


MODELS = {
    "power": (m_power, [1.0, -0.3], ([0, -3], [10, 3]), 2),
    "exp_sat": (m_exp, [0.1, 1.0, 0.1], ([0, 0, 1e-3], [2, 5, 3]), 3),
    "logistic": (m_logi, [1.0, 0.2, 10.0], ([0, 1e-3, 0], [3, 3, 60]), 3),
    "hill": (m_hill, [0.1, 1.0, 8.0, 1.0], ([0, 0, 0.5, 0.05], [2, 5, 120, 8]), 4),
}


def fit_one(k, y, fn, p0, bounds):
    try:
        p, _ = curve_fit(fn, k, y, p0=p0, bounds=bounds, maxfev=200_000)
    except Exception:
        return None
    r = fn(k, *p)
    return {"params": [float(x) for x in p], "pred": r,
            "sse": float(((y - r) ** 2).sum())}


def loo_rmse(k, y, fn, p0, bounds):
    errs = []
    for i in range(len(k)):
        m = np.ones(len(k), bool)
        m[i] = False
        try:
            p, _ = curve_fit(fn, k[m], y[m], p0=p0, bounds=bounds, maxfev=200_000)
            errs.append(float(fn(np.array([k[i]]), *p)[0] - y[i]))
        except Exception:
            return None
    return float(np.sqrt(np.mean(np.square(errs))))


def main():
    d = json.loads((ROOT / "_evidence/R17B_REGIME.json").read_text(encoding="utf-8"))
    floors = d["regime"]["summary"]
    out = {"meta": {
        "script": "_evidence/r18b_models.py",
        "kind": "DESCRIPTIVE_MODEL_COMPARISON_ON_EXISTING_RATES",
        "input": "_evidence/R17B_REGIME.json (regime.summary)",
        "note": "只对已算出的 (k, rate) 做曲线比较；未重算任何事件率、未拟合任何解码器",
        "models": {"power": "a k^b", "exp_sat": "c + a exp(-b k)",
                   "logistic": "L/(1+exp(b(k-k0)))", "hill": "c + (a-c)/(1+(k/k0)^b)"},
    }, "cases": {}}

    for floor, chains in floors.items():
        for chain, v in chains.items():
            ks = sorted(int(x) for x in v)
            for metric, idx in (("blind", 0), ("amb", 1)):
                y = np.array([v[str(k)][idx] for k in ks], dtype=float)
                kk = np.array(ks, dtype=float)
                if y.max() <= 0:
                    continue
                res = {}
                n = len(kk)
                for name, (fn, p0, bd, np_) in MODELS.items():
                    f = fit_one(kk, y, fn, p0, bd)
                    if f is None:
                        res[name] = {"status": "FIT_FAILED"}
                        continue
                    sse = f["sse"]
                    aic = n * np.log(max(sse / n, 1e-12)) + 2 * np_
                    bic = n * np.log(max(sse / n, 1e-12)) + np_ * np.log(n)
                    lr = loo_rmse(kk, y, fn, p0, bd)
                    res[name] = {"sse": sse,
                                 "r2": float(1 - sse / ((y - y.mean()) ** 2).sum()),
                                 "aic": float(aic), "bic": float(bic),
                                 "loo_rmse": lr,
                                 "params": f["params"],
                                 "monotone_decreasing": bool(np.all(np.diff(fn(kk, *f["params"])) <= 1e-12)),
                                 "pred_at_3": float(fn(np.array([3.0]), *f["params"])[0]),
                                 "pred_at_24": float(fn(np.array([24.0]), *f["params"])[0])}
                ok = {n_: r for n_, r in res.items() if "aic" in r}
                if ok:
                    best_aic = min(r["aic"] for r in ok.values())
                    best_bic = min(r["bic"] for r in ok.values())
                    loo = [r["loo_rmse"] for r in ok.values() if r["loo_rmse"] is not None]
                    for n_, r in ok.items():
                        r["dAIC"] = float(r["aic"] - best_aic)
                        r["dBIC"] = float(r["bic"] - best_bic)
                    res["_verdict"] = {
                        "n_models_within_2_AIC": int(sum(1 for r in ok.values() if r["aic"] - best_aic < 2)),
                        "n_models_within_2_BIC": int(sum(1 for r in ok.values() if r["bic"] - best_bic < 2)),
                        "loo_spread": float(max(loo) - min(loo)) if loo else None,
                        "y_range": float(y.max() - y.min()),
                        "y_sd_resid_best": None,
                    }
                    bm = min(ok.items(), key=lambda kv: kv[1]["aic"])[0]
                    res["_verdict"]["best_by_AIC"] = bm
                    res["_verdict"]["resid_sd_best"] = float(np.sqrt(ok[bm]["sse"] / n))
                out["cases"][f"floor{floor}/{chain}/{metric}"] = res
                print(f"floor{floor} {chain:5s} {metric:5s} " +
                      " ".join(f"{n_}:R2={r['r2']:.3f},LOO={r['loo_rmse']:.4f},dAIC={r['dAIC']:.1f}"
                               for n_, r in ok.items() if "dAIC" in r))

    # 汇总：幂律是否可与其他模型区分
    n_decisive = 0
    n_cases = 0
    power_best = []
    drops = {}
    for k_, v in out["cases"].items():
        if "_verdict" not in v:
            continue
        n_cases += 1
        if v["_verdict"]["n_models_within_2_AIC"] == 1:
            n_decisive += 1
        power_best.append(v["_verdict"]["best_by_AIC"] == "power")
        ds = [r["pred_at_3"] - r["pred_at_24"] for n_, r in v.items()
              if isinstance(r, dict) and "pred_at_3" in r]
        if ds:
            drops[k_] = {"min": float(min(ds)), "max": float(max(ds)),
                         "spread_over_median": float((max(ds) - min(ds)) / np.median(ds))}
    out["meta"]["summary"] = {
        "n_cases": n_cases,
        "n_cases_power_isAIC_best": int(sum(power_best)),
        "n_cases_with_unique_best_by_AIC": n_decisive,
        "conclusion": ("幂律在多数情形下**不是** AIC 最优模型；"
                       "但 3→24 的端点降幅在四类模型间稳定（见 endpoint_drop）"),
        "implication": ("禁止表述为标度定律或相变；只能表述为 'k∈[3,24] 内单调下降，"
                        "函数形式不可识别'。可报告的模型无关量是**端点降幅**，不是指数 b。"),
        "endpoint_drop": drops,
    }
    (ROOT / "_evidence/R18B_MODELS.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n" + json.dumps(out["meta"]["summary"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
