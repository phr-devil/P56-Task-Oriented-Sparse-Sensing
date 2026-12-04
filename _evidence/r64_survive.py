# -*- coding: utf-8 -*-
"""R64 | 既有机制结论能否穿过复现噪声地板

对每个变体的五折结果，与**同批次**基线逐折配对，报告：
  逐折 Δ% 的均值、跨折 sd、最小/最大、同号折数、以及 |均值|/噪声sd 的比值。
噪声 sd 取 R64 实测的"同配置两次运行"逐折 sd（`NOISE_R64.json`）。

判据：|均值| 显著大于噪声 sd 且**同号 5/5** 才可称为机制效应；
只有 3-4/5 同号且 |均值| < 1.5×噪声 的，只能记为"未分辨"。

用法：
  python r64_survive.py --base "JAPI3_m_f*s0.json" --variants "gchain_o=JAPI3_go_f*.json,nochain=JAPI3_nc_f*.json" \
      --noise NOISE_R64.json --out SURVIVE_R64.json
"""
import argparse
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "r62_out")
KS = [1, 2, 4, 10, 20, 36, 72]


def load(pattern):
    out = {}
    files = []
    for p in pattern.replace(",", "|").split("|"):
        files.extend(sorted(glob.glob(os.path.join(DEST, p))))
    for f in files:
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        fold = int(d.get("fold", -1))
        if fold < 0:
            continue
        out[fold] = {k: float(d["budgets"]["k%d" % k]["err"])
                     for k in KS if "k%d" % k in d["budgets"]}
    return out


def judge(mean, sd, n_same, n, noise):
    if sd <= 1e-9:
        return "无法判定"
    ratio = abs(mean) / max(noise, 1e-9)
    if n_same == n and ratio >= 2.0:
        return "成立（5/5 同号，>2×噪声）"
    if n_same == n and ratio >= 1.0:
        return "弱成立（5/5 同号，1–2×噪声）"
    if ratio >= 2.0:
        return "方向一致但折间不稳（%d/%d）" % (n_same, n)
    return "未分辨（<1×噪声）"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="JAPI3_m_f*s0.json")
    ap.add_argument("--variants", required=True,
                    help="name=pattern,... 例如 gchain_o=JAPI3_go_f*.json")
    ap.add_argument("--noise", default="NOISE_R64.json")
    ap.add_argument("--out", default="SURVIVE_R64.json")
    a = ap.parse_args()

    B = load(a.base)
    nz = {}
    try:
        nzj = json.load(open(os.path.join(DEST, a.noise), encoding="utf-8"))
        for k, v in nzj["reproducibility"]["budget"].items():
            nz[int(k[1:])] = float(v["rel_sd"])
    except Exception:
        nz = {k: 2.0 for k in KS}

    res = {"base": a.base, "noise_sd_pct": nz, "variants": {}}
    for spec in a.variants.split(","):
        if "=" not in spec:
            continue
        name, pat = spec.split("=", 1)
        V = load(pat)
        folds = sorted(set(B) & set(V))
        if not folds:
            print("[%s] 无重叠折" % name)
            continue
        rows = {}
        print("\n[%s]  folds=%s" % (name, folds))
        print("  k      Δ%%均值   折间sd   区间            同号   |Δ|/噪声  判定")
        for k in KS:
            ds = [V[f][k] / B[f][k] - 1 for f in folds]
            if not ds:
                continue
            ds = np.array(ds) * 100
            m, sd = float(ds.mean()), float(ds.std(ddof=1)) if len(ds) > 1 else 0.0
            neg = int((ds < 0).sum())
            same = max(neg, len(ds) - neg)
            nzs = nz.get(k, 2.0)
            rows["k%d" % k] = {"mean_pct": m, "sd_pct": sd,
                               "min_pct": float(ds.min()), "max_pct": float(ds.max()),
                               "n_neg": neg, "n": len(ds), "noise_sd_pct": nzs,
                               "ratio": abs(m) / max(nzs, 1e-9),
                               "verdict": judge(m, sd, same, len(ds), nzs)}
            r = rows["k%d" % k]
            print("  %-4d %+7.2f%%  %5.2f%%  [%+6.2f,%+6.2f]   %d/%d   %4.1f   %s"
                  % (k, m, sd, r["min_pct"], r["max_pct"], same, len(ds),
                     r["ratio"], r["verdict"]))
        res["variants"][name] = {"pattern": pat, "folds": folds, "budget": rows}

    with open(os.path.join(DEST, a.out), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()
