"""R20：跨库检验两条候选规律（只读）。

**规律 A（延迟律）**：`M4a(τ) − M4a(0) ≈ (1 − ρ_y(τ)) · Δ∞`

`ρ_y(τ)` 是 18 区质量向量的逐区自相关（记录等权），`Δ∞` 是完全去相关输入的代价。
若成立，则**时延对恢复风险的影响完全由目标自相关决定**，与传感器型号、几何、模型无关，
于是"时延预算"可由被测对象的自相关时间直接读出。

**规律 B（集中度调节）**：热度贪婪选点相对空间均衡/随机的优势，应随压力场的
**空间集中度**上升。用逆 Simpson 有效区数 `1/Σp_r²`（p_r = 平均区质量份额）度量：
D1 的压力集中在少数区（有效区数小），STAG 的 32×32 平垫压力弥散（有效区数大）。

**必须声明**：`M4a` 绝对值不可跨库比较（区数、单元数、CVaR 分位单元不同）。
可比较的是**形状**：斜率、R²、残差量级、以及 Δ∞ 的量级比例。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "p_b"))
sys.path.insert(0, str(HERE))
import exp_core as EC          # noqa: E402
import protocol as P           # noqa: E402


def load_d1_L():
    d = json.load(open(HERE / "R20A_S4.json", encoding="utf-8"))
    t = d["table"]; ac = d["autocorr"]
    pts = []
    for lab in ac:
        k = f"B3test|region1|{lab}"
        if k in t and np.isfinite(t[k]["mean"]):
            pts.append((lab, ac[lab]["rho_y"], t[k]["mean"]))
    return sorted(pts, key=lambda z: -abs(z[1]) if z[0] == "L0" else -z[2])


def fit_law(pts):
    """单参数拟合 Δ∞：M4a(τ) = M4a(0) + (1−ρ)·Δ∞。pts = [(label, rho, m4a), ...]"""
    p = np.array([[z[1], z[2]] if len(z) > 2 else z for z in pts], float)
    base = float(p[np.argmax(p[:, 0] > 0.999), 1]) if (p[:, 0] > 0.999).any() else float(p[0, 1])
    x = 1.0 - p[:, 0]
    y = p[:, 1] - base
    d_inf = float((x @ y) / max(x @ x, 1e-12))
    pred = base + d_inf * x
    ss_res = float(((p[:, 1] - pred) ** 2).sum())
    ss_tot = float(((p[:, 1] - p[:, 1].mean()) ** 2).sum())
    return {"delta_inf": d_inf, "base": float(base),
            "r2": 1.0 - ss_res / max(ss_tot, 1e-30),
            "max_abs_resid": float(np.abs(p[:, 1] - pred).max()),
            "max_rel_resid": float((np.abs(p[:, 1] - pred) / np.maximum(np.abs(p[:, 1]), 1e-12)).max()),
            "n": len(pts),
            "pairs": [{"rho": float(a), "m4a": float(b), "pred": float(c)}
                      for a, b, c in zip(p[:, 0], p[:, 1], pred)]}


def conc_from_records(records, reg_idx):
    acc = None
    for _g, _r, X in records:
        tot = np.zeros(len(reg_idx))
        for r, idx in enumerate(reg_idx):
            if len(idx):
                tot[r] = X[idx, :].sum()
        if tot.sum() > 0:
            p = tot / tot.sum()
            acc = p if acc is None else acc + p
    p = acc / acc.sum()
    q = np.sort(p)[::-1]
    return {"eff_regions_invsimpson": float(1.0 / (p ** 2).sum()),
            "top3_share": float(q[:3].sum()),
            "max_share": float(q[0]), "n_regions": int(len(p))}


def concentration():
    """D1 的区质量集中度（逆 Simpson 有效区数）。"""
    act, region_pos, ns, na = EC.load_geom()
    acc = np.zeros(18); n = 0
    for s in range(ns):
        for j, xa, _ in EC.iter_subject(s, act):
            Rt = P.region_mass(xa, region_pos)
            tot = Rt.sum(axis=1)
            if tot.sum() > 0:
                acc += tot / tot.sum(); n += 1
    p = acc / max(n, 1)
    return {"n_records": n, "eff_regions_invsimpson": float(1.0 / (p ** 2).sum()),
            "top3_share": float(np.sort(p)[-3:].sum()),
            "share": p.round(4).tolist()}


def main() -> int:
    out = {"label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24"}
    print("[law A] D1…", flush=True)
    pts = load_d1_L()
    out["D1"] = {"points": pts, "fit": fit_law(pts)}

    for name, f in (("STAG", "R20F_STAG.json"), ("EgoTactile", "R20E_EGOTACTILE.json")):
        p = HERE / f
        if not p.exists():
            continue
        d = json.load(open(p, encoding="utf-8"))
        pp = [(lab, d["autocorr"][lab], d["lag"][lab]["B3"]) for lab in d["lag"]]
        pp.sort(key=lambda z: -z[0].count("L0") if z[0] == "L0" else -z[1])
        out[name] = {"points": pp, "fit": fit_law(pp),
                     "channels": d["channels"], "n_regions": d["n_regions"],
                     "fps": d["fps"], "groups": d["groups"]}

    print("[law B] D1 集中度…", flush=True)
    out["D1_concentration"] = concentration()
    for name, f in (("STAG", "R20F_STAG.json"), ("EgoTactile", "R20E_EGOTACTILE.json")):
        p = HERE / f
        if p.exists():
            d = json.load(open(p, encoding="utf-8"))
            ks = sorted({int(k.split("|")[1]) for k in d["k"]})
            out.setdefault(name, {})["budget"] = {
                str(k): {r: d["k"][f"{r}|{k}"]["M4a"] for r in ("hot", "reg", "rand")}
                for k in ks if f"hot|{k}" in d["k"]}

    # 三库集中度（用于规律 B）
    try:
        import r20_newdb as ND
        recs, ri = ND.load_egotactile()
        out["EgoTactile"]["concentration"] = conc_from_records(recs, ri)
        del recs
        recs, ri, _nv = ND.load_stag()
        out["STAG"]["concentration"] = conc_from_records(recs, ri)
        del recs
    except Exception as e:
        out["concentration_error"] = str(e)

    (HERE / "R20H_LAW.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    for name in ("D1", "STAG", "EgoTactile"):
        if name in out and "fit" in out[name]:
            f = out[name]["fit"]
            print(f"[{name}] Δ∞={f['delta_inf']:+.4f} base={f['base']:.4f} "
                  f"R²={f['r2']:.5f} max|res|={f['max_abs_resid']:.4f} "
                  f"maxrel={f['max_rel_resid']:.3%} n={f['n']}")
    print("[D1 conc]", {k: v for k, v in out["D1_concentration"].items() if k != "share"})
    for nm in ("STAG", "EgoTactile"):
        c = out.get(nm, {}).get("concentration")
        if c:
            print(f"[{nm} conc]", c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
