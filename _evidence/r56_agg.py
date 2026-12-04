# -*- coding: utf-8 -*-
"""R55C | 汇总：预算曲线 / 三分分解 / 生成补全 / 概率姿态流 / BedPress / 探测"""
import glob
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r56_out")


def rd(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def ms(v):
    v = np.array(v, float)
    return round(float(v.mean()), 5), (round(float(v.std(ddof=1)), 5) if len(v) > 1 else 0.0)


def main():
    A = {}

    # ---- 1) 预算曲线（center 策略，各架构）
    cur = {}
    for arch in ("plain", "mask", "mix", "distill", "phys"):
        fs = sorted(glob.glob(os.path.join(OUT, "T_%s_f*.json" % arch)))
        if not fs:
            continue
        rows = {}
        for p in fs:
            d = rd(p)
            if not d:
                continue
            rows.setdefault("1.00", []).append(d["full_input"]["normerr"])
            for k, v in d.get("budget", {}).items():
                rows.setdefault(k, []).append(v["normerr"])
        cur[arch] = {k: {"mean": ms(v)[0], "sd": ms(v)[1], "n": len(v), "vals": v}
                     for k, v in sorted(rows.items())}
    A["budget_curve"] = cur

    # ---- 2) 全策略网格（main 为 mask，mix 另存，合并）
    ev = rd(os.path.join(OUT, "EVAL_main.json"))
    A["grid"] = ev["grid"] if ev else {}
    evm = rd(os.path.join(OUT, "EVAL_mix.json"))
    if evm:
        A["grid"].update(evm.get("grid", {}))
        A["full_ref_mix_eval"] = evm.get("full", {}).get("mix")
    A["full_ref"] = ev["full"] if ev else {}
    A["decomp"] = ev["decomp"] if ev else {}
    # 全读出参照改用**训练时留出评估**（T_*.json），避免评测阶段检查点被覆盖造成的污染
    clean = {}
    for arch in ("plain", "mask", "mix", "distill", "phys"):
        vs = [rd(p)["full_input"]["normerr"]
              for p in sorted(glob.glob(os.path.join(OUT, "T_%s_f*.json" % arch))) if rd(p)]
        if vs:
            clean[arch] = {"mean": ms(vs)[0], "sd": ms(vs)[1], "vals": vs, "n": len(vs)}
    A["full_ref_clean"] = clean
    # 用干净参照重算三分分解（grid 仍是 EVAL 的评测值；mask 折 0 已在 mask_f0c 重训后重评）
    if "plain" in clean and "mask" in clean and A["grid"]:
        Rf_i, Rf_m = clean["plain"]["mean"], clean["mask"]["mean"]
        dec = {}
        for b in ("0.05", "0.14", "0.28", "0.50"):
            orc = A["grid"].get("mask|%s|oracle" % b)
            dep = A["grid"].get("mask|%s|center" % b)
            if not orc or not dep:
                continue
            tot = dep["mean"] - Rf_i
            dec[b] = {"R_full_indep": Rf_i, "R_full_mask": Rf_m,
                      "R_oracle": orc["mean"], "R_deploy": dep["mean"],
                      "rho_representation": round(Rf_m - Rf_i, 5),
                      "iota_information": round(orc["mean"] - Rf_m, 5),
                      "alpha_allocation": round(dep["mean"] - orc["mean"], 5),
                      "total": round(tot, 5)}
            for nm, val in (("share_rho", Rf_m - Rf_i), ("share_iota", orc["mean"] - Rf_m),
                            ("share_alpha", dep["mean"] - orc["mean"])):
                dec[b][nm] = round(val / tot, 3)
        A["decomp_clean"] = dec

    # ---- 3) 生成补全
    gen = {}
    for mode, pat in (("flow", "G_flow_f*.json"), ("pt", "G_pt_f*.json"),
                      ("pt4000", "G_pt4000_f*.json")):
        acc = {}
        for p in sorted(glob.glob(os.path.join(OUT, pat))):
            d = rd(p)
            if not d:
                continue
            for k, v in d.get("runs", {}).items():
                acc.setdefault(k, []).append(v)
        if not acc:
            continue
        gen[mode] = {}
        for k, vs in sorted(acc.items()):
            gen[mode][k] = {
                "normerr": ms([v["normerr"] for v in vs]),
                "hidden_l1": ms([v["hidden_l1"] for v in vs]),
                "hidden_mse": ms([v["hidden_mse"] for v in vs]),
                "uncert_corr": ms([v["uncert_corr"] for v in vs]),
                "n": len(vs)}
    A["generative"] = gen

    # ---- 4) 概率姿态流
    pf = {}
    fs = sorted(glob.glob(os.path.join(OUT, "PF_f*.json")))
    acc = {}
    for p in fs:
        d = rd(p)
        if not d:
            continue
        for b, row in d["budget"].items():
            for pol, v in row.items():
                acc.setdefault("%s|%s" % (b, pol), []).append(v)
    for k, vs in sorted(acc.items()):
        pf[k] = {"nll_all": ms([v["nll_all"] for v in vs]),
                 "nll_fullvis": ms([v["nll_fullvis"] for v in vs]),
                 "normerr": ms([v["normerr"] for v in vs]),
                 "uncert_corr": ms([v["uncert_corr"] for v in vs]),
                 "n": len(vs)}
    A["pose_flow"] = pf

    # ---- 5) BedPress
    bed = {}
    for sp in ("loso", "lomo", "joint"):
        d = rd(os.path.join(OUT, "B_%s.json" % sp))
        if d:
            bed[sp] = {k: v for k, v in d.items() if k != "splits"}
            bed[sp]["splits"] = {k: v["normerr"] for k, v in d["splits"].items()}
    A["bedpress"] = bed
    A["bedpress_inv"] = rd(os.path.join(OUT, "B_INV.json"))
    A["bedpress_3d"] = {k: rd(os.path.join(OUT, "B3D_%s.json" % k)) for k in ("loso", "lomo", "joint")}
    A["bedpress_ridge"] = rd(os.path.join(OUT, "B_RIDGE.json"))
    A["bedpress_shift"] = rd(os.path.join(OUT, "B_SHIFT.json"))

    # ---- 6) 探测
    A["probe"] = rd(os.path.join(OUT, "PROBE.json"))
    A["probe_info"] = rd(os.path.join(OUT, "RANK.json"))
    A["knn"] = rd(os.path.join(OUT, "KNN.json"))
    # ---- 7) 神谕掩码泄漏（指示通道单独度量 + 模型能否兑现）
    A["oracle_leak"] = rd(os.path.join(OUT, "LEAK.json"))
    # ---- 8) 分母效度 / 容量归因（每次调用只跑一部分折，故按折文件汇总）
    cap = {}
    for nm in ("plain_w15", "plain_ep48", "mask_w15"):
        folds = {}
        for p in sorted(glob.glob(os.path.join(OUT, "CAP_%s_f*.json" % nm))):
            d = rd(p)
            if d:
                folds.update(d.get("folds", {}))
        if folds:
            cap[nm] = {"folds": folds,
                       "mean_full": ms([v["full"]["err"] for v in folds.values()])[0]}
    A["capacity"] = cap

    with open(os.path.join(OUT, "R55C_AGG.json"), "w", encoding="utf-8") as f:
        json.dump(A, f, ensure_ascii=False, indent=1)

    # ---- 打印
    print("\n== 预算曲线（center 掩码，折叠均值）==")
    for arch, rows in cur.items():
        print(" %-8s " % arch + "  ".join("%s:%.4f" % (k, v["mean"]) for k, v in rows.items()))
    print("\n== 全读出参照 ==")
    for k, v in A.get("full_ref_clean", A["full_ref"]).items():
        print(" %-8s %.5f +- %.5f  n=%d  %s" % (k, v["mean"], v["sd"], v["n"],
                                                [round(x, 5) for x in v["vals"]]))
    if A.get("decomp_clean"):
        print("\n== 三分分解（干净参照）==")
        print(" b     rho      iota     alpha    total    share(%)")
        for b, d in sorted(A["decomp_clean"].items()):
            print(" %-5s %.5f  %.5f  %.5f  %.5f  %.0f/%.0f/%.0f" % (
                b, d["rho_representation"], d["iota_information"], d["alpha_allocation"],
                d["total"], 100 * d["share_rho"], 100 * d["share_iota"], 100 * d["share_alpha"]))
    if gen:
        print("\n== 生成补全（教师=独立全读出）==")
        for mode, rows in gen.items():
            for k, v in rows.items():
                print(" %-5s %-10s err %.5f +- %.5f  hiddenL1 %.4f  corr %.3f" % (
                    mode, k, v["normerr"][0], v["normerr"][1], v["hidden_l1"][0], v["uncert_corr"][0]))
    if pf:
        print("\n== 概率姿态流（NLL / 误差 / 校准）==")
        for k, v in pf.items():
            print(" %-14s nll %.4f (fullvis %.4f) err %.5f corr %.3f" % (
                k, v["nll_all"][0], v["nll_fullvis"][0], v["normerr"][0], v["uncert_corr"][0]))
    if bed:
        print("\n== BedPress ==")
        for sp, d in bed.items():
            print(" %-6s mean %.5f +- %.5f  best %.5f worst %.5f  %s" % (
                sp, d["mean"], d["sd"], d["best"], d["worst"], d["splits"]))
    bi = A.get("bedpress_inv")
    if bi:
        print("\n== BedPress 支撑面不变性（24 关节测地角 deg）==")
        print(" 方差分解:", bi["var_decomp"])
        for k, v in bi["splits"].items():
            print(" %-12s geo %6.2f +- %5.2f  const %5.2f  rel %+.1f%%" % (
                k, v["geo"], v["geo_sd"], v["const"], 100 * (v["geo"] / v["const"] - 1)))
    pi = A.get("probe_info")
    if pi:
        print("\n== 线性可解码信息量（100%% 读出线性 R^2 = %.4f）——含指示列，已被 LEAK 证明受污染==" % pi["linear_r2_full"])
        for b, row in sorted(pi["budget"].items()):
            print(" b=%s  " % b + "  ".join("%-6s %.3f" % (nm, v["lin_r2"]) for nm, v in row.items()))
    lk = A.get("oracle_leak")
    if lk and lk.get("probe"):
        pr = lk["probe"]
        print("\n== 神谕泄漏：掩码指示与读到的压力分开度量（线性 R^2）==")
        print(" b     center(read)  random(read)  oracle(read)  oracle(ind)  full(read)")
        for b, row in sorted(pr["budget"].items()):
            print(" %-5s %12.3f %13.3f %13.3f %12.3f %11.3f" % (
                b, row["center"]["read"], row["random"]["read"], row["oracle"]["read"],
                row["oracle"]["ind"], row["full"]["read"]))
    if lk and lk.get("model"):
        print("\n== 掩码单独喂给已训练 mask 模型（压力通道全置零）==")
        for f, row in sorted(lk["model"]["folds"].items()):
            print(" fold %s none=%.5f   " % (f, row["none"]["err"]) + "  ".join(
                "%s/%s p%.5f m%.5f" % (b, pol, v["err_pressure"], v["err_mask_only"])
                for b in row if b != "none" for pol, v in row[b].items() if pol == "oracle"))
    cp = A.get("capacity") or {}
    if any(v for v in cp.values()):
        print("\n== 分母效度（容量/优化加码后，全读出能否突破 0.0613）==")
        for nm, d in cp.items():
            if not d:
                continue
            print(" %-11s mean_full %.5f  %s" % (nm, d["mean_full"],
                  {k: v["full"]["err"] for k, v in d["folds"].items()}))
    print("\nsaved R55C_AGG.json")


if __name__ == "__main__":
    main()
