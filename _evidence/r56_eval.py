# -*- coding: utf-8 -*-
"""R55C | 统一评测网格 + 误差三分分解

分解（对预算 b，同一模型族）:
  rho  = R_full_mask - R_full_indep        表征代价（掩码训练对全读出能力的损害）
  iota = R_oracle(b) - R_full_mask         信息代价（只读 b 份额时的最好情况损失）
  alp  = R_deploy(b) - R_oracle(b)         分配代价（不知道读哪里）
  total= R_deploy(b) - R_full_indep
"""
import argparse
import json
import os

import numpy as np

import r55_sparse as SP
import r56_lib as L

OUTD = L.OUTD


def one(tag, fold, budget, policy):
    m = L.load_pose(tag)
    return L.eval_budget(m, fold, budget, policy)


def main(a):
    folds = list(range(5))
    tags = a.tags.split(",")
    budgets = [float(x) for x in a.budgets.split(",")]
    policies = a.policies.split(",")
    out = {"grid": {}, "full": {}, "decomp": {}}
    # 全读出参照
    for nm, tg in (("mask", "mask_f%d_s0"), ("distill", "distill_f%d_s0"),
                   ("plain", "plain_f%d_s0")):
        if not os.path.exists(os.path.join(OUTD, "pose_%s.pt" % (tg % 0))):
            continue
        vals = []
        for f in folds:
            p = os.path.join(OUTD, "pose_%s.pt" % (tg % f))
            if not os.path.exists(p):
                continue
            e, c, n = one(tg % f, f, 1.0, "full")
            vals.append(e)
        if vals:
            out["full"][nm] = {"mean": round(float(np.mean(vals)), 5),
                               "sd": round(float(np.std(vals, ddof=1)), 5) if len(vals) > 1 else 0.0,
                               "vals": [round(v, 5) for v in vals], "n": len(vals)}
            print("FULL %-8s %.5f +- %.5f  %s" % (nm, np.mean(vals),
                                                  np.std(vals, ddof=1) if len(vals) > 1 else 0,
                                                  [round(v, 5) for v in vals]), flush=True)
    for tag in tags:
        for b in budgets:
            for pol in policies:
                vals, cells = [], []
                for f in folds:
                    if not os.path.exists(os.path.join(OUTD, "pose_%s_f%d_s0.pt" % (tag, f))):
                        continue
                    e, c, n = one("%s_f%d_s0" % (tag, f), f, b, pol)
                    vals.append(e); cells.append(c)
                if not vals:
                    continue
                key = "%s|%.2f|%s" % (tag, b, pol)
                out["grid"][key] = {"mean": round(float(np.mean(vals)), 5),
                                    "sd": round(float(np.std(vals, ddof=1)), 5) if len(vals) > 1 else 0.0,
                                    "cell": round(float(np.mean(cells)), 2),
                                    "vals": [round(v, 5) for v in vals]}
                print("%-22s %.5f +- %.5f  cell %5.1f  %s" % (key, np.mean(vals),
                      np.std(vals, ddof=1) if len(vals) > 1 else 0, np.mean(cells),
                      [round(v, 5) for v in vals]), flush=True)
    # 分解（用 mask 族）
    if "mask" in out["full"] and "plain" in out["full"]:
        Rf_i = out["full"]["plain"]["mean"]; Rf_m = out["full"]["mask"]["mean"]
        for b in budgets:
            k = "%.2f" % b
            orc = out["grid"].get("mask|%s|oracle" % k)
            dep = out["grid"].get("mask|%s|center" % k)
            if not orc or not dep:
                continue
            out["decomp"][k] = {
                "R_full_indep": Rf_i, "R_full_mask": Rf_m,
                "R_oracle": orc["mean"], "R_deploy": dep["mean"],
                "rho_representation": round(Rf_m - Rf_i, 5),
                "iota_information": round(orc["mean"] - Rf_m, 5),
                "alpha_allocation": round(dep["mean"] - orc["mean"], 5),
                "total": round(dep["mean"] - Rf_i, 5),
                "share_rho": round((Rf_m - Rf_i) / (dep["mean"] - Rf_i), 3),
                "share_iota": round((orc["mean"] - Rf_m) / (dep["mean"] - Rf_i), 3),
                "share_alpha": round((dep["mean"] - orc["mean"]) / (dep["mean"] - Rf_i), 3)}
            print("DECOMP b=%s rho %.5f iota %.5f alpha %.5f total %.5f (%.0f%%/%.0f%%/%.0f%%)"
                  % (k, out["decomp"][k]["rho_representation"], out["decomp"][k]["iota_information"],
                     out["decomp"][k]["alpha_allocation"], out["decomp"][k]["total"],
                     100 * out["decomp"][k]["share_rho"], 100 * out["decomp"][k]["share_iota"],
                     100 * out["decomp"][k]["share_alpha"]), flush=True)
    L.jdump(out, "EVAL_%s.json" % a.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tags", default="mask,distill")
    p.add_argument("--budgets", default="0.05,0.14,0.28,0.50")
    p.add_argument("--policies", default="center,oracle,random,scout")
    p.add_argument("--name", default="main")
    main(p.parse_args())
