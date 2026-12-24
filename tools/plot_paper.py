#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""plot_paper.py — P56 唯一绘图入口（只重绘冻结证据，不跑实验、不训练）。

默认读取 `_release/FIGDATA.json`（由 `tools/build_figdata.py` 从冻结证据生成），
一次产出全部 24 个面板：

  paper 段（17 个）: G0a G0b G1 F1 F2 F3 F4 F5 F6 F6b F7a F7b F7c F8 F9 TC1 TC2
  r77   段（7 个）:  C1 C2 C3 C6 C4 C5 C7   + tables/T1–T11（csv + tsv）

每个面板同时写 SVG（矢量，投稿用）、PNG（300 dpi）与同名 CSV（列名即字段名）。
不要再传 `_release/FIGDATA72.json` / `FIGDATA77C.json`：它们是上游冻结源，不是入口。
"""
from pathlib import Path
import argparse
import csv
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]

def load(path):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with p.open(encoding="utf-8") as f:
        return json.load(f)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("paper_figures"))
    ap.add_argument("--data", type=Path, default=Path("_release/FIGDATA.json"),
                    help="图数据文件（默认 _release/FIGDATA.json）")
    args = ap.parse_args()
    out = args.out.resolve()
    # Avoid overwriting frozen evidence; generated figures live in a dedicated directory.
    protected = [ROOT / p for p in ("_release", "_evidence", "theory", "p_b", "_data_staging", "tools")]
    # 交付图快照目录是唯一允许写进 _release 的位置（其余冻结资产一律不改写）
    snapshot = ROOT / "_release" / "figures"
    if out != snapshot and (out == ROOT or any(out == p or p in out.parents for p in protected)):
        ap.error("Choose a dedicated output directory outside frozen assets（交付快照用 _release/figures）")
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42,
                         # 确定性输出：固定 SVG 内的 hash salt，并在保存时去掉时间戳/随机 id，
                         # 否则每次重绘都会产生只有元数据不同的 diff（数字没变、仓库却变脏）。
                         "svg.hashsalt": "p56"})
    data = load(args.data)
    if "paper" not in data or "r77" not in data:
        raise SystemExit("%s 不是合并图数据（缺 paper/r77 段）；请改用 _release/FIGDATA.json"
                         % args.data)
    f = data["paper"]
    final = load("_evidence/r62_out/FINAL67.json")
    subjeq = load("_evidence/r62_out/R67_SUBJEQ.json")
    xd = load("_evidence/r62_out/XDECANA72.json")
    # 理论反例是可复核的合成构造（不是床垫实测）；图源是 T02/T03 的证据 JSON。
    t02 = load("theory/56_sub_T02/T02_EVIDENCE.json")
    t03 = load("theory/56_sub_T03_increment/T03_INCREMENT_EVIDENCE.json")
    def save(name, fig, header, rows):
        fig.tight_layout()
        fig.savefig(out / (name + ".svg"), bbox_inches="tight",
                    metadata={"Date": None, "Creator": None})
        fig.savefig(out / (name + ".png"), dpi=300, bbox_inches="tight",
                    metadata={"Software": None})
        plt.close(fig)
        with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as h:
            w = csv.writer(h); w.writerow(header); w.writerows(rows)
    def heat(name, rows, cols, vals, label, lim=None):
        mat = np.asarray(vals, dtype=float)
        fig, ax = plt.subplots(figsize=(max(5, .8*len(cols)), max(3, .34*len(rows)+1.5)))
        kw = {} if lim is None else {"vmin": -lim, "vmax": lim}
        im = ax.imshow(mat, aspect="auto", cmap="coolwarm" if lim else "viridis", **kw)
        ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
        ax.set_yticks(range(len(rows)), rows)
        fig.colorbar(im, ax=ax, label=label)
        save(name, fig, ["row", *cols], ([row, *v] for row, v in zip(rows, vals)))
    def bars(name, labels, series, ylabel, scale=1):
        fig, ax = plt.subplots(figsize=(max(5, .65*len(labels)), 3.5))
        p = np.arange(len(labels)); width = .8/len(series)
        for i,(s,v) in enumerate(series.items()):
            ax.bar(p+(i-(len(series)-1)/2)*width, np.asarray(v)*scale, width, label=s)
        ax.axhline(0, color="0.4", lw=.7); ax.set_ylabel(ylabel)
        ax.set_xticks(p, labels, rotation=35, ha="right"); ax.legend()
        save(name, fig, ["label", *series], ([l,*[v[i]*scale for v in series.values()]] for i,l in enumerate(labels)))
    # G0a/G0b: unified subject-equal frame_err (R67_SUBJEQ.json) with paired delta identity.
    ks=subjeq["ks"]; rows=[subjeq["rows"][str(k)] for k in ks]
    assert ks == final["ks"]
    for k, r in zip(ks, rows):
        p_ = r["paired_energy_minus_plain"]
        f_ = final["table"][str(k)]["plain"]
        assert abs((r["mean_px"]["energy"] - r["mean_px"]["plain"]) - p_["delta_px"]) < 1e-12
        assert abs(p_["delta_px"] - f_["delta_px"]) < 1e-12
    fig, ax=plt.subplots(); ax.plot(ks,[r["mean_px"]["plain"] for r in rows],"o-")
    ax.set(xlabel="Readout regions k",ylabel="Mean joint error (px, subject-equal)")
    save("G0a_budget",fig,["k","err_px"],zip(ks,[r["mean_px"]["plain"] for r in rows]))
    fig,ax=plt.subplots()
    good=[(k,r["paired_energy_minus_plain"]) for k,r in zip(ks,rows)]
    for k,r in good:
        ax.plot(k,r["delta_px"],"o",color="C0"); ax.vlines(k,*r["ci95"],color="C0")
    ax.axhline(0,color="0.4");ax.set(xlabel="Readout regions k",ylabel="Energy minus task selection (px)")
    save("G0b_paired_delta",fig,["k","delta_px","ci_lo","ci_hi"],((k,r["delta_px"],*r["ci95"]) for k,r in good))
    q=xd["q4_external"]; cols=["energy","grid","fps","rand","qr","kmeans"]
    heat("G1_external",list(q),cols,[[q[k].get(c,float("nan")) for c in cols] for k in q],"Baseline minus nomopt (px)")
    d=f["F1_class_magnitude"]
    # 类别名沿用图源 x 的前缀（whole/partial/zeromean/failure），不要另起同义词：
    # 旧版写成 Balanced/Missing，与 FIGURE_GUIDE §1 及 F7 的 fail 轴不一致。
    labels=[str(s).split("(")[0].strip() for s in d["x"]]
    fig,ax=plt.subplots();ax.bar(labels,d["y"],yerr=d["sd"],capsize=3)
    ax.set_ylabel("Relative error change vs nominal (%)")
    ax.set_title("JAPI k=12; error bars = SD; n=%d layout-fold records"%d["n"])
    save("F1_magnitude",fig,["class","mean_pct","sd_pct","n_layout_fold"],zip(labels,d["y"],d["sd"],[d["n"]]*len(labels)))
    d=f["F2_axis_scatter"];fig,ax=plt.subplots();ax.scatter(d["whole"],d["fail"])
    ax.set(xlabel="Whole shift error change (%)",ylabel="Missing readouts error change (%)")
    ax.set_title("Stored rank correlation = %.3f"%d["rho"])
    save("F2_scatter",fig,["whole_pct","fail_pct"],zip(d["whole"],d["fail"]))
    d=f["F3_algorithm"]; vals=[d["delta"][m] for m in d["methods"]]
    heat("F3_methods",d["methods"],d["axes"],vals,"Method minus nomopt (px)",max(abs(v) for row in vals for v in row if v is not None) or 1)
    d=f["F4_coupling"]["rows"]
    bars("F4_rule_comparison",[r["method"] for r in d],{k:[r[k] for r in d] for k in ("diff_sel","diff_unseen")},"Method minus nomopt (px)")
    d=f["F5_design_satisfaction"]; rr=d["rows"]
    bars("F5_satisfaction",[r["method"] for r in rr],{str(e):[r["sat"][i] for r in rr] for i,e in enumerate(d["eps"])},"Candidate satisfaction (%)",100)
    d=f["F6_forest"];fig,ax=plt.subplots(figsize=(6,max(4,.24*len(d))))
    for i,r in enumerate(d):
        ax.hlines(i,r["lo"],r["hi"],color="C0");ax.plot(r["mu"],i,"o",color="C0",ms=3)
    ax.set_yticks(range(len(d)),[r["label"] for r in d]);ax.invert_yaxis();ax.axvline(0,color="0.4")
    ax.set_xlabel("Method minus nomopt (px); stored cluster CI")
    save("F6_forest",fig,["label","mu","lo","hi","mdd","reported_verdict"],((r["label"],r["mu"],r["lo"],r["hi"],r["mdd"],r["verdict"]) for r in d))
    d=f["F6_forest_fail"];fig,ax=plt.subplots(figsize=(6,4))
    for i,r in enumerate(d):
        ax.plot(r["mu"],i,"o",color="C0",label="Effect" if i==0 else None)
        ax.plot([-r["mdd_m12"],r["mdd_m12"]],[i,i],"x",color="0.5",label="MDD threshold (not CI)" if i==0 else None)
    ax.set_yticks(range(len(d)),[r["label"] for r in d]);ax.invert_yaxis();ax.axvline(0,color="0.4");ax.legend();ax.set_xlabel("Difference (px)")
    save("F6b_failure",fig,["label","mu","mdd_m12","reported_verdict"],((r["label"],r["mu"],r["mdd_m12"],r["verdict"]) for r in d))
    d=f["F7_cross_decoder"]; keys=list(d["magnitude"])
    for name,key,ylabel,reference in [("F7a_missing_ratio","ratio_fail_partial","Missing / partial-shift damage",f["F1_class_magnitude"]["y"][3]/f["F1_class_magnitude"]["y"][1]),("F7b_balanced_delta","pair_zm_minus_partial_pp","Balanced minus partial (pp)",f["F1_class_magnitude"]["y"][2]-f["F1_class_magnitude"]["y"][1])]:
        vals=[d["magnitude"][k][key] for k in keys];fig,ax=plt.subplots(figsize=(9,4));ax.bar(range(len(keys)),vals)
        ax.set_xticks(range(len(keys)),keys,rotation=60,ha="right");ax.axhline(reference,color="C1",ls="--",label="JAPI k12 reference (not matched pairs)")
        ax.axhline(1 if "ratio" in name else 0,color="0.5");ax.set_ylabel(ylabel);ax.legend()
        save(name,fig,["decoder_budget","value","japi_reference"],zip(keys,vals,[reference]*len(keys)))
    t=d["transfer"]; cols=["nom","whole","partial","fail"]
    heat("F7c_transfer",list(t),cols,[[t[k][c]["spearman"] for c in cols] for k in t],"Spearman rho",1)
    d=f["F8_subadditive"];fig,ax=plt.subplots()
    ax.plot(d["m"],d["measured_D"],"o-",label="Measured D-side")
    ax.plot(d["m"],d["first_order_D"],"s--",label="First-order sum D-side");ax.set(xlabel="Perturbed regions m",ylabel="Recorded relative damage (%)");ax.legend()
    save("F8_subadditive",fig,["m","measured_D","first_order_D","r2_first_order_D"],zip(d["m"],d["measured_D"],d["first_order_D"],d["r2_first_order_D"]))
    d=f["F9_kstar"];eps=d["eps"]; summary=d["summary"]["g/energy"];fig,ax=plt.subplots()
    records=[]
    for j in range(5):
        xx=[];yy=[]
        for e in eps:
            val=summary[format(e, 'g')][j]
            records.append((j,e,val,"not reached" if val is None else "reached"))
            if val is not None:xx.append(e);yy.append(val)
        ax.scatter(xx,yy,label="fold "+str(j),s=20)
    ax.invert_xaxis();ax.set(xlabel="Target error (px)",ylabel="Smallest tested k (g/energy)")
    ax.legend(ncol=2);ax.set_title("Missing points = threshold not reached")
    save("F9_kstar",fig,["fold","epsilon_px","k","status"],records)
    # --- TC1 / TC2：理论反例示意图（synthetic，非实测；数据来自 theory/*/EVIDENCE.json）---
    ep=t02["equal_pairs"]; colors=["C0","C1","C2"]; recs=[]
    fig,ax=plt.subplots()
    for i,p in enumerate(ep):
        for cls in ("fragile","stable"):
            pts=p[cls]["risk_by_noise"]
            ax.plot([q["variance"] for q in pts],[q["frozen"] for q in pts],"o-" if cls=="fragile" else "s--",
                    ms=3,color=colors[i%3],label="%s eps=%g"%(cls,p["epsilon"]))
            recs+=[(p["epsilon"],cls,q["variance"],q["frozen"],q["recalibrated"]) for q in pts]
    ax.set_xscale("symlog",linthresh=1e-6);ax.set_yscale("log")
    ax.set(xlabel="Readout noise variance",ylabel="Bayes risk (log scale)")
    ax.set_title("Synthetic C1: equal nominal risk, unequal noise sensitivity")
    ax.legend(fontsize=7,ncol=2)
    save("TC1_equal_nominal",fig,["epsilon","class","noise_variance","risk_frozen","risk_recalibrated"],recs)
    cr=t03["context_reversal"]; comp=["component 1","component 2","component 3"]; idx=np.arange(len(comp))
    fig,ax=plt.subplots();ax.bar(idx-.19,cr["isolated"],.38,label="isolated")
    ax.bar(idx+.19,cr["in_layout"],.38,label="in layout");ax.axhline(0,color="0.4")
    ax.set_xticks(idx,comp);ax.set_ylabel("Signed damage contribution")
    ax.set_title("Synthetic C2: single-region ordering reverses inside a layout");ax.legend()
    save("TC2_context_reversal",fig,["component","isolated","in_layout"],
         [(c,a,b) for c,a,b in zip(comp,cr["isolated"],cr["in_layout"])])
    # --- r77 段：C1–C7 + tables/T1–T9（同一份数据，不再重读证据文件） ---
    sys.path.insert(0, str(ROOT / "_evidence"))
    import r77c_fig
    r77c_fig.render_panels(data["r77"], str(out), write_data=False, tables=True)

    print("Wrote SVG, PNG and source CSV files to", out)

if __name__ == "__main__":
    main()
