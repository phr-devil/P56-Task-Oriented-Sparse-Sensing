#!/usr/bin/env python
"""R75: redraw frozen P56 evidence, never run experiments. Outputs SVG/PNG/CSV."""
from pathlib import Path
import argparse
import csv
import json
import math

ROOT = Path(__file__).resolve().parents[1]

def load(path):
    with (ROOT / path).open(encoding="utf-8") as f:
        return json.load(f)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("paper_figures"))
    args = ap.parse_args()
    out = args.out.resolve()
    # Avoid overwriting frozen evidence; generated figures live in a dedicated directory.
    protected = [ROOT / p for p in ("_release", "_evidence", "theory", "p_b", "_data_staging", "tools")]
    if out == ROOT or any(out == p or p in out.parents for p in protected):
        ap.error("Choose a dedicated output directory outside frozen assets")
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    f = load("_release/FIGDATA72.json")
    final = load("_evidence/r62_out/FINAL67.json")
    xd = load("_evidence/r62_out/XDECANA72.json")
    def save(name, fig, header, rows):
        fig.tight_layout()
        fig.savefig(out / (name + ".svg"), bbox_inches="tight")
        fig.savefig(out / (name + ".png"), dpi=300, bbox_inches="tight")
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
    ks=final["ks"]; rows=[final["table"][str(k)]["plain"] for k in ks]
    fig, ax=plt.subplots(); ax.plot(ks,[r["err_px"] for r in rows],"o-")
    ax.set(xlabel="Readout regions k",ylabel="Mean joint error (px)")
    save("G0a_budget",fig,["k","err_px"],zip(ks,[r["err_px"] for r in rows]))
    fig,ax=plt.subplots()
    good=[(k,r) for k,r in zip(ks,rows) if r.get("delta_px") is not None and r.get("ci") is not None]
    for k,r in good:
        ax.plot(k,r["delta_px"],"o",color="C0"); ax.vlines(k,*r["ci"],color="C0")
    ax.axhline(0,color="0.4");ax.set(xlabel="Readout regions k",ylabel="Energy minus task selection (px)")
    save("G0b_paired_delta",fig,["k","delta_px","ci_lo","ci_hi"],((k,r["delta_px"],*r["ci"]) for k,r in good))
    q=xd["q4_external"]; cols=["energy","grid","fps","rand","qr","kmeans"]
    heat("G1_external",list(q),cols,[[q[k].get(c,float("nan")) for c in cols] for k in q],"Baseline minus nomopt (px)")
    d=f["F1_class_magnitude"]; labels=["Whole","Partial","Balanced","Missing"]
    fig,ax=plt.subplots();ax.bar(labels,d["y"],yerr=d["sd"],capsize=3)
    ax.set_ylabel("Relative error change (%) — SD")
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
    print("Wrote SVG, PNG and source CSV files to", out)

if __name__ == "__main__":
    main()
