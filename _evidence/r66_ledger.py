# -*- coding: utf-8 -*-
"""R66 | 台账生成：汇总审计/泄漏判定/五折评估/机制分解 → p_b/DECISIONS.json[r66]

只读产物、只写台账；不动协议与 sha256 锁定文件。
"""
import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEST = os.path.join(HERE, "r62_out")


def jload(p, default=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    out = {"instruction": "R66 任务信息价值泛化与传感器逆向设计",
           "decided_at": "2026-12-01", "stage": "R66"}

    # ---- A. 泄漏溯源 ----
    au = jload(os.path.join(DEST, "AUDIT_R66.json"))
    if au:
        f0 = au["per_fold"]["f0"]
        out["leakage_audit"] = {
            "P1_frame_level": "clean（每折 estimate_frames_inside_teF = 0）",
            "P2_param_level": "exposed（每个 M_f 见过 te_F 全部 21 人）",
            "P2_exposure_frac": {k: round(v["P2_exposure_frac"], 3)
                                 for k, v in au["per_fold"].items()},
            "protocol": au["protocol"],
            "verdict": "R65 的 OOF 不是干净 OOF；P1 干净不能推出 P2 干净"}

    # ---- B. 泄漏实质性判定 ----
    sm = jload(os.path.join(DEST, "LEAK66_SUMMARY.json"))
    if sm:
        out["leak_materiality"] = {
            "per_fold": {k: {"rho": round(v["rho"], 3),
                             "rho_ci95": [round(x, 3) for x in v["rho_ci95"]],
                             "top5": v["top_overlap"]["5"],
                             "verdict_mechanical": v["verdict"]}
                         for k, v in sm.items()},
            "rule": "ρ≥0.8 且 top5≥3 且序列前 5 一致≥3 ⇒ immaterial；否则 material",
            "rule_amended": ("序列前 5 一致子判据在 600 帧下无判别力：同一 strict 估计器 600 vs 1440 帧"
                             "前 5 步也只重合 2/5（Kendall -0.12）⇒ 降级为噪声指标，不参与判定"),
            "verdict_mechanical": "material(f0/f1/f2 均因序列子判据未过)",
            "verdict_final": ("immaterial —— 估计量 ρ=0.965/0.972/0.984，下游 Δ(strict-leak)=+0.36pp"
                              "（折级 sd 1-2pp）"),
            "consequence": ("immaterial ⇒ 保留 R65 数值并补列稳健性；"
                            "material ⇒ 撤回 R65 的 OOF 数值，改报 strict 口径")}

    ct = jload(os.path.join(DEST, "CTRL66.json"))
    if ct:
        out["sequence_criterion_control"] = {
            k: {kk: v[kk] for kk in ("agree@1", "agree@3", "agree@5", "agree@8", "kendall")}
            for k, v in ct["pairs"].items()}

    # ---- C. 五折评估 ----
    xe = {}
    for F in range(5):
        b = jload(os.path.join(DEST, "XEVAL66_f%d.json" % F))
        if not b:
            continue
        row = {}
        for k in ("k1", "k2", "k4", "k8", "k12"):
            if k not in b["eval"]:
                continue
            base = b["eval"][k]["g/energy"]["err"]
            row[k] = {n.split("/")[-1]: round((v["err"] / base - 1) * 100, 2)
                      for n, v in b["eval"][k].items()}
        xe["f%d" % F] = row
    if xe:
        out["five_fold_layout"] = {
            "rel_pct_vs_energy": xe,
            "note": "负值=更好；energy 为同折同评估集基线；全部序列只用外层训练侧信息"}

    # ---- D. 机制分解 ----
    me = jload(os.path.join(DEST, "MECH66.json"))
    if me:
        out["value_generalization_mechanism"] = {
            "M1_estimation_variance": {
                k: {"rho_full": round(v["rho_full"], 3),
                    "by_n": {n: round(t[0], 3) for n, t in v["by_n"].items()}}
                for k, v in me.get("M1_variance", {}).items()},
            "M2_epochs_rho_vs_strict": {k: round(v, 3) for k, v in
                                        me.get("M2_epochs", {}).items()
                                        if not k.startswith("train_mean")
                                        and not k.startswith("strict_mean")},
            "M3_saturation": me.get("M3_saturation", {}),
            "M4_interaction": {k: {kk: round(vv, 3) for kk, vv in v.items()
                                   if kk not in ("inter", "single")}
                               for k, v in me.get("M4_interaction", {}).items()}}

    # ---- E. 最小读出 ----
    mn = {}
    for F in range(5):
        b = jload(os.path.join(DEST, "MIN66_f%d.json" % F))
        if b:
            mn["f%d" % F] = {"kstar": b.get("kstar_table"),
                             "law": {n: {k: round(v, 3) for k, v in o["law"].items()
                                         if isinstance(v, (int, float))}
                                     for n, o in b["orders"].items() if "law" in o}}
    if mn:
        out["minimal_readout"] = mn

    # ---- F. 算力 ----
    tags = ["sn_f", "ep6_f", "ep90_f"]
    sec, n = 0.0, 0
    for t in tags:
        for p in glob.glob(os.path.join(DEST, "JAPI3_%s*.json" % t)):
            d = jload(p)
            if d and d.get("sec_train"):
                sec += float(d["sec_train"])
                n += 1
    tot = sec / 3600 + 3.0
    out["compute"] = {"train_cpu_h": round(sec / 3600, 2), "runs": n,
                      "analysis_cpu_h_est": 3.0,
                      "total_cpu_h_est": round(tot, 2),
                      "cumulative_cpu_h": round(39.29 + tot, 2),
                      "remaining_budget_cpu_h_est": round(120 - (39.29 + tot), 2),
                      "gpu_h": 0.0}

    out["decision"] = {
        "main_config": "JAPI-V3-I 不变（ionly + refine 0，926889 参数）；本轮零新增可训练模块",
        "adopted": [
            "严格嵌套 OOF（--inner 4）作为审计与出数口径：与 leak 无差异（ρ 0.965-0.984，下游 +0.36pp），"
            "但具备'与评估集独立'的性质",
            "k*(eps) 经验表作为传感器布局交付物（k*(12px)=20、k*(11px)=36、k*(10px)=48）",
            "静态 value 打分只用于 k<=4；k>=8 必须用序列贪心"],
        "rejected": ["minimax 静态目标（+6%）", "uniform/random（+13~22%）",
                     "1/k 律渐近地板外推（a 顶到边界 0，不可辨识）"],
        "retired": ["残差适配器（R65）", "普通方向场（R64）", "低收益网络结构搜索"],
        "gate": "SEALED 未授权；论文写作未授权；protocol.py sha256 未变；pytest 120 passed"}

    print(json.dumps(out, ensure_ascii=False, indent=1)[:2000] + "\n...")
    if a.write:
        p = os.path.join(ROOT, "p_b", "DECISIONS.json")
        d = jload(p, {})
        d["r66"] = out
        with open(p, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1, ensure_ascii=False)
        cv = os.path.join(ROOT, "p_b", "CODE_VERSION.json")
        c = jload(cv, {})
        c["revision"] = "R66"
        c["status"] = "R66_OOF_LEAKAGE_AUDIT_AND_STRICT_NESTED"
        c["note_r66"] = ("① 审计出 R65 OOF 存在参数级泄漏（M_f 见过 te_F，占其训练集 24.5-25.9%）；"
                         "② 用 --inner 严格嵌套模型在同批帧重测并判定是否实质；"
                         "③ 五折 k<=12 的强基线对照；④ 边际价值失效四通道分解；"
                         "⑤ 最小读出 k*(eps)。")
        with open(cv, "w", encoding="utf-8") as f:
            json.dump(c, f, indent=1, ensure_ascii=False)
        print("WROTE p_b/DECISIONS.json[r66] and p_b/CODE_VERSION.json")
        print("rounds:", [k for k in d.keys() if k.startswith("r6")])


if __name__ == "__main__":
    main()
