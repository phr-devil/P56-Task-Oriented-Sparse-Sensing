"""R14 探索性执行器（E1 / E2 / E3）—— 单一驱动，四种模式。

    python p_b/run_exp.py --mode repro --out _runs/EXP_REPRO_S0_20261124
    python p_b/run_exp.py --mode e2    --out _runs/EXP_E2_S3_20261124
    python p_b/run_exp.py --mode e1    --out _runs/EXP_E1_DOPT_20261124
    python p_b/run_exp.py --mode e3    --out _runs/EXP_E3_RHO_20261124

四种模式的共同骨架与 `run_pb.main` 逐行对应（同一 `eval_record` / `aggregate_subject` /
同一 k=18 / 同一 LOSO / 同一布局来源），差别只有三处，且都被显式参数化：

| 模式 | 版本 | 臂 | 超参 | 目的 |
|---|---|---|---|---|
| repro | S0 | 三臂 | α 网格（原样） | **验证闸门**：必须复现 R12 的 S0 |
| e2 | S3 | 三臂 | α 网格（原样） | 压力截断敏感性 |
| e1 | S0 | 四臂（+dopt） | α 网格（原样） | QR 选点基线与 S0 公平比较 |
| e3 | S0 | 四臂 | ρ 网格（尺度归一） | 充分优化后的线性基线是否改变结论 |

**布局来源**：三臂一律取 `_runs/PB_S0_20261123/folds.json` 里落盘的布局（那是冻结 Run
的选点结果，R13 已逐折逐位复现过）；`dopt` 由本折训练侧 Gram 的贪心主元算出。
S3 的布局按 TASKSPEC §7 与原布局相同（只重算 M2–M4，不动选点），故不重算。
这样既满足"复用已有 Run / 布局 / 代码"，也避免两套选点实现产生静默分歧。

**标签**：所有 E 运行的 manifest 带 `exploratory=true` 与
`EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24`；S0 仍是唯一预注册 Run。
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import exp_core as EC          # noqa: E402
import protocol as P           # noqa: E402
import run_pb as R             # noqa: E402  复用 eval_record / aggregate_subject

S0_RUN = ROOT / "_runs" / "PB_S0_20261123"
LABEL = "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24"
ALPHAS_S0 = (1e-2, 1e-1, 1.0, 10.0, 100.0)          # 与 recon_ridge_fit 默认完全一致
RHO_GRID = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3,
            1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0)
RHO_SWEEP = (1e-3, 1e-2, 1e-1, 1.0, 10.0)           # 仅供诊断曲线（不用于选择）

METRICS = ("M4a", "M4a_pool", "M4a_cond", "M3", "M3_pool", "M2", "M1", "M4b", "ZFR")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"不可序列化类型：{type(o).__name__}")


def _aggregate(records, p95):
    return R.aggregate_subject(records, p95)


def _run_variant(xa_list, variant, region_pos):
    """对一条（受试者, 变体）跑完 21 条记录并聚合。返回 (aggregate, per_record)。"""
    sel = variant["sel"]
    Wb = variant["Wb"]
    recs, diag = [], []
    for (j, xa, m) in xa_list:
        if m is not None:
            xa = xa[:, m]
            if xa.shape[1] < P.CVAR_MIN_N:
                continue
        pred = EC.predict(Wb, sel, xa)
        rec = R.eval_record(pred, xa, region_pos)
        if rec is None:
            continue
        rec["activity"] = j
        rec["arm"] = variant["name"]
        rec["hparams"] = variant["hparams"]
        recs.append(rec)
    if not recs:
        return None, []
    agg = _aggregate(recs, variant["p95"])
    per = [{k: v for k, v in r.items() if k not in ("loss", "cs_t", "cs_h", "zero")}
           for r in recs]
    return agg, per


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["repro", "e2", "e1", "e3"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default=None)
    a = ap.parse_args()

    version = {"repro": "S0", "e2": "S3", "e1": "S0", "e3": "S0"}[a.mode]
    spec = a.arms or ("region1,freq,freq_matched" if a.mode in ("repro", "e2")
                      else "region1,freq,freq_matched,dopt")
    arms = [x.strip() for x in spec.split(",") if x.strip()]

    # ---- 门禁：与 preflight 分立，不改写 R12 的 S0 授权记录 -------------------
    import exp_gate
    run_name = Path(a.out).name
    fails = exp_gate.check(version, arms, run_name)
    if fails:
        print("EXP-GATE: REFUSED — 未执行")
        for f in fails:
            print("  -", f)
        return 2

    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)

    act, region_pos, ns, na = EC.load_geom()
    G = EC.build_grams()
    Gv = G[f"G_{version}"]
    Nv = G[f"N_{version}"]
    Zv = G[f"Z_{version}"]

    saved = json.loads((S0_RUN / "folds.json").read_text(encoding="utf-8"))
    saved_ps = json.loads((S0_RUN / "per_subject.json").read_text(encoding="utf-8"))

    per_subject, fold_info, s3_stat = [], [], {
        "enabled": version == "S3", "frames_in": 0, "frames_kept": 0, "records_dropped": 0}
    curve_acc: dict[str, dict[str, list]] = {}

    for s_star in range(ns):
        train = [s for s in range(ns) if s != s_star]
        if version == "S3":
            train = [s for s in train if int(Nv[s]) >= P.CVAR_MIN_N]
        Aug_total = Gv[train].sum(axis=0)
        chunks = EC.chunks_of(train, 5)
        Aug_chunks = [Gv[c].sum(axis=0) for c in chunks]
        nfr = [int(Nv[c].sum()) for c in chunks]
        nz = int(Zv[train].sum())
        nt = int(Nv[train].sum())                    # 帧数
        # p95 的分母是**标量值个数**（帧数 × 361），不是帧数。写错会得到"非零占比 12.9%"
        # 这种量纲错误（R14 首跑即触发，被 `p95_train_shortcut` 的硬报错拦住）。
        p95 = EC.p95_train_shortcut(nz, EC.DIM * nt)

        # ---- 布局：三臂取 S0 落盘布局；dopt 由本折训练 Gram 的贪心主元给出 -------
        layouts = {arm: np.array(saved[s_star]["layouts"][arm]) for arm in arms if arm != "dopt"}
        if "dopt" in arms:
            layouts["dopt"] = EC.greedy_dopt(Aug_total[:EC.DIM, :EC.DIM], P.K_BUDGET)

        # ---- 超参：alpha 网格（复刻）或 rho 网格（尺度归一） ---------------------
        variants = []
        hp_rec = {}
        for arm in arms:
            sel = layouts[arm]
            if a.mode == "e3":
                alpha, best_rho, cv = EC.select_hyper(
                    Aug_total, Aug_chunks, sel, nfr, RHO_GRID, mode="rho",
                    penalize_intercept=False)
                hp_rec[arm] = {"rho": best_rho, "alpha": alpha, "cv_curve": cv}
                Wb = EC.fit_from_gram(Aug_total, sel, alpha, penalize_intercept=False)
                variants.append(dict(name=arm, sel=sel, Wb=Wb, p95=p95, kind="primary",
                                     hparams={"rho": best_rho, "alpha": alpha,
                                              "intercept_penalized": False}))
                Wb2 = EC.fit_from_gram(Aug_total, sel, alpha, penalize_intercept=True)
                variants.append(dict(name=arm + "|_as_coded", sel=sel, Wb=Wb2, p95=p95,
                                     kind="sens", hparams={"rho": best_rho, "alpha": alpha,
                                                           "intercept_penalized": True}))
                for rho in RHO_SWEEP:
                    al = rho * EC.centered_scale(Aug_total, sel)
                    variants.append(dict(name=f"{arm}|rho={rho:g}", sel=sel,
                                         Wb=EC.fit_from_gram(Aug_total, sel, al,
                                                             penalize_intercept=False),
                                         p95=p95, kind="sweep",
                                         hparams={"rho": rho, "alpha": al,
                                                  "intercept_penalized": False}))
            else:
                alpha, _, cv = EC.select_hyper(Aug_total, Aug_chunks, sel, nfr, ALPHAS_S0,
                                               mode="alpha", penalize_intercept=True)
                hp_rec[arm] = {"alpha": alpha, "cv_curve": cv}
                Wb = EC.fit_from_gram(Aug_total, sel, alpha, penalize_intercept=True)
                variants.append(dict(name=arm, sel=sel, Wb=Wb, p95=p95, kind="primary",
                                     hparams={"alpha": alpha}))

        # ---- 测试受试者：数据只读一次，变体复用 ---------------------------------
        xa_list = []
        for j, xa, keep in EC.iter_subject(s_star, act):
            m = None
            if version == "S3":
                m = keep                                  # 由**原始值**判定的触顶掩码
                s3_stat["frames_in"] += int(xa.shape[1])
                s3_stat["frames_kept"] += int(m.sum())
                if int(m.sum()) < P.CVAR_MIN_N:
                    s3_stat["records_dropped"] += 1
            xa_list.append((j, xa, m))
        # R10 写下的中止条件：掩码若没生效，S3 会静默等于 S0，必须停跑而不是继续。
        if version == "S3" and s_star == 0 and s3_stat["frames_kept"] == s3_stat["frames_in"]:
            raise RuntimeError(
                "S3 帧掩码未生效（frames_kept == frames_in）：这会静默产生一份"
                "与 S0 完全相同的'敏感性分析'。已停止，未写任何结果。")

        agg, per = {}, {}
        for v in variants:
            ag, pr = _run_variant(xa_list, v, region_pos)
            agg[v["name"]] = ag
            if v["kind"] != "sweep":
                per[v["name"]] = pr
            if v["kind"] == "sweep":
                key = v["name"].split("|rho=")[0]
                curve_acc.setdefault(key, {}).setdefault(v["name"].split("|rho=")[1], [])
                if ag:
                    curve_acc[key][v["name"].split("|rho=")[1]].append(ag["M4a"])

        per_subject.append({"subject": s_star, "aggregate": agg, "per_record": per})
        fold_info.append({
            "held_out": s_star,
            "layouts": {k: v.tolist() for k, v in layouts.items()},
            "coverage": {k: P.coverage_stats(v, region_pos) for k, v in layouts.items()},
            "hyper": hp_rec,
            "p95_train": p95,
            "n_frames_train": nt,
            "hotness": saved[s_star]["hotness"],     # 沿用冻结 Run 的口径诊断
        })
        print(f"  fold {s_star:2d}  arms={len(arms)}  variants={len(variants)}  "
              f"{(time.time() - t0):.0f}s", flush=True)

    # ---------------- 汇总 ----------------
    prov = {"label": "PROVENANCE_UNAUTHENTICATED_AUTHOR_WAIVER", "authenticated": False}
    summary = {
        "exploratory": True,
        "exploratory_label": LABEL,
        "pre_registered_run": "_runs/PB_S0_20261123",
        "mode": a.mode, "version": version, "arms": arms,
        "provenance": prov["label"], "provenance_authenticated": False,
        "primary_metric": "M4a", "primary_population": P.CVAR_POPULATION_PRIMARY,
        "cvar_definition": "strict_top_k (k = ceil(n/10), 整数运算)",
        "zero_mass_convention": "ZERO_FILL（ĈS≡0，禁用均匀填充；ZFR 单列报告）",
    }
    names = [v for v in per_subject[0]["aggregate"]]
    summary["variant_names"] = names
    base_arms = [n for n in names if "|" not in n]
    summary["absolute"] = {
        n: {m: float(np.nanmean([row["aggregate"][n][m] for row in per_subject]))
            for m in METRICS} for n in names}
    for a1, a2 in itertools.combinations(base_arms, 2):
        for m in METRICS:
            d = np.array([row["aggregate"][a1][m] - row["aggregate"][a2][m]
                          for row in per_subject])
            summary[f"{a1}_minus_{a2}_{m}"] = P.paired_stats(d)
            nz_ = d[np.isfinite(d)]
            summary[f"{a1}_minus_{a2}_{m}"]["same_sign"] = f"{int((nz_ < 0).sum())}/{nz_.size}"
    if curve_acc:
        summary["rho_sweep_M4a"] = {
            arm: {r: float(np.nanmean(v)) for r, v in d.items()} for arm, d in curve_acc.items()}

    # 复现闸门（仅 repro 模式）：与 R12 的 S0 逐受试者比对
    if a.mode == "repro":
        cmp = {}
        for arm in base_arms:
            d = np.array([row["aggregate"][arm]["M4a"]
                          - saved_ps[row["subject"]]["aggregate"][arm]["M4a"]
                          for row in per_subject])
            cmp[arm] = {"max_abs_diff": float(np.max(np.abs(d))),
                        "ok": bool(np.max(np.abs(d)) <= EC.REPRO_TOL)}
        summary["repro_gate"] = {"per_arm": cmp,
                                 "tol": EC.REPRO_TOL,
                                 "passed": all(v["ok"] for v in cmp.values())}

    manifest = {
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "exploratory": True, "exploratory_label": LABEL,
        "gate": "p_b/exp_gate.py (PASSED)",
        "provenance": prov["label"], "provenance_authenticated": False,
        "python": platform.python_version(), "numpy": np.__version__,
        "data_md5": "b1c5d467036bbc71cb9f900ad2588b89",
        "protocol_sha256": _sha(ROOT / "TASKSPEC_v1.md"),
        "protocol_unchanged_vs_S0": (
            _sha(ROOT / "TASKSPEC_v1.md")
            == json.loads((S0_RUN / "manifest.json").read_text(encoding="utf-8"))["protocol_sha256"]),
        "code_sha256": {n: _sha(HERE / n) for n in
                        ("protocol.py", "run_pb.py", "exp_core.py", "run_exp.py", "exp_gate.py")},
        "frozen_code_unchanged_vs_S0": all(
            _sha(HERE / n) == v for n, v in
            json.loads((S0_RUN / "manifest.json").read_text(encoding="utf-8"))["code_sha256"].items()),
        "constants": {"K": P.K_BUDGET, "THR": P.THR_KEY, "CAP": P.CAP_KPA,
                      "CVAR": P.CVAR_ALPHA, "HOTNESS": P.HOTNESS_PRIMARY},
        "elapsed_s": round(time.time() - t0, 1),
        "s3_frame_filter": s3_stat,
        "notes": [
            "布局一律取 S0 冻结 Run 的落盘布局（dopt 例外：由本折训练侧 Gram 贪心主元给出）。",
            "S3 按 TASKSPEC §7 只重算 M2–M4，不改选点，故布局与 S0 相同。",
            "本运行是事后授权的探索性分析，不是预注册内容。",
        ],
    }

    for name, obj in (("per_subject.json", per_subject), ("summary.json", summary),
                      ("folds.json", fold_info), ("manifest.json", manifest)):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                           default=_json_default), encoding="utf-8")
    print(f"DONE {out}  elapsed={manifest['elapsed_s']}s  variants={len(names)}")
    for k, v in summary["absolute"].items():
        print(f"  {k:<28} M4a={v['M4a']:.4f}  M3={v['M3']:.4f}  ZFR={v['ZFR']:.4f}")
    if a.mode == "repro":
        print("  repro_gate:", json.dumps(summary["repro_gate"]["per_arm"], ensure_ascii=False))
        print("  repro_gate passed:", summary["repro_gate"]["passed"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
