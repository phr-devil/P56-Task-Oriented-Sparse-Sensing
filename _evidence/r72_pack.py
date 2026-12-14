# -*- coding: utf-8 -*-
r"""R72 · 资产打包与图表数据（只建索引，不复制大文件）。

产出 `_release/`：
  ENV.json            运行环境（python / numpy / torch / 线程 / 平台）
  MODEL_INDEX.json    权威权重索引（30 个：5 主线 + 5 评估 + 20 内层严格嵌套）
  DATA_SPLITS.json    受试者→折 的完整划分（可据此重建 5 折）+ 数据文件 sha256
  ASSET_MANIFEST.json 全部交付资产：代码 / 模型 / 数据 / 证据产物，逐项 sha256
  FIGDATA72.json      论文图表数据（每张图一个可直接画的表）
  RUNBOOK.sh          最短复现路径

原则：**不复制** 500 MB 权重与 1.6 GB 产物，只记录路径 + 校验；任何拿到本仓库的人
可以用 sha256 验证"我手里的文件就是当初产生这些数字的文件"。
"""
import ast
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEST = os.path.join(HERE, "r62_out")
REL = os.path.join(ROOT, "_release")

FOLDS = [0, 1, 2, 3, 4]


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def jd(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def sha(p, blocks=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(blocks)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def rel(p):
    return os.path.relpath(p, ROOT).replace("\\", "/")


def entry(p, role, extra=None):
    e = {"path": rel(p), "role": role, "size": os.path.getsize(p), "sha256": sha(p)}
    if extra:
        e.update(extra)
    return e


# ---------------------------------------------------------------- ENV
def env():
    import importlib.metadata as md
    pkgs = {}
    for nm in ("numpy", "torch", "scipy", "pandas", "scikit-learn", "matplotlib"):
        try:
            pkgs[nm] = md.version(nm)
        except Exception:
            pkgs[nm] = None
    o = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
         "python": sys.version.split()[0], "platform": platform.platform(),
         "machine": platform.machine(), "processor": platform.processor(),
         "cpu_count": os.cpu_count(), "packages": pkgs,
         "threads": "所有评估脚本用 --threads 4~5；并发峰值 3 进程 × 5 线程 = 14（纪律上限）",
         "device": "CPU only（R63 起；无 GPU 依赖，无 CUDA 调用）",
         "note": "线程数与代码版本会改变浮点归约顺序（HANDOFF §3.7）；同结论比较必须同线程数"}
    jd(os.path.join(REL, "ENV.json"), o)
    print("ENV.json  python %s  numpy %s  torch %s" % (o["python"], pkgs["numpy"], pkgs["torch"]))


# ---------------------------------------------------------------- MODELS
def models():
    rows = []
    roles = []
    for F in FOLDS:
        roles.append(("JAPI3_m_f%ds0.pt" % F, "main", F))
        roles.append(("JAPI3_rep_m_f%d.pt" % F, "eval_model(R71/R70 评估侧)", F))
        for j in range(4):
            roles.append(("JAPI3_sn_f%di%d.pt" % (F, j), "inner_strict(设计侧)", F))
    for nm, role, F in roles:
        p = os.path.join(DEST, nm)
        if not os.path.exists(p):
            print("  缺失：%s" % nm)
            continue
        meta = {}
        js = p[:-3] + ".json"
        if os.path.exists(js):
            try:
                m = jl(js)
                for k in ("params", "fold", "seed", "epochs", "ablate", "refine", "threads"):
                    if k in m:
                        meta[k] = m[k]
            except Exception:
                pass
        rows.append(entry(p, role, dict(meta, fold=F)))
    o = {"n": len(rows), "params_main": 926889, "arch": "JAPI-V3-I (ionly, refine 0)",
         "grid": "72 区 = 12 行 × 6 列", "files": rows,
         "note": "R71/R72 全部为**零训练**复用；本轮未新增任何权重"}
    jd(os.path.join(REL, "MODEL_INDEX.json"), o)
    print("MODEL_INDEX.json  %d 个权重" % len(rows))


# ---------------------------------------------------------------- DATA
def data():
    import r56_lib as L
    ds = L.Data()
    npz = os.path.join(ROOT, "_data_staging", "R55", "slp_cache.npz")
    folds = {}
    allsub = []
    for F in FOLDS:
        tr, te = ds.folds(5, 0)[F]
        s_te = sorted(int(x) for x in np.unique(ds.sid[te]))
        s_tr = sorted(int(x) for x in np.unique(ds.sid[tr]))
        folds[str(F)] = {"test_subjects": s_te, "train_subjects": s_tr,
                         "n_test_frames": int(len(te)), "n_train_frames": int(len(tr))}
        allsub += s_te
    o = {"dataset": "SLP（卧床压力 → 14 关节），本地缓存 _data_staging/R55/slp_cache.npz",
         "n_records": int(ds.n), "n_subjects": int(len(np.unique(ds.sid))),
         "grid": [192, 84], "regions": [12, 6], "n_regions": 72,
         "joints": 14, "diag_px": 209.57,
         "fold_rule": "SLP.folds(k=5, seed=0)：受试者随机置换后 perm[f::5] 为测试折",
         "folds": folds,
         "subject_coverage": {"n_test_subject_slots": len(allsub),
                              "n_unique": len(set(allsub))},
         "data_sha256": sha(npz) if os.path.exists(npz) else None,
         "data_size": os.path.getsize(npz) if os.path.exists(npz) else None,
         "license_note": "SLP 允许非商业科研使用（项目 55 r24 审计）；本仓库不重新分发原始数据"}
    jd(os.path.join(REL, "DATA_SPLITS.json"), o)
    print("DATA_SPLITS.json  %d 受试者 · 5 折 · 测试折人数 %s"
          % (o["n_subjects"], [len(folds[str(F)]["test_subjects"]) for F in FOLDS]))


# ---------------------------------------------------------------- MANIFEST
CODE_GROUPS = [
    ("主线训练/评估", ["r63_japi3.py", "r63_audit.py", "r63_flip.py", "r63_layout.py"]),
    ("OOF 与选点", ["r65_oof.py", "r66_oof2.py", "r67_sel.py", "r67_final.py"]),
    ("可靠性/扰动（R68–R71）", ["r68_lib.py", "r68_pool.py", "r68_valid.py", "r69_eval.py",
                        "r70_lib.py", "r70_sig.py", "r71_lib.py", "r71_final.py",
                        "r71_pert.py", "r71_fail.py", "r71_alg.py", "r71_alg4.py",
                        "r71_stat.py", "r71_pert_ana.py", "r71_design.py", "r71_ledger.py"]),
    ("R72 新增", ["r72_xdec.py", "r72_xdec_ana.py", "r72_audit.py", "r72_restat.py",
                "r72_pack.py"]),
    ("R75 勘误校验", ["r75_errata.py", "r75_fixed.py"]),
    ("R77 修正与 R77-B", ["r77_sem.py", "r77_prep.py", "r77_measure.py", "r77_contract.py",
                        "r77_stats.py", "r77_c3.py", "r77_models.py", "r77_bench.py",
                        "r77_train.py", "r77_fig.py",
                        "r77b_train.py", "r77b_eval.py", "r77b_dec.py", "r77b_pert.py",
                        "r77b_theory.py", "r77b_gran_transfer.py", "r77b_stats.py"]),
    ("R77-C/D 联合优化、鲁棒、统计、外部验证", [
        "r77c_common.py", "r77c_fast.py", "r77c_pert.py", "r77c_shared.py",
        "r77c_shared_run.py", "r77c_joint.py", "r77c_transfer.py",
        "r77c_iacs.py", "r77c_stats.py", "r77c_bedpress.py",
        "r77c_mlp_pos.py", "r77c_fig.py"]),
]
ART = [
    ("E69_f%d.json", "候选池 + 两端标称/共模（R69，5 折）"),
    ("FIN71_f%d.json", "DiffRob 终验 13 条件（R71，5 折）"),
    ("PERT71_f%d.json", "四类扰动 16 布局（R71，5 折）"),
    ("FAIL71_f%d.json", "真实失效 3 条件（R71，5 折）"),
    ("ALG71.json", "9 方法 × 5 轴同成本竞争"),
    ("ALG71F.json", "失效轴竞争"),
    ("STAT71.json", "平行性/敏感性/MDD-TOST/迁移/可改善空间"),
    ("PERTANA71.json", "四类扰动分解与排序一致性"),
    ("DESIGN71.json", "逆向设计工具定稿表"),
    ("RESTAT72.json", "m 口径纠正后的显著性（R72）"),
    ("AUDIT72.json", "126 项针对性终审（R72）"),
    ("XDEC72_mean.json", "交叉解码器（线性，区均值）全部读数"),
    ("XDEC72_rich.json", "交叉解码器（线性，均值/最大/标准差）全部读数"),
    ("XDEC72_mean_aug2.json", "交叉解码器（区均值 + 训练期随机丢槽增广）"),
    ("XDEC72_mean_aug2_mask.json", "交叉解码器（增广 + 每槽读数指示位）"),
    ("XDEC72_pool.json", "交叉解码器（区内 4×2 分块池化，8 维/区）"),
    ("XDECANA72.json", "交叉解码器分析（R72）"),
    ("THEORY68.json", "MDD/TOST/δ 恒等式"),
    ("KSTAR66.json", "k*(ε) 经验表"),
    ("FINAL67.json", "R67 唯一权威数字源"),
    ("R75MAP.json", "R75 14 通道映射 + 溯源 + 两种校验机制"),
    ("XDECANA77.json", "交叉解码器分析（R77-A 修正 pp 分母；不覆盖 XDECANA72）"),
    ("R77SEM.json", "语义源自检：14 官方名 + 三模式拓扑 + 边分类"),
    ("R77TOPO.json", "Legacy 前向逐位等价 + 独立模式不变性"),
    ("R77PREP.json", "折内预处理与 P1–P8 泄漏审计"),
    ("R77MEAS.json", "五测量算子 + 三比较口径成本表"),
    ("R77CONTRACT.json", "九扰动条件 + 状态分离 + 信息隔离"),
    ("R77RECHECK.json", "已有数据复算：R60 硬上限、逐关节份额、A1–A9"),
    ("R77C3.json", "C3 代数分解 + 形状条件诊断"),
    ("R77BENCH.json", "多粒度 × 多解码器小规模真实前向"),
    ("R77B_TOPO.json", "拓扑 × 归一化受控训练矩阵（L0/L1/A1/I1）"),
    ("R77B_TOPO_SMOKE.json", "拓扑评估单折冒烟（口径自检用，不用于结论）"),
    ("R77B_DECODERS.json", "多粒度 × 多解码器（C-R/C-S 双口径 + 主体配对）"),
    ("R77B_GRAN_TRANSFER.json", "布局迁移：单区价值排序跨粒度一致性"),
    ("R77B_PERT.json", "12 扰动条件（契约合法观测 + 两解码器同读数）"),
    ("R77B_C3.json", "C3 欧氏/平方双口径 + 形状诊断（真实模型）"),
    ("R77B_STATS.json", "统一统计：预定义族 + Holm + 预设容差判等效"),
    ("R77B_CHECKS.json", "口径自检汇总（见 §1 各表）"),
    ("JOINT67.json", "R75 引用的逐关节误差（旧名序，映射见 R75MAP）"),
    ("VALUE65_f0.json", "R75 引用的逐关节价值集中度"),
    ("REGION67.json", "R75 引用的区域→关节亲和（含旧 caveat 原文）"),
    ("THEORY_V3.json", "R75 引用的 T4 骨向分解（旧名序）"),
    ("MECH66.json", "R66 机制诊断：方差/epoch/饱和/交互/跨估计器相关"),
    ("MEAS67.json", "R67 测量噪声强度扫描（σ/位移/逐折）"),
    ("ADD69.json", "R69 可加性分解：A/B/C 分量与 up/dn 方向"),
    ("REG69_f%d.json", "R69 逐折区域→关节亲和与参考集"),
    ("REP69.json", "R69 重复性：τ/λ/k 与噪声地板"),
    ("CTXANA70.json", "R70 上下文分析：次可加曲线、单区统计、残差（F8 机器源）"),
    # ---- R77-C（历史证据，字节未改）----
    ("R77C_JOINT.json", "七方法 × B=12/24 联合优化（历史）"),
    ("R77C_TRANSFER.json", "单区价值/贪心/联合搜索 + 迁移矩阵（历史）"),
    ("R77C_STATS.json", "统计（历史；口径已被 STATS_V2 取代）"),
    ("R77C_IACS.json", "鲁棒优化（历史；其 57–63%/90% 已撤回，不得引用）"),
    ("R77C_BEDPRESS.json", "外部验证（历史，尺度泄漏已修正）"),
    ("R77C_SHARED_POS.json", "SetDecoder 位置通道（历史）"),
    ("R77C_SHARED_CONV.json", "共享解码器收敛诊断（历史）"),
    # ---- R77-D（本轮权威证据）----
    ("R77C_IACS_V2.json", "约束真正进入搜索后的鲁棒优化（6 方法，权威）"),
    ("R77C_BEDPRESS_V2.json", "尺度只由设计训练主体拟合的外部验证（权威）"),
    ("R77C_STATS_V2.json", "双族 Holm + 四象限判定 + 配对差方差（权威）"),
    ("R77C_MLP_POS.json", "位置通道三变体诊断（权威）"),
]


def _py_deps(seed):
    """补全 seed 的本地 import 闭包（只看 _evidence/ 与 p_b/ 下的 .py）。

    R72 定稿时 ASSET_MANIFEST 只登记了 30 个脚本，但其中 5 个依赖
    r55_data / r55_models / r55_sparse / r56_lib / r69_lib —— 缺它们无法运行。
    这里按 import 图自动补齐，避免手工名单再漏。
    """
    local = {}
    for d in (HERE, os.path.join(ROOT, "p_b")):
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if fn.endswith(".py"):
                local.setdefault(fn[:-3], os.path.join(d, fn))
    def _key(q):
        return os.path.normcase(os.path.abspath(q))

    abs_seed = [q if os.path.isabs(q) else os.path.join(ROOT, q) for q in seed]
    have = {_key(q) for q in abs_seed}
    stack = list(abs_seed)
    extra = []
    while stack:
        p = stack.pop()
        try:
            tree = ast.parse(open(p, encoding="utf-8").read())
        except Exception:
            continue
        for n in ast.walk(tree):
            names = []
            if isinstance(n, ast.Import):
                names = [a.name.split(".")[0] for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                names = [n.module.split(".")[0]]
            for nm in names:
                q = local.get(nm)
                if q and _key(q) not in have:
                    have.add(_key(q))
                    stack.append(q)
                    extra.append(q)
    return extra



def _write_asset_md(code, tests, art, docs, path, counts):
    """由清单内容生成人读版 ASSET_MANIFEST.md（逐文件 sha256 仍在 JSON 里）。"""
    ts = time.strftime("%Y-%m-%d")
    L = []
    A = L.append
    A("# ASSET MANIFEST｜交付资产清单")
    A("")
    A("> 本文件由 `_evidence/r72_pack.py` **自动生成**，请勿手改（改了会被下一次生成覆盖）。")
    A("> 机器可读版：`_release/ASSET_MANIFEST.json`（逐文件 sha256）。冲突时以 JSON 为准。")
    A("> 仓库面（每个入仓文件，含历史档案）：`_release/REPO_MANIFEST.json`，由 `tools/build_manifest.py` 生成。")
    A("")
    A("**生成日期**：%s　**版本**：`main`（唯一正式版本）" % ts)
    A("")
    A("| 分组 | 数量 | 含义 |")
    A("|---|---|---|")
    A("| code | %d | 结果脚本与工具（`_evidence/`、`p_b/`、`tools/`） |" % counts["code"])
    A("| tests | %d | 协议测试（`p_b/tests/`） |" % counts["tests"])
    A("| artifacts | %d | 交付产物（`_release/`：图数据、面板、表格、权重索引、划分） |" % counts["artifacts"])
    A("| docs | %d | 交付文档（根目录 + 数据/理论 README） |" % counts["docs"])
    A("| reports | 见 REPO_MANIFEST | 轮次证据报告（`_evidence/R*_RESULTS_*.md`） |")
    A("")
    A("## 校验")
    A("")
    A("```bash")
    A("python tools/verify_release.py          # 交付面 + 仓库面 + 未登记文件")
    A("python tools/verify_release.py --data   # 追加数据缓存 sha256")
    A("```")
    A("")
    A("## 交付文档")
    A("")
    A("| 文件 | 字节 | sha256（前 16） |")
    A("|---|---|---|")
    for e in sorted(docs, key=lambda x: x["path"]):
        A("| `%s` | %d | `%s` |" % (e["path"].replace("\\", "/"), e["size"], e["sha256"][:16]))
    A("")
    A("## 代码")
    A("")
    A("| 组 | 文件 |")
    A("|---|---|")
    groups = {}
    for e in code:
        r = e["path"].replace("\\", "/")
        if r.startswith("tools/"):
            g = "工具"
        elif r.startswith("p_b/"):
            g = "协议/模型"
        else:
            g = "证据脚本"
        groups.setdefault(g, []).append(os.path.basename(r))
    for g in ("协议/模型", "证据脚本", "工具"):
        if g in groups:
            A("| %s | %s |" % (g, ", ".join("`%s`" % x for x in sorted(groups[g]))))
    A("")
    A("## 测试")
    A("")
    A("| 文件 | 字节 | sha256（前 16） |")
    A("|---|---|---|")
    for e in sorted(tests, key=lambda x: x["path"]):
        A("| `%s` | %d | `%s` |" % (e["path"].replace("\\", "/"), e["size"], e["sha256"][:16]))
    A("")
    A("## 交付产物")
    A("")
    A("| 文件 | 角色 | 字节 | sha256（前 16） |")
    A("|---|---|---|---|")
    for e in sorted(art, key=lambda x: x["path"]):
        A("| `%s` | %s | %d | `%s` |" % (e["path"].replace("\\", "/"), e["role"],
                                          e["size"], e["sha256"][:16]))
    A("")
    A("## 不在此清单里的东西")
    A("")
    A("- **历史档案** `_archive/history/`：只在 `REPO_MANIFEST.json` 里，`class=history`，不参与现行交付。")
    A("- **原始数据** `_data_staging/**/*.npz`：许可限制，不入库。")
    A("- **消融权重**（93 个）：只用于复现消融，不属于冻结交付集。")
    A("")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    return path


def manifest():
    code = []
    for grp, files in CODE_GROUPS:
        for nm in files:
            p = os.path.join(HERE, nm)
            if os.path.exists(p):
                code.append(entry(p, grp))
    for p in _py_deps([e["path"] for e in code]):
        code.append(entry(p, "依赖库（被上述脚本 import，R73 补齐）"))
    proto = os.path.join(ROOT, "p_b", "protocol.py")
    code.append(entry(proto, "冻结协议（sha256 不可变）"))
    for nm, role in (("verify_release.py", "交付校验工具"),
                     ("build_manifest.py", "仓库面清单生成"),
                     ("build_figdata.py", "唯一图数据生成（FIGDATA.json）"),
                     ("plot_paper.py", "唯一绘图入口（24 面板 + 表格）")):
        tp = os.path.join(ROOT, "tools", nm)
        if os.path.exists(tp):
            code.append(entry(tp, role))
    prep = os.path.join(ROOT, "_data_staging", "tools", "r32_slp_cache.py")
    if os.path.exists(prep):
        code.append(entry(prep, "SLP 预处理（R74 从项目55逐字节恢复，缺口 D1）"))
    tests = []
    for nm in sorted(os.listdir(os.path.join(ROOT, "p_b", "tests"))):
        if nm.endswith(".py"):
            tests.append(entry(os.path.join(ROOT, "p_b", "tests", nm), "门禁测试"))
    art = []
    for pat, role in ART:
        if "%d" in pat:
            for F in FOLDS:
                p = os.path.join(DEST, pat % F)
                if os.path.exists(p):
                    art.append(entry(p, role))
        else:
            p = os.path.join(DEST, pat)
            if os.path.exists(p):
                art.append(entry(p, role))
    th = os.path.join(ROOT, "theory")
    if os.path.isdir(th):
        for base, dirs, files in os.walk(th):
            dirs.sort()
            for fn in sorted(files):
                p = os.path.join(base, fn)
                r = os.path.relpath(p, th).replace("\\", "/")
                role = ("理论包 T05-C（原始包，SHA256SUMS 内）"
                        if r not in ("README.md",) else "理论包入口（本仓库撰写）")
                art.append(entry(p, role))
    # 发布面：唯一图数据入口 + 版本化图数据 + 面板 + Origin 可读表格
    relfin = os.path.join(REL, "FIGDATA.json")
    if os.path.exists(relfin):
        art.append(entry(relfin, "唯一图数据入口（paper 17 面板 + r77 7 面板，由 build_figdata.py 生成）"))
    rel77c = os.path.join(REL, "FIGDATA77C.json")
    if os.path.exists(rel77c):
        art.append(entry(rel77c, "R77 面板图数据（上游冻结源，每面板带 meta）"))
    figdir = os.path.join(REL, "figures")
    if os.path.isdir(figdir):
        for fn in sorted(os.listdir(figdir)):
            low = fn.lower()
            role = (".svg" if low.endswith(".svg") else
                    ".png" if low.endswith(".png") else
                    ".csv" if low.endswith(".csv") else None)
            if role:
                art.append(entry(os.path.join(figdir, fn),
                                 "交付图快照 %s（%s）" % (fn, role)))
        tabs = os.path.join(figdir, "tables")
        if os.path.isdir(tabs):
            for fn in sorted(os.listdir(tabs)):
                art.append(entry(os.path.join(tabs, fn),
                                 "Origin 可读表格（CSV/TSV）"))
    docs = []
    for nm in ("README.md", "AGENTS.md", "PROJECT_OVERVIEW.md", "ALGORITHM_MASTER.md",
               "VERIFIED_DATA_MASTER.md", "LIMITATIONS_AND_FAILURES.md",
               "REPRODUCIBILITY.md", "PAPER_GUIDE.md", "FIGURE_GUIDE.md",
               "COAUTHOR_GUIDE.md", "HANDOFF.md", "KNOWLEDGE.md", "STATE.md",
               "ERRATA_INDEX.md", "ARCHIVE_INDEX.md", "TASKSPEC_v1.md", "manifest.json",
               os.path.join("theory", "README.md"),
               os.path.join("_data_staging", "README.md"),
               os.path.join("_data_staging", "tools", "README.md")):
        p = os.path.join(ROOT, nm)
        if os.path.exists(p):
            docs.append(entry(p, "交付文档"))
    # ASSET_MANIFEST.md 在 JSON 之前生成，生成后再登记（避免自引用旧哈希）
    md_path = os.path.join(ROOT, "ASSET_MANIFEST.md")
    _write_asset_md(code, tests, art, docs, md_path,
                    {"code": len(code), "tests": len(tests), "artifacts": len(art),
                     "docs": len(docs) + 1, "reports": None})
    if os.path.exists(md_path):
        docs.append(entry(md_path, "资产清单（本文件，由 r72_pack.py 生成）"))
    res = []
    for p in sorted(os.listdir(HERE)):
        if p.startswith("R") and "_RESULTS_2026-" in p and p.endswith(".md"):
            res.append(entry(os.path.join(HERE, p), "轮次报告"))
    o = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "root": rel(ROOT),
         "counts": {"code": len(code), "tests": len(tests), "artifacts": len(art),
                    "docs": len(docs), "reports": len(res)},
         "code": code, "tests": tests, "artifacts": art, "docs": docs, "reports": res,
         "verify": "python -c \"import json,hashlib,os;m=json.load(open('_release/ASSET_MANIFEST.json'));"
                   "[print(f['path'], hashlib.sha256(open(f['path'],'rb').read()).hexdigest()==f['sha256']) "
                   "for g in ('code','tests','artifacts','docs','reports') for f in m[g]]\""}
    jd(REL + "/ASSET_MANIFEST.json", o)
    print("ASSET_MANIFEST.json  代码 %d · 测试 %d · 产物 %d · 文档 %d"
          % (len(code), len(tests), len(art), len(docs)))


# ---------------------------------------------------------------- FIGDATA
def figdata():
    out = {}
    P = jl(os.path.join(DEST, "PERTANA71.json"))
    A = jl(os.path.join(DEST, "ALG71.json"))
    AF = jl(os.path.join(DEST, "ALG71F.json"))
    S = jl(os.path.join(DEST, "STAT71.json"))
    D = jl(os.path.join(DEST, "DESIGN71.json"))
    R = jl(os.path.join(DEST, "RESTAT72.json"))

    # F1 四类扰动的量级（k=12, m=6）
    out["F1_class_magnitude"] = {
        "x": ["whole(移全部)", "partial(移一半,同向)", "zeromean(移一半,净零)", "failure(丢一半)"],
        "y": [P["summary"]["whole"]["mean"], P["summary"]["partial"]["mean"],
              P["summary"]["zeromean"]["mean"], P["summary"]["fail_h"]["mean"]],
        "sd": [P["summary"]["whole"]["sd"], P["summary"]["partial"]["sd"],
               P["summary"]["zeromean"]["sd"], P["summary"]["fail_h"]["sd"]],
        "n": 30, "unit": "%Δ vs 标称", "src": "PERTANA71.json[summary]"}

    # F2 两族风险的散点（whole vs failure，逐布局）
    sc = {"whole": [], "fail": [], "layout": []}
    for r in P.get("rows", []):
        if r.get("whole") is not None and r.get("fail_h") is not None:
            sc["whole"].append(r["whole"])
            sc["fail"].append(r["fail_h"])
            sc["layout"].append(r.get("layout"))
    out["F2_axis_scatter"] = dict(sc, rho=P["order_corr"][P["order_keys"].index("whole")][
        P["order_keys"].index("fail_h")], src="PERTANA71.json[rows/order_corr]")

    # F3 同成本竞争（Δ vs nomopt）
    ax = ["common", "diff_sel", "diff_unseen", "zeromean", "nom"]
    out["F3_algorithm"] = {
        "methods": list(A["method"].keys()),
        "axes": ax,
        "delta": {m: [A["method"][m].get(a) for a in ax] for m in A["method"]},
        "cost_fwd": A.get("cost"),
        "sig": {k: {"mu": v.get("mu"), "mdd": v.get("mdd_re"), "ci": v.get("ci_cluster"),
                    "verdict": R["ALG71"].get(k, {}).get("verdict")}
                for k, v in A["sig"].items() if v.get("se_re") is not None},
        "src": "ALG71.json + RESTAT72.json"}

    # F4 选择-评估耦合
    out["F4_coupling"] = {
        "note": "同一方法在『与选择条件重合』与『未见规则』两列上的差 = 耦合的量",
        "rows": [{"method": m, "diff_sel": A["method"][m].get("diff_sel"),
                  "diff_unseen": A["method"][m].get("diff_unseen")}
                 for m in A["method"]],
        "alt_vs_blk_r": S["parallel"]["alt_vs_blk"]["pearson"],
        "src": "ALG71.json[method] + STAT71.json[parallel]"}

    # F5 设计工具满足率（只画**实测过**的 ε：14 与 16；其余 ε 无逐候选库）
    ks = [e for e in D["eps"] if ("sat%d" % int(e)) in D["rows"][0]]
    out["F5_design_satisfaction"] = {
        "eps": ks,
        "rows": [{"method": r["method"],
                  "sat": [r.get("sat%d" % int(e)) for e in ks]} for r in D["rows"]],
        "note": "ε=12/13/15/18 无逐候选库（需要重新扫候选池），本图不含",
        "src": "DESIGN71.json[rows]"}

    # F6 显著性森林
    out["F6_forest"] = [{"label": k, "mu": v["mu"], "lo": v["ci_cluster"][0],
                         "hi": v["ci_cluster"][1], "mdd": v["mdd_re"],
                         "verdict": R["ALG71"].get(k, {}).get("verdict")}
                        for k, v in A["sig"].items()
                        if v.get("se_re") not in (None, 0) and v.get("ci_cluster")]
    out["F6_forest_fail"] = [{"label": k, "mu": v["mu"], "mdd_m12": v["mdd_re_m12"],
                              "verdict": v["verdict"]}
                             for k, v in R["ALG71F"].items() if not v.get("degenerate")]

    # F7 交叉解码器（若已跑）
    # R77-B：FIGDATA72 必须与 R76 冻结内容逐位一致 ⇒ 只读冻结的 XDECANA72。
    # 新的 pp 口径写到独立的 _release/FIGDATA77.json（见 _evidence/r77_fig.py）。
    xp = os.path.join(DEST, "XDECANA72.json")
    xsrc = "XDECANA72.json"
    if os.path.exists(xp):
        XA = jl(xp)
        out["F7_cross_decoder"] = {
            "magnitude": XA["q1_magnitude"],
            "transfer": XA["q2_transfer"],
            "selection": {k: {m: v.get(m) for m in ("nomopt", "plainrob", "partialrob",
                                                    "failrob", "rob6")}
                          for k, v in XA["q3_selection"].items()},
            "src": xsrc}

    # F8 次可加（来自 R71 §3.3 / MODEL70）
    out["F8_subadditive"] = {
        "m": [2, 3, 6, 11],
        "measured_D": [2.22, 3.14, 5.07, 6.41],
        "first_order_D": [3.10, 4.80, 9.44, 16.99],
        "r2_first_order_D": [0.053, -0.770, -4.849, -19.155],
        "src": "R71_RESULTS §3.3（原始读数 E69/CTXANA70）"}

    # F9 k*(ε)（R66）
    kp = os.path.join(DEST, "KSTAR66.json")
    if os.path.exists(kp):
        out["F9_kstar"] = jl(os.path.join(DEST, "KSTAR66.json"))
    jd(os.path.join(REL, "FIGDATA72.json"), out)
    print("FIGDATA72.json  %d 张图的数据" % len(out))


# ---------------------------------------------------------------- RUNBOOK
def runbook():
    txt = """#!/usr/bin/env bash
# R72 RUNBOOK — 最短复现路径（CPU，零训练）
# 前置：python 3.13 + numpy/torch；数据在 _data_staging/R55/slp_cache.npz；
#       权重在 _evidence/r62_out/（见 _release/MODEL_INDEX.json）。
set -e
cd "$(dirname "$0")/../_evidence"

# 0) 门禁（必须先过）
python -m py_compile r7*.py && (cd ../ && pytest p_b/tests -q)
python - <<'PY'
import hashlib;print(hashlib.sha256(open('../p_b/protocol.py','rb').read()).hexdigest())
PY

# 1) 候选池与两端标称（R69）—— 若已有 E69_f*.json 可跳过
#    python r69_eval.py --folds 0 --ks 4,8,12,16 --threads 5

# 2) DiffRob 终验 / 四类扰动 / 真实失效（R71；每折 408/112/102 次前向）
for f in 0 1 2 3 4; do python -u r71_final.py --fold $f --k 4 --threads 5; done
for f in 0 1 2 3 4; do python -u r71_pert.py  --fold $f --threads 4;     done
for f in 0 1 2 3 4; do python -u r71_fail.py  --fold $f --threads 4;     done

# 3) 汇总（零前向）
python -u r71_alg.py && python -u r71_alg4.py && python -u r71_stat.py
python -u r71_pert_ana.py && python -u r71_design.py

# 4) R72 交叉解码器（零 JAPI 前向，纯线性代数，约 5 分钟）
python -u r72_xdec.py --folds 0,1,2,3,4 --ks 4,8,12 --feats mean
python -u r72_xdec.py --folds 0,1,2,3,4 --ks 4,8,12 --feats rich
python -u r72_xdec_ana.py

# 5) R72 终审与口径纠正
python -u r72_restat.py && python -u r72_audit.py

# 6) 资产清单（重新生成 sha256）
python -u r72_pack.py
"""
    p = os.path.join(REL, "RUNBOOK.sh")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    print("RUNBOOK.sh")


def main():
    os.makedirs(REL, exist_ok=True)
    env()
    models()
    data()
    manifest()
    figdata()
    runbook()
    print("\n_release/ 就绪")


if __name__ == "__main__":
    main()
