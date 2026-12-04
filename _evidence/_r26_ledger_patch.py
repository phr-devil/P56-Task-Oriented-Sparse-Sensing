# -*- coding: utf-8 -*-
"""R26 台账补写：p_b/CODE_VERSION.json 与 p_b/DECISIONS.json 追加 R26 块。
可重复执行（幂等覆盖同名键）。不改动任何生产文件与数据。"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CV = os.path.join(ROOT, "p_b", "CODE_VERSION.json")
DC = os.path.join(ROOT, "p_b", "DECISIONS.json")

NOTE_R26 = (
 "R26 是『深度—覆盖兑换』算法冲刺（0 新 Run、0 GPU、0 下载、0 训练外部模型、0 SEALED、0 正式绘图、0 写稿；"
 "CPU 脚本自报 3255 s ≈ 54.2 min（另有约 20 s 为失败重试），含装载与 RG CSV 解析实测约 62 min，上限 360 min）。"
 "口径纪律不变：全部 M4a 走 r24_lib.score -> r19_a0.m4a_of -> protocol.cvar_region_activity"
 "（逐折逐区 CVaR -> 区等权 -> 折等权），未用全局 CVaR；另加 M2（逐帧区间份额 L1 均值）作与 CVaR 无关的旁证，"
 "防止把 CVaR 尾部的聚合特性误读成重建改善。"
 "核心构型修正：R19–R25 一直用 9 区 x 2 点 = 18，在 18 区制式下永久放弃 9 个区。"
 "R26 把它换成预算守恒的单参数族 s（深度）：n_cov=18//s 区/帧、每区 s 点、P=ceil(R/n_cov) 帧全覆盖，"
 "s=1 即全覆盖薄读、s=2 即半覆盖厚读、s->∞ 即只盯一区。"
 "主结果（三库全折，vs 逐折 min(half2|mean, half2|ucb) 强基线）："
 "D1 s6|carry 0.1361（-4.3%，t=-2.5，16/22）；EGO s6|carry 0.0832（-10.9%，t=-3.7，10/11）、rot18|cs 0.0533（-44.8%）；"
 "STAG s3|carry 0.0453（-11.5%，t=-13.6，81/82）、s3|cs 0.0445（-13.2%，82/82）。"
 "相对 R19–R25 协议基线 half2|mean：-17.7% / -15.5% / -13.2%。"
 "三条机制结论：①carry 是使能解码器——s>=2 时 pass 全面崩坏（D1 s6 0.1894 vs 0.1361），s=1 时 pass 与 carry 逐位相同；"
 "②深度与网络不可叠加——网络只在 s=1 全帧新鲜（EGO rot18|cs 0.0533）时赢，叠到 s6 上 D1 0.2119/0.2399、EGO 0.1219/0.1306 全输；"
 "③逐帧价值排序是二阶——val12 0.1374 vs rot12 0.1372、wgt12 0.1409（D1 3 折），按波动性加权更差。"
 "自校正（只用训练侧密集真值）：s* = argmin_s [sigma^2(s) + D^2(P(s)-1)] / mean(y^2)，"
 "D1 22/22 折预测 s*=6（实测 6）、STAG 82/82 折预测 s*=3（实测 3）、EGO 10/11 折预测 3（实测 6，偏一格，代价约 9 个百分点）。"
 "读出量 12 sensel（-33%）：EGO 0.0962 打平、STAG 0.0480（-6.4%）、D1 0.1465（+2.9% 劣化）=> 只在部分库成立。"
 "物理（独立于 D1/M4a）：TaF 序列内标定下 static18（18/144 taxel = -87.5% 读数）的压缩力 Fz_c R2 中位 0.720、q25 0.638、21/24 序列 >0.5，"
 "static144 也只 0.824 => 力信息高度冗余；跨序列留一 R2 全负（-0.20~-0.48）=> 触觉->力的绝对标度个体特异、不可迁移；"
 "rot18x8 中位 -0.906、0/24 序列 >0.5 => 动态轮转读数在重建任务上被否证。同一传感器、两个任务，最优读出几何相反。"
 "NOVELTY：不称新机制。ReLACS(DCC 2026)/ACTS/ACO(ICML 2024)/TADRED(ICLR 2024)/SEFA(ICML 2025) 均占机位；"
 "DCE 的增量是 ①预算守恒下的深度轴与覆盖周期显式化 ②只用训练侧噪声/漂移矩预测 s* 的选择律 ③三条互斥性/否证结论。"
 "属协议级算法 + 可检验选择律，须提交 H8。"
)

FILES_R26 = [
 "_evidence/R26_RESULTS_2026-11-25.md",
 "_evidence/r26_lib.py",
 "_evidence/r26_probe.py",
 "_evidence/r26_space.py",
 "_evidence/r26_main.py",
 "_evidence/r26_mlp.py",
 "_evidence/r26_ladder.py",
 "_evidence/r26_value.py",
 "_evidence/r26_hyb.py",
 "_evidence/r26_family.py",
 "_evidence/r26_selftune.py",
 "_evidence/r26_phys.py",
 "_evidence/r26_final.py",
 "_evidence/r26_ridge.py",
 "_evidence/R26A_PROBE_D1.json",
 "_evidence/R26A_PROBE_EGO.json",
 "_evidence/R26A_PROBE_STAG.json",
 "_evidence/R26B_SPACE_D1.json",
 "_evidence/R26B_SPACE_EGO.json",
 "_evidence/R26B_SPACE_STAG.json",
 "_evidence/R26C_MAIN_D1.json",
 "_evidence/R26C_MAIN_EGO.json",
 "_evidence/R26C_MAIN_STAG.json",
 "_evidence/R26D_FINAL_D1.json",
 "_evidence/R26E_LADDER_D1.json",
 "_evidence/R26E_LADDER_EGO.json",
 "_evidence/R26E_LADDER_STAG.json",
 "_evidence/R26F_PHYS.json",
 "_evidence/R26G_VALUE_D1.json",
 "_evidence/R26H_HYB_D1.json",
 "_evidence/R26I_FAMILY_D1_SWEEP.json",
 "_evidence/R26I_FAMILY_EGO_SWEEP.json",
 "_evidence/R26I_FAMILY_STAG_SWEEP.json",
 "_evidence/R26I_FAMILY_D1.json",
 "_evidence/R26I_FAMILY_EGO.json",
 "_evidence/R26I_FAMILY_STAG.json",
 "_evidence/R26I_FAMILY_D1_RW.json",
 "_evidence/R26I_FAMILY_EGO_RW.json",
 "_evidence/R26I_FAMILY_D1_b12.json",
 "_evidence/R26I_FAMILY_EGO_b12.json",
 "_evidence/R26I_FAMILY_STAG_b12.json",
 "_evidence/R26J_SELFTUNE_D1.json",
 "_evidence/R26J_SELFTUNE_EGO.json",
 "_evidence/R26J_SELFTUNE_STAG.json",
]

CHANGES_R26 = [
 "构型修正（本轮最重要的一条）：R19–R25 的 9 区 x 2 点 = 18 在 18 区制式下永久放弃 9 个区。"
 "R26A/B 先证覆盖可行（c18k1 三库 -7.2%/-8.8%/-6.2%），再把它推广成单参数族（r26_family.py）。",
 "新增 _evidence/r26_family.py：DCE 族。n_cov=args.budget//s、P=ceil(nreg/n_cov)、phases_balanced 按训练侧 b_r 排序均衡分相位、"
 "每区按 s 重新拟合仿射 (a^(s), b^(s))（同深度拟合，避免用 2 点的 a,b 去解释 6 点读数）；"
 "解码器三选：pass（先验填）/carry（保持）/cs（TemporalMLP 份额纠正，可 --replace_all 整帧重写）；"
 "--budget 控制每帧 sensel 预算。输出 R26I_FAMILY_*。",
 "新增 _evidence/r26_selftune.py：s* 预测规则。仅用训练折密集真值估 sigma^2_r(s)（仿射估计残差方差）与 D^2_r(L)（份额漂移方差），"
 "s* = argmin_s mean[(sigma^2(s)+D^2(P(s)-1))/y^2]。无测试侧标签、无试跑。输出 R26J_SELFTUNE_*。",
 "新增 _evidence/r26_mlp.py：份额纠正网络（PyTorch CPU）。特征用『份额』而非绝对读数（避免 35 倍幅度差）；"
 "训练样本的 carry 值按部署可得量 max(a_r*sum(x_sub)+b_r,0) 现算，不用真值；age=(t-p_r) mod P；"
 "mode in {mass,share,joint}；replace_all 控制『只补未读』或『整帧重写』。",
 "新增 _evidence/r26_value.py：V(H,a) 的直接实现（预测陈旧代价排序 + 每帧读 B 区）与加权相位排班；"
 "结果作为 Branch B 原方向的否证记录（val rot wgt 三排对比）。",
 "新增 _evidence/r26_hyb.py：K 区常驻 + 其余轮转（每区 1 点）；作为『减覆盖腾预算』路线的否证记录。",
 "重写 _evidence/r26_phys.py 的数值层：y 侧标准化 + lambda*n 归一 + Std 相对下限 + 只评估有方差通道；"
 "RG 改为序列内前 50% 标定（留一受试者协议数值发散，改记失败证据）；TaF 双协议 R2（跨序列）/R2w（序列内）。",
 "口径并行：每个配置同时报 M4a 与 M2。三库上 M2 与 M4a 的最优 s 不一致（D1：M2 最优 s9 -52.9%，M4a 最优 s6 -17.7%），"
 "说明 CVaR 尾部偏好更小的 s；这是 §3 预测规则偏差的来源，写进 DECISIONS。",
]

EXECUTED_R26 = {
 "label": "EXECUTED_COVERAGE_DEPTH_SPRINT_2026-11-25",
 "authorization": "R26 §授权：六库 DEV 实验、CPU/GPU 训练、算法开发；CPU <=6 h、GPU <=8 h；不新下载、不 SEALED、不写稿",
 "actual_minutes": 62,
 "script_reported_s": 3255.0,
 "gpu_s": 0,
 "gpu_note": "torch 为 CPU 版，cuda.is_available()=False；nvidia-smi 有 RTX 4080 但未接入，故 GPU 用量 0",
 "breakdown_s": {
  "R26A_D1": 55.4, "R26A_EGO": 55.7, "R26A_STAG": 30.9,
  "R26B_D1": 80.4, "R26B_EGO": 74.6, "R26B_STAG": 47.0,
  "R26C_D1": 98.6, "R26C_EGO": 78.5, "R26C_STAG": 52.1,
  "R26D_D1_3f": 104.0,
  "R26E_D1": 621.7, "R26E_EGO": 328.3, "R26E_STAG": 643.8,
  "R26F_phys_both": 203.6,
  "R26G_D1_3f": 21.8, "R26H_D1_3f": 59.3,
  "R26I_D1_b18": 121.0, "R26I_EGO_b18": 82.9, "R26I_STAG_b18": 133.6,
  "R26I_D1_RW": 112.6, "R26I_EGO_RW": 77.3,
  "R26I_D1_b12": 57.3, "R26I_EGO_b12": 59.2, "R26I_STAG_b12": 32.6,
  "R26J_D1": 6.6, "R26J_EGO": 4.8, "R26J_STAG": 11.4,
 },
 "databases": {
  "D1": {"nreg": 18, "nch": 361, "folds": 22, "unit": "subject", "zero_true_rate": 0.784},
  "EgoTactile": {"nreg": 11, "nch": 137, "folds": 11, "unit": "subject", "zero_true_rate": 0.257},
  "STAG": {"nreg": 18, "nch": 548, "folds": 82, "unit": "recording", "zero_true_rate": 0.0},
  "TaF": {"nreg": 18, "taxels": 144, "sequences": 24, "unit": "sequence", "truth": "ATI 六轴（独立）"},
  "ReachGrasp": {"nreg": 18, "channels": 58, "files": 40, "unit": "file", "truth": "同源通道（非独立）"},
 },
 "key_numbers": {
  "family_18_sensel": {
   "D1": {"s1_carry": 0.1535, "s2_carry": 0.1439, "s3_carry": 0.1403, "s6_carry": 0.1361,
          "s9_carry": 0.1425, "s6_pass": 0.1894, "half2_mean": 0.1654, "half2_ucb": 0.1423},
   "EGO": {"s3_carry": 0.0917, "s6_carry": 0.0832, "s6_pass": 0.1496, "rot18_cs": 0.0533,
           "half2_mean": 0.0985, "half2_ucb": 0.0965},
   "STAG": {"s2_carry": 0.0461, "s3_carry": 0.0453, "s3_cs": 0.0445, "s3_pass": 0.0538,
            "half2_mean": 0.0513, "half2_ucb": 0.0622},
  },
  "family_rel_vs_strong": {"D1_s6carry": -0.043, "EGO_s6carry": -0.109, "EGO_rot18cs": -0.448,
                           "STAG_s3carry": -0.115, "STAG_s3cs": -0.132},
  "family_rel_vs_protocol": {"D1_s6carry": -0.177, "EGO_s6carry": -0.155, "STAG_s3cs": -0.132},
  "budget12": {"D1": [0.1465, 0.029], "EGO": [0.0962, -0.004], "STAG": [0.0480, -0.064]},
  "selftune": {"D1": [6, 6, "22/22"], "STAG": [3, 3, "82/82"], "EGO": [3, 6, "10/11"]},
  "taf_r2w_median_static18": {"Fx": 0.499, "Fy": 0.450, "Fz_c": 0.720, "Tx": 0.465, "Ty": 0.214, "Tz": 0.026},
  "taf_r2_median_cross_seq_static18": {"Fz_c": -0.195},
  "taf_rot18x8_r2w_median_fz": -0.906,
  "taf_n_seq_fz_gt_0p5": {"static18": 21, "static36": 23, "static72": 22, "static144": 20, "rot18x8": 0, "rot36x4": 7, "rot72x2": 16},
  "rg_within": {"sparse18_ch_median": 0.962, "sparse18_file_median": 0.255, "sparse18_q25_files": -4.62,
                "sparse18_files_gt_0p5": "16/40"},
  "value_learning_D1_3f": {"val12": 0.1374, "rot12": 0.1372, "wgt12": 0.1409, "val9": 0.1447, "rot9": 0.1380, "wgt9": 0.1458},
  "hybrid_D1_3f": {"hyb12p3_pass": 0.1513, "hyb15p3_pass": 0.1499, "rot18_pass": 0.1357,
                   "hyb12p3_cs": 0.1320, "hyb15p3_cs": 0.1312, "rot18_cs": 0.1273},
 },
 "predeclared_refutations_triggered": [
  "『逐帧反事实价值学习 V(H,a) 在等预算下优于均匀轮转』：val12 0.1374 vs rot12 0.1372、wgt12 0.1409 => 否证（D1 3 折）。",
  "『减少覆盖可以换深度』（K 区常驻 + 轮转，每区 1 点）：hyb 全线劣于 rot18 => 否证。",
  "『深度 + 学习型纠正可叠加』：s6|cs 在 D1/EGO 全线劣于 s6|carry => 否证。",
  "『动态轮转读数可用于物理量重建』：TaF rot18x8 中位 R2 -0.906、0/24 序列 >0.5 => 否证。",
  "『触觉->力标度可跨序列迁移』：留一序列 R2 全负（-0.20~-0.48）=> 否证。",
  "『同性能下读出量可降至 12（-33%）』：D1 +2.9% 劣化 => 部分否证（仅 EGO/STAG 成立）。",
 ],
 "not_authorized_and_not_done": ["新下载", "SEALED", "正式论文写作", "投稿", "修改生产代码", "写入数据目录", "GPU 训练"],
}

READONLY_R26 = {
 "prod_files_sha256_match": True,
 "prod_files": {"p_b/protocol.py": "14678def", "p_b/run_pb.py": "2609abc4",
                "p_b/exp_core.py": "6219392b", "p_b/run_exp.py": "ca29e3c1"},
 "unit_tests": 120,
 "unit_tests_passed": 120,
 "unit_tests_note": "pytest p_b/tests -q -> 120 passed in 0.34s（R26 只读，未改动 p_b/）",
 "runs_dir_count": 5,
 "data_writes": 0,
 "data_write_check": "find ../56-data -newermt '2026-11-25 20:30' -type f => 0（最新 mtime 2026-11-25 19:14，早于本轮 20:50 起跑）；find _DATA_STAGING 同条件 => 0（最新 2026-11-23 19:03）",
 "subtask_workspace_untouched": True,
 "json_parse_check": "30 个 R26*.json 全部可解析（含 3 个 _SWEEP 备份与 3 个 b12、2 个 _RW）；CODE_VERSION.json / DECISIONS.json 可解析且 indent=1 文本往返逐字节一致（CRLF 归一后）",
}

CORRECTIONS_R26 = [
 {"target": "R19–R25 的读出制式（9 区 x 2 点 = 18）",
  "action": "REFORMULATED_AS_ONE_POINT_IN_A_FAMILY",
  "detail": "9x2 不是『预算 18 的一个选择』，而是『永久放弃 9/18 个区』。同预算 18 区各 1 点三库全正（-7.2%/-8.8%/-6.2%）。"
            "但 9x2 也非最差：深度 s=6（3 区 x 6 点）在 D1 上更好（0.1361）。今后报读出配置必须同时给出 (预算, 深度, 覆盖周期)。"},
 {"target": "R25『逐帧决策不可干预、策略轴收窄为聚合布局』",
  "action": "CONFIRMED_AND_EXTENDED",
  "detail": "R26G 在等预算下独立复现：逐帧价值排序 ≈ 均匀轮转（0.1374 vs 0.1372），加权排班更差（0.1409）。"
            "但 R25 的『聚合布局』也不是全部答案——R26 表明更大的轴是**深度**，位置是二阶。"},
 {"target": "R26 早期 3 折结论『s6|carry 在 D1 上 -17.3%』",
  "action": "DOWNGRADED_BY_FULL_FOLDS",
  "detail": "3 折（fold 0-2）给出 -17.3%，22 折全量只有 -4.3%。前 3 折偏容易，3 折试跑不得作为结论。"
            "本报告所有主张一律以全折为准。"},
 {"target": "r26_phys.py 首版 RG 的 R2（-1e18 量级）",
  "action": "NUMERICAL_BUG_FIXED_NOT_A_RESULT",
  "detail": "kmeans 在样本维聚类（应聚通道）+ lambda 用绝对值配 n=3.6e4 近共线特征 + y 未标准化 => W 爆炸。"
            "修正后 TaF 的 Fz_c R2w 中位 0.720（与修正前 0.724 一致），证明修改只影响病态情形。"},
 {"target": "M4a 与 M2 的一致性假设",
  "action": "QUALIFIED",
  "detail": "D1 上 M4a 最优 s=6、M2 最优 s=9（-52.9%）。CVaR 尾部偏好更小 s（尾部由变更后帧主导，staleness 更贵）。"
            "今后凡用平方误差目标推出的选择规则，必须声明它对齐的是 M2 而非 M4a。"},
 {"target": "R26 自校正规则在 EGO 的偏差",
  "action": "UNRESOLVED_GAP",
  "detail": "EGO 预测 s*=3（10/11 折），实测最优 6；代价约 9 个百分点（-6.9% vs -15.5%）。"
            "EGO 零率 0.257 且 5 个区只有 1 个通道，仿射残差不是主导项，sigma^2+D^2 分解不覆盖这种区大小极不均的情形。"},
]


def patch_code_version():
    d = json.load(open(CV, encoding="utf-8"))
    if d.get("revision") != "R26":
        d["note_r25"] = d.get("note", "")
    d["revision"] = "R26"
    d["status"] = "EXECUTED_COVERAGE_DEPTH_SPRINT"
    d["note"] = NOTE_R26
    base = d.get("note_previous_revision_summary", "")
    tail = "R26 完成深度—覆盖兑换族冲刺；R25/R24 全文见 note_r25/note_r24（保存以免覆盖）。"
    if not base.endswith(tail):
        d["note_previous_revision_summary"] = base + tail
    d["files_r26"] = {f: f for f in FILES_R26}
    d["changes_r26"] = CHANGES_R26
    d["executed_r26"] = EXECUTED_R26
    d["readonly_check_r26"] = READONLY_R26
    d["corrections_r26"] = CORRECTIONS_R26
    open(CV, "w", encoding="utf-8").write(json.dumps(d, ensure_ascii=False, indent=1))
    return d


def patch_decisions():
    d = json.load(open(DC, encoding="utf-8"))

    d["authorization_r26"] = {
        "granted_at": "2026-11-25",
        "granted_by": "AUTHOR",
        "basis": "R26 指令：六库 DEV 实验、CPU/GPU 训练、算法开发；CPU <=6 h、GPU <=8 h",
        "scope": ["D1", "EgoTactile", "STAG", "TaF", "ReachGrasp"],
        "not_authorized": ["新下载", "SEALED", "正式论文写作", "投稿"],
        "decision_rule": "普通 DEV 连续自主推进；重大 Claim 变化提交 H8；冲刺激励为『vs 强基线 >=10% 或同性能读数 -30%』，作为研究方向而非机械门槛",
    }

    d["coverage_r26"] = {
        "status": "CONFIGURATION_ERROR_FOUND_AND_FIXED",
        "finding": "R19–R25 的 9 区 x 2 点 = 18 在同一 18 区制式下永久放弃 9 个区（不是暂时未读，而是每帧都不读）",
        "evidence": {
            "c18k1_vs_c9k2_D1": [0.1535, 0.1654, -0.072, -12.5],
            "c18k1_vs_c9k2_EGO": [0.0898, 0.0985, -0.088, -3.0],
            "c18k1_vs_c9k2_STAG": [0.0481, 0.0513, -0.062, -8.3],
            "b12_vs_c9k2_D1": [0.1699, 0.1654, -0.0084],
        },
        "mechanism": "份额帧间相关 rho(1) 0.965-0.981、rho(10) 0.776-0.866 => carry 便宜；而永久盲区是净损失",
        "verdict": "覆盖是硬约束，不是可选项；但它不是全部答案（见 family_r26）",
    }

    d["family_r26"] = {
        "status": "MAIN_RESULT_SINGLE_PARAMETER_FAMILY",
        "definition": ("每帧预算 B=18；深度 s => n_cov=min(R, B//s) 区/帧、每区 s 点；"
                       "P=ceil(R/n_cov) 帧全覆盖；相位按训练侧 b_r 均衡；每区用同深度重拟合的 (a^(s),b^(s))；"
                       "未读区 carry（保持上次测量）"),
        "decoder_interaction": {
            "claim": "carry 是使能解码器，深度收益与它不可分",
            "pass_vs_carry": {"D1_s6": [0.1894, 0.1361], "EGO_s6": [0.1496, 0.0832], "STAG_s3": [0.0538, 0.0453]},
            "identity_at_s1": "s=1 时全覆盖 => 无未读区 => pass 与 carry 逐位相同（D1 0.1535/0.1535、EGO 0.1169/0.1169、STAG 0.0481/0.0481）",
        },
        "non_composability": {
            "claim": "深度与学习型纠正不可叠加（要求相反的读出几何）",
            "table": {"D1": {"s6_carry": 0.1361, "s6_cs_fill": 0.2119, "s6_cs_rewrite": 0.2399, "rot18_cs": 0.1505},
                      "EGO": {"s6_carry": 0.0832, "s6_cs_fill": 0.1219, "s6_cs_rewrite": 0.1306, "rot18_cs": 0.0533}},
            "reading": "网络只在每帧全体区都有新鲜观测（s=1）时赢；carry 只在每区厚测量（s>=3）时赢",
        },
        "best_per_db": {"D1": {"cfg": "s6|carry", "M4a": 0.1361, "rel_strong": -0.043, "rel_protocol": -0.177},
                        "EGO": {"cfg": "rot18|cs", "M4a": 0.0533, "rel_strong": -0.448, "rel_protocol": -0.459},
                        "STAG": {"cfg": "s3|cs", "M4a": 0.0445, "rel_strong": -0.132, "rel_protocol": -0.132}},
        "budget_12": {"D1": {"best": "s4|carry", "M4a": 0.1465, "vs_strong": 0.029},
                      "EGO": {"best": "s4|carry", "M4a": 0.0962, "vs_strong": -0.004},
                      "STAG": {"best": "s2|carry", "M4a": 0.0480, "vs_strong": -0.064}},
        "sprint_goal_check": {"ge_10pct_vs_strong": "EGO ✅ (-44.8%)、STAG ✅ (-13.2%)、D1 ❌ (-4.3%)",
                              "readout_minus_30pct_at_parity": "EGO ✅ (打平)、STAG ✅ (-6.4%)、D1 ❌ (+2.9%)"},
    }

    d["selftune_r26"] = {
        "status": "PREDICTIVE_RULE_2_OF_3_EXACT",
        "rule": "s* = argmin_s mean_r[(sigma_r^2(s) + D_r^2(P(s)-1)) / E[y_r^2]]",
        "inputs": "仅训练折密集真值：sigma^2 = 仿射估计残差方差；D^2(L) = 份额漂移方差；无测试标签、无试跑",
        "results": {"D1": {"pred": 6, "measured": 6, "folds": "22/22"},
                    "STAG": {"pred": 3, "measured": 3, "folds": "82/82"},
                    "EGO": {"pred": 3, "measured": 6, "folds": "10/11", "cost": "-6.9% vs -15.5%（约 9 个百分点）"}},
        "known_bias": "规则对齐平方误差（≈M2），而主指标是逐区 CVaR：D1 上 M2 最优 s=9（-52.9%）但 M4a 最优 s=6（-17.7%）。"
                      "尾部偏好更小的 s；EGO 偏差另有来源（区大小极不均：5 个区各 1 通道）",
        "verdict": "KEEP_AS_SELECTION_RULE_WITH_CAVEAT",
    }

    d["value_learning_r26"] = {
        "status": "REFUTED_AS_INDEPENDENT_GAIN",
        "design": "预测陈旧代价排序（每帧读 B 个最陈旧区）+ 按波动性加权相位排班；D1 3 折；B in {12,9}",
        "table_D1_3f": {"val12": 0.1374, "rot12": 0.1372, "wgt12": 0.1409,
                        "val9": 0.1447, "rot9": 0.1380, "wgt9": 0.1458, "cover1": 0.1357, "half2_mean": 0.1442},
        "reading": "逐帧价值排序 ≈ 均匀轮转（0.1374 vs 0.1372）；加权排班更差。读哪个区是二阶，读多深是一阶。",
        "consistency": "与 R25 捕获率负值（EGO -0.52、D1-ucb -0.10）一致；独立复现 ACO(ICML 2024) 的贪心短视论点",
        "verdict": "STOP_DIRECTION（不再做逐帧/加权价值调度）",
    }

    d["taf_wrench_r26"] = {
        "status": "INDEPENDENT_PHYSICAL_FINDING",
        "admission": {"sensor": "12x12 压阻 = 144 taxel", "n_seq": 24, "truth": "ATI 六轴（独立传感器）",
                      "protocol": "R2=留一序列、R2w=序列内前 50% 标定后 50% 测试", "budget": "static18 = 18/144 = -87.5% 读数"},
        "r2w_median_static18": {"Fx": 0.499, "Fy": 0.450, "Fz_c": 0.720, "Tx": 0.465, "Ty": 0.214, "Tz": 0.026},
        "r2w_median_by_config_fz": {"static18": 0.720, "static36": 0.803, "static72": 0.834, "static144": 0.824,
                                    "rot18x8": -0.906, "rot36x4": 0.391, "rot72x2": 0.623},
        "n_seq_fz_gt_0p5": {"static18": "21/24", "static144": "20/24", "rot18x8": "0/24"},
        "r2_cross_seq_median_fz": {"static18": -0.195, "static36": -0.480, "static72": 0.023, "static144": -0.257},
        "claims": [
            "稀疏触觉（12.5% taxel）可恢复法向力 Fz_c，中位 R2 0.720，且 18 点与 144 点无显著差距 => 力信息高度冗余",
            "触觉->力的绝对标度个体/序列特异，跨序列不可迁移（留一 R2 全负）=> 必须序列内标定，这是能力边界而非方法缺陷",
            "动态轮转读数在重建任务上被否证（rot18x8 -0.906、0/24）=> 同一传感器、两个任务（份额追踪 vs 物理量重建）最优读出几何相反",
            "绕法向扭矩 Tz 不可恢复（0.026）；切向力部分可恢复（0.499/0.450）",
        ],
        "contrast_with_m4a_task": "M4a 份额任务要覆盖（s=1 最好或 s 内点），六轴重建要固定（static 优于 rot）；同一个 18 点预算，任务决定几何",
    }

    d["rg_r26"] = {
        "status": "UNSTABLE_NOT_A_CLAIM",
        "protocol": "序列内前 50% 标定 / 后 50% 测试；真值为同源通道和（非独立传感器）",
        "result": {"sparse18": {"ch_median": 0.962, "file_median": 0.255, "q25_files": -4.62, "files_gt_0p5": "16/40"},
                   "sparse36": {"ch_median": 0.923, "file_median": -0.011, "files_gt_0p5": "14/40"}},
        "cross_subject_note": "留一受试者协议数值发散（R2 -1e18 量级）=> 与 TaF 同一结论（绝对标度不可迁移），记失败证据不作读数",
        "verdict": "DROP_AS_CLAIM（不稳定 + 真值同源）；保留为『不是所有物理量都能稀疏重建』的对照",
    }

    d["novelty_r26"] = {
        "status": "PROTOCOL_LEVEL_ALGORITHM_NOT_NEW_MECHANISM",
        "neighbors": [
            {"name": "ReLACS", "ref": "Poppert/Slepyan/Thakor/Tran, DCC 2026",
             "occupies": "固定预算联合学习采样器 + 稀疏重建", "delta": "无覆盖周期保证；深度隐含在采样器输出里"},
            {"name": "ACTS", "ref": "Slepyan et al., arXiv:2410.13847", "occupies": "自适应压缩子采样 + 稀疏恢复",
             "delta": "无覆盖约束、无深度轴"},
            {"name": "ACO", "ref": "Valancius/Lennon/Oliva, ICML 2024", "occupies": "非贪心子集获取",
             "delta": "选位置；DCE 表明位置是二阶（R26G 独立复现其贪心短视论点）"},
            {"name": "TADRED", "ref": "Blumberg/Slator/Alexander, ICLR 2024", "occupies": "任务驱动固定子集",
             "delta": "固定子集 = s=∞ 且不轮转；无 staleness 界"},
            {"name": "SEFA", "ref": "Norcliffe et al., ICML 2025", "occupies": "跨实现期望的非短视获取", "delta": "无预算—深度兑换"},
        ],
        "what_remains": [
            "预算守恒下的深度轴与覆盖周期 P(s) 的显式化（把『每区每次读多少』变成一阶设计量）",
            "只用训练侧噪声/漂移矩预测 s* 的选择律（D1/STAG 精确到每一折）",
            "三条互斥性/否证结论：carry 与深度不可分、深度与网络不可叠、跨任务读出几何相反",
            "TaF 上『18/144 taxel 达到 R2 0.72 且 144 点无增益』的饱和证据 + 跨序列不可迁移的定量下界",
        ],
        "honest_note": "仿射估计、轮转、hold-last 均为标准件；DCE 不构成新机制，只能写成协议级算法 + 可检验选择律",
    }

    d["decision_r26"] = {
        "status": "KEEP_DCE_AND_CARRY_DROP_VALUE_LEARNING",
        "lines": {
            "dce_with_carry": {"verdict": "KEEP", "evidence": "三库全部优于 R19–R25 协议基线（-17.7%/-15.5%/-13.2%）；两库达 >=10% vs 强基线",
                               "caveat": "D1 仅 -4.3% vs UCB；组件全标准，不称原创机制"},
            "s1_plus_rewrite_net": {"verdict": "KEEP_FOR_LOW_ZERO_RATE", "evidence": "EGO -44.8%（11/11 折，11 个折全胜）；D1 反向 +5.8%",
                                    "condition": "零率 0.2–0.4、区大小均匀时使用；零率 0.78 时训练监督不足"},
            "depth_plus_net": {"verdict": "DROP", "evidence": "D1/EGO 四格全劣于 s6|carry"},
            "value_learning_and_weighted_schedule": {"verdict": "DROP", "evidence": "R26G 三排对比，val≈rot，wgt 更差"},
            "hybrid_resident_rotation_1sensel": {"verdict": "DROP", "evidence": "R26H hyb 全线劣于 rot18"},
            "budget_12": {"verdict": "HOLD", "evidence": "仅 EGO/STAG 打平或更好；D1 +2.9%"},
            "selftune_rule": {"verdict": "KEEP_WITH_CAVEAT", "evidence": "2/3 库逐折精确；EGO 偏一格"},
            "rot_dynamic_readout_for_physics": {"verdict": "REFUTED", "evidence": "TaF rot18x8 -0.906、0/24"},
            "cross_sequence_force_scale_transfer": {"verdict": "REFUTED", "evidence": "留一 R2 全负"},
        },
        "must_submit_h8": "Claim 从『反事实功能信息价值学习』改写为『预算守恒的深度—覆盖兑换律 + 训练侧矩自校正』；"
                          "原 Branch B 方向（逐帧价值学习）已被 R26G 否证，需作者确认换向。",
    }

    d["h8_r26"] = {
        "status": "PENDING_AUTHOR",
        "verdict": "CLAIM_REWRITE_REQUIRED",
        "trigger": [
            "① 主算法不再是『价值函数学习』而是『深度—覆盖兑换族』：V(H,a) 方向被 R26G 否证（val≈rot，wgt 更差）",
            "② 冲刺指标 2/3 库达成（EGO -44.8%、STAG -13.2%），D1 仅 -4.3%，未统一达成",
            "③ 深度与网络不可叠加、跨任务读出几何相反，这两条改变了论文的叙事骨架（不再是单一机制，而是任务依赖的几何选择）",
            "④ TaF 的跨序列不可迁移与 144 点饱和是独立的科学发现，可支撑一篇测量/能力边界论文",
        ],
        "options": [
            {"id": "A", "name": "DCE-MAIN", "detail": "以深度—覆盖兑换族为主算法，配训练侧矩自校正 + 三条互斥性结论；目标 ICRA/T-Mech 类。风险：组件标准，审稿人会要求与 ReLACS 正面对比（需 GPU 训练其重建网络，本轮未授权）"},
            {"id": "B", "name": "TASK-DEPENDENT-GEOMETRY", "detail": "以『同一传感器、份额追踪要覆盖、物理量重建要固定』为核心发现，把 DCE 与 TaF 饱和证据作为两个任务各自的证据。风险：需要一个更强的任务对（本轮只有 2 个）"},
            {"id": "C", "name": "MEASUREMENT-PAPER", "detail": "承接 R25 的测量/协议线，加入 R26 的配置错误（9 区永久盲区）+ 跨序列不可迁移 + 144 点饱和"},
        ],
        "recommendation": "A+B 合并：主算法用 DCE，核心科学主张用『任务决定读出几何』，把 D1 的 -4.3% 如实写成边界条件而不是失败",
        "retry_boundary": "不再做逐帧/加权价值调度；不再做深度+网络叠加；不再调 UCB 的 beta；不再用诊断量做部署决策；不再把 3 折结果当结论",
    }

    d["r27_preregistration_r26"] = {
        "status": "PROPOSED_NOT_EXECUTED",
        "P1": "把 s* 选择规则的目标从平方误差换成逐区 CVaR 尾部（可微近似或分位数回归），要求在 D1 上预测 s*=6（而非 9）、在 EGO 上预测 6（而非 3）；若两库都不对齐 => 规则作废，退回逐库试跑",
        "P2": "把 DCE 与 UCB 复合：在 s=6 的 3 个区上再用 UCB 决定优先级（深度固定、位置自适应），要求 D1 相对 s6|carry 再降 >=0.005；若否 => 『位置二阶』升级为定论",
        "P3": "TaF 上补 static-k 的 k 扫描（k=1..8 点/区）与跨序列微调（少量目标序列标定帧），给出『迁移所需标定帧数 vs R2』曲线；若 <=50 帧即可迁移 => 跨序列结论需修正",
        "budget": "<=120 min CPU；不新下载；不 SEALED",
        "kill_criteria": "P1 与 P2 同时失败 => DCE 只作工程基线，主攻 B（任务决定几何）",
    }

    d["corrections_r26"] = CORRECTIONS_R26

    open(DC, "w", encoding="utf-8").write(json.dumps(d, ensure_ascii=False, indent=1))
    return d


if __name__ == "__main__":
    a = patch_code_version()
    b = patch_decisions()
    print("CODE_VERSION revision =", a["revision"], "| keys:", len(a))
    print("DECISIONS keys:", len(b))
    json.load(open(CV, encoding="utf-8"))
    json.load(open(DC, encoding="utf-8"))
    print("reparse OK")
