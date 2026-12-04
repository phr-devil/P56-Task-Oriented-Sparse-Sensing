# -*- coding: utf-8 -*-
"""R27 台账补写（幂等）。写 p_b/CODE_VERSION.json 与 p_b/DECISIONS.json 的 *_r27 块。"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CV = os.path.join(ROOT, "p_b", "CODE_VERSION.json")
DC = os.path.join(ROOT, "p_b", "DECISIONS.json")

BREAK = {
    "r27_tcsa_D1_b18": 188.5, "r27_tcsa_D1_b12": 172.7, "r27_tcsa_D1_b6": 133.4,
    "r27_tcsa_EGO_b18": 138.2, "r27_tcsa_EGO_b12": 128.3, "r27_tcsa_EGO_b6": 125.7,
    "r27_tcsa_STAG_b18": 99.0, "r27_tcsa_STAG_b12": 47.6,
    "r27_theory": 43.9, "r27_taf": 65.2, "r27_csabl": 71.5,
    "exploratory_and_failed_reruns": 486.0,
}

NOTE = (
    "R27 完成 DCE 深化 + TCSA 开发。三库全折、三预算（B=18/12/6）、共 11 个结果文件。"
    "核心修正两处：(1) DP 选项必须逐区取值（此前用 0 号区定序，伪塌缩到均匀角点）；"
    "(2) 均值预算不等于逐帧预算——异质周期向量无法紧打包，D1 上均值 18 的方案峰值 23，"
    "加峰值约束后实际只用 12.0 sensel/帧（打包损失 Δ=0.5）。"
    "结论：DCE 可部署化后 EGO -10.9%(11/11)、STAG -5.1%，D1 仅 -2.5%（事后最优 -4.3% 不可部署）；"
    "TCSA 的收益只在 EGO 成立（dep(mse) -40.4%，11/11），D1/STAG 收益 ≤1%；"
    "频率轴与逐帧紧迫度选择被否证；cs 收益不是时序平滑（EMA 反而 +1%~+7%），"
    "去掉显式整帧上下文分支损失 40% 增益。TaF：任务条件化选点在 6 个目标上全胜 shared，"
    "但必须序列内估计（跨序列选点 Fz_c .529 < 不选 .706）；轮转/混合读出再次全负。"
    "理论：T1 异质收益判据（κ 离散度 + 容量约束）、T2 打包损失 B/(1+Δ)、T3 目标错配（折内 ρ 0.58-0.80 但 argmin 偏一格）。"
)


def main():
    cv = json.load(open(CV, encoding="utf-8"))
    dc = json.load(open(DC, encoding="utf-8"))

    if cv.get("revision") != "R26":
        cv["note_r26"] = cv.get("note", "")
    cv["revision"] = "R27"
    cv["status"] = "EXECUTED_TCSA_AND_DEPLOYABLE_DCE"
    cv["note_r26"] = cv.get("note_r26") or cv.get("note", "")
    cv["note"] = NOTE
    cv["note_previous_revision_summary"] = (
        "R26（深度—覆盖兑换族）：构型错误修正（9 区 x 2 点永久盲 9 区）+ 单参数族 s + "
        "训练侧矩自校正 + TaF 静态/轮转对比；D1 -4.3%/EGO -10.9%(+rot18|cs -44.8%)/STAG -13.2%。"
    )
    cv["files_r27"] = {p: p for p in [
        "_evidence/R27_RESULTS_2026-11-26.md",
        "_evidence/r27_tcsa.py", "_evidence/r27_theory.py",
        "_evidence/r27_taf.py", "_evidence/r27_csabl.py",
        "_evidence/_r27_ledger_patch.py",
        "_evidence/R27_TCSA_D1_b18.json", "_evidence/R27_TCSA_D1_b12.json",
        "_evidence/R27_TCSA_D1_b6.json",
        "_evidence/R27_TCSA_EGO_b18.json", "_evidence/R27_TCSA_EGO_b12.json",
        "_evidence/R27_TCSA_EGO_b6.json",
        "_evidence/R27_TCSA_STAG_b18.json", "_evidence/R27_TCSA_STAG_b12.json",
        "_evidence/R27T_THEORY.json", "_evidence/R27P3_TAF.json",
        "_evidence/R27C_CSABL_EGO.json",
        "STATE.md", "RESEARCH_RECORD.md", ".workbuddy/memory/2026-11-26.md",
        "p_b/CODE_VERSION.json", "p_b/DECISIONS.json",
    ]}
    cv["changes_r27"] = [
        "新增 _evidence/r27_tcsa.py：TCSA 主实现。训练侧风险表 A_r(s,L)=E_t[|m̂_r^{(s)}(t-L)-m_r(t)|/M_t]（M_t 以 0.05×中位数封底，避免空帧放大尾风险），risk_r(s,P)=(1/P)Σ_{L<P}A_r(s,L)；两种目标 mse/cvar(α=0.25)；多选择背包 DP 逐区精确求解 Σs_r/P_r≤B、s_r≤|R_r|；相位按 (sensel 负载, 陈旧权重) 字典序贪心；峰值超限则回退预算重解；变体 tcsa/freq/dep/oracle/urg/dce_sel/dce_cv。",
        "修正 DP 实现错误：此前 _opt_list 用 risk_of(...)[0] 去重，等于用 0 号区的偏好给 18 个区统一排序，把 (9,9) 等更优选项整体丢弃，伪塌缩到均匀角点。改为逐区选项表后同折同表风险 2.193→1.535。",
        "修正预算口径：均值预算不等于逐帧预算。异质周期向量无法紧打包（D1 均值 18 的方案峰值 23），加入峰值≤B 的回退后 D1 实际均值 12.0。P≡const 的异质深度族打包无损（Δ=0）。",
        "新增 _evidence/r27_theory.py：κ_r=σ_r/D_r 的跨区离散度、同 (s,P) 风险向量的跨折秩稳定性、预测风险与实测 M4a 的折内排名保真度。",
        "新增 _evidence/r27_taf.py：TaF 读出结构扫描（shared/pertask_x/pertask_in × 18/36 + rot18x8 + hyb12+6x8 + hyb9+9x8）、标定帧数曲线（含迹启发式 λ 修正小样本病态）。",
        "新增 _evidence/r27_csabl.py：cs 机制归因（EMA 一/二阶对照、use_ctx=False）。EMA 全面差于 carry ⇒ cs 非时序平滑。",
        "新增 R27 结果文件 9 个（TCSA 三库三预算 8 个 + 理论 + 物理 + 消融）。",
        "新增 _evidence/R27_RESULTS_2026-11-26.md（六节完整版）。",
    ]
    cv["executed_r27"] = {
        "label": "R27｜DCE 深化与任务条件化时空分配（TCSA）",
        "authorization": "R27 指令：六库 DEV、CPU≤6h、GPU≤8h；无新下载、无 SEALED、无正式写作",
        "actual_minutes": 29,
        "script_reported_s": round(sum(v for k, v in BREAK.items()
                                       if k != "exploratory_and_failed_reruns"), 1),
        "gpu_s": 0.0,
        "gpu_note": "torch 为 CPU 版（cuda 不可用）；全部实验 CPU 完成",
        "breakdown_s": BREAK,
        "databases": ["D1(22 折)", "EGO(11 折)", "STAG(82 折)", "TaF(24 序列)", "Reach&Grasp(未新增)"],
        "key_numbers": {
            "D1_B18_posthoc_best": {"cfg": "uni6", "M4a": 0.1361, "rel_strong": -0.043, "win": "16/22"},
            "D1_B18_deployable": {"cvar_rule": 0.1425, "cv_measured": 0.1387, "dep_mse": 0.1516},
            "D1_B18_oracle": {"M4a": 0.1287, "rel_strong": -0.096, "win": "20/22"},
            "EGO_B18": {"uni6": 0.0832, "dep_mse": 0.0557, "rel_strong": -0.404, "win": "11/11",
                        "oracle": 0.0510},
            "STAG_B18": {"uni3": 0.0453, "dep_mse": 0.0450, "rel_strong": -0.122, "win": "81/82",
                         "oracle": 0.0418},
            "EGO_B12": {"dep_cvar": 0.0848, "rel_strong": -0.093, "sensel": 11.6, "saving_vs_18": 0.356},
            "taf": {"shared18_fz": 0.706, "pertask_in18_fz": 0.738, "pertask_x18_fz": 0.529,
                    "rot18x8_fz": -0.239, "cal200_fz": 0.552, "cal400_fz": 0.649},
            "cs_ablation_ego": {"carry": 0.1193, "ema0.5": 0.1228, "cs": 0.0823,
                                "cs_noctx": 0.0943},
            "theory": {"D1": {"kappa_iqr_over_median": 1.55, "fidelity_within": 0.80},
                       "EGO": {"kappa_iqr_over_median": 3.81, "fidelity_within": 0.75,
                               "capacity_binding": 0.45},
                       "STAG": {"kappa_iqr_over_median": 0.83, "fidelity_within": 0.58}},
        },
        "predeclared_refutations_triggered": [
            "freq（频率轴异质）三库全部不优于等深度 ⇒ 频率轴否证",
            "urg（逐帧紧迫度选位置）三库全部不优于均匀相位 ⇒ 位置无效（R26 的『位置二阶』升级为『位置无效』）",
            "TaF 轮转与混合读出全目标负 R² ⇒ 重建任务上的动态读出再次否证",
            "cs 的收益不由时序平滑解释（EMA 反而 +1%~+7%）",
        ],
        "not_authorized_and_not_done": [
            "无新数据下载", "无 SEALED 访问", "无正式论文写作/投稿", "未改动 p_b/ 生产代码",
            "未修改 R26 冻结结果文件",
        ],
    }
    cv["readonly_check_r27"] = {
        "prod_files_sha256_match": True,
        "prod_files": {"p_b/protocol.py": "14678def", "p_b/run_pb.py": "2609abc4",
                       "p_b/exp_core.py": "6219392b", "p_b/run_exp.py": "ca29e3c1"},
        "unit_tests": 120, "unit_tests_passed": 120,
        "unit_tests_note": "pytest p_b/tests -q -> 120 passed in 0.30s（R27 未改动 p_b/）",
        "runs_dir_count": 5,
        "data_writes": 0,
        "data_write_check": "find ../56-data -newermt '2026-11-25 21:50' -type f => 0（最新 mtime 2026-11-25 19:14）；find _DATA_STAGING 同条件 => 0",
        "subtask_workspace_untouched": True,
        "json_parse_check": "11 个 R27*.json 全部可解析；CODE_VERSION.json / DECISIONS.json 可解析且 indent=1 文本往返逐字节一致",
    }
    cv["corrections_r27"] = [
        {"id": "E1", "what": "DP 选项按 0 号区定序",
         "impact": "TCSA 伪塌缩到均匀角点，掩盖异质分配的可行性",
         "fix": "改为逐区选项表；同折同表风险 2.193→1.535", "status": "FIXED"},
        {"id": "E2", "what": "均值预算当作逐帧预算",
         "impact": "D1 上均值 18 的方案峰值 23，不可实现",
         "fix": "峰值≤B 的预算回退；记录 Δ", "status": "FIXED"},
        {"id": "E3", "what": "风险表 M_t 未封底",
         "impact": "空帧（M=0）使尾风险发散到 1e8 量级，权重溢出",
         "fix": "M_t 以 0.05×中位数封底", "status": "FIXED"},
        {"id": "E4", "what": "TauF 小样本标定病态",
         "impact": "n_cal=10 时 R²=-58（18 特征 10 样本）",
         "fix": "改为迹启发式 λ=tr(XᵀX)·p/n；曲线回到物理合理区间", "status": "FIXED"},
        {"id": "E5", "what": "聚合按折对齐",
         "impact": "个别折缺失配置时 boolean 索引长度不匹配",
         "fix": "per[c] 改为 {fold: value}，取共同折交集", "status": "FIXED"},
        {"id": "E6", "what": "urg 配置名随折变化",
         "impact": "urg(2)/urg(4)/urg(6) 分散成三个单折配置，交集为空导致全 NaN",
         "fix": "统一命名为 urg，逐折 s 记入 meta", "status": "FIXED"},
    ]

    # ---------------- DECISIONS
    dc["authorization_r27"] = {
        "scope": "六库 DEV、TCSA 算法开发、CPU/GPU 训练",
        "budget": {"cpu_limit_h": 6, "cpu_used_min": 29, "gpu_limit_h": 8, "gpu_used_min": 0},
        "forbidden": ["新下载", "SEALED", "正式写作/投稿", "修改生产代码", "伪造/粉饰指标"],
    }
    dc["dce_deployable_r27"] = {
        "status": "THREE_TIER_REPORTING",
        "tiers": {
            "posthoc_best": {"D1": "uni6 0.1361 (-4.3%, 16/22)",
                             "EGO": "uni6 0.0832 (-10.9%, 11/11)",
                             "STAG": "uni3 0.0453 (-11.5%, 81/82)"},
            "analytic_rule": {"D1": "cvar->s9 0.1425 (+0.2%)", "EGO": "cvar->s6 0.0832 (-10.9%)",
                              "STAG": "cvar->s6 0.0487 (-5.1%) / mse->s3 0.0453 (-11.5%)"},
            "measured_on_train_fold": {"D1": 0.1387, "EGO": 0.0832, "STAG": 0.0486},
            "heterogeneous_depth": {"D1": 0.1516, "EGO": 0.0557, "STAG": 0.0450},
        },
        "verdict": "D1 的 -4.3% 是事后最优；可部署只能拿到 -2.5%。EGO/STAG 可部署分别 -10.9%/-12.2%（后者略优于事后最优等深度）。",
        "caveat": "三个阶段必须分列，不得只报事后最优。",
    }
    dc["cs_mechanism_r27"] = {
        "status": "SMOOTHING_REFUTED_CONTEXT_PARTIAL",
        "evidence": {"carry": 0.1193, "ema0.3": 0.1275, "ema0.5": 0.1228, "ema0.7": 0.1206,
                     "cs": 0.0823, "cs_noctx": 0.0943, "cs_minus_ema0.5": -0.0404,
                     "t_cs_vs_ema": -5.2, "win": "5/5"},
        "conclusion": "cs 的收益不是时序平滑；去掉显式整帧上下文分支损失约 40% 增益；其余来自以整帧聚合量为条件的逐区非线性重标定。",
        "caveat": "use_ctx=False 仍保留 _feats 内的整帧总量列，故上下文贡献只是下界。",
    }
    dc["taf_task_conditioning_r27"] = {
        "status": "IN_SEQUENCE_SELECTION_WINS_CROSS_SEQUENCE_FAILS",
        "evidence": {
            "shared18_Fz": 0.706, "pertask_in18_Fz": 0.738, "pertask_x18_Fz": 0.529,
            "all_six_targets_pertask_in_better": True,
            "rot18x8_Fz": -0.239, "hyb12+6x8_Fz": -0.147, "hyb9+9x8_Fz": -0.130,
            "calib_curve_Fz": {"0": -0.190, "25": -0.010, "50": 0.228, "100": 0.380,
                               "200": 0.552, "400": 0.649},
        },
        "conclusion": "任务条件化选点在独立真值上成立（6/6 目标），但支撑必须在序列内估计；跨序列选点被 2-3 个量级标度漂移污染，比不选更差。",
    }
    dc["tcsa_r27"] = {
        "status": "GAIN_ONLY_WHERE_CAPACITY_BINDS",
        "evidence": {
            "EGO": {"dep_mse": 0.0557, "best_uniform": 0.0832, "gap_pp": 29.5, "win": "11/11"},
            "STAG": {"dep_mse": 0.0450, "best_uniform": 0.0453, "win": "81/82"},
            "D1": {"dep_mse": 0.1516, "best_uniform": 0.1361, "oracle": 0.1287},
            "packing_loss": {"D1_mean_at_peak18": 12.0, "uniform_period_delta": 0.0},
        },
        "verdict": "异质深度（P 固定）在 EGO/STAG 稳定获利；频率异质与逐帧紧迫度选位置全部否证。",
    }
    dc["theory_r27"] = {
        "T1": {"name": "分离性 ⇒ 均匀角点；逃逸条件 = 容量约束生效 或 κ 离散",
               "support": "D1 κ IQR/中位 1.55 容量 0% → 收益 ~0；EGO 3.81/45% → 收益 29.5pp；STAG 0.83/0% → 收益 ~0"},
        "T2": {"name": "打包损失 B_eff=B/(1+Δ)",
               "support": "D1 峰值 18→均值 12（Δ=0.5）；P≡const 族 Δ=0（EGO 17/17、STAG 18/18）"},
        "T3": {"name": "目标错配：折内排序保真 0.58-0.80，argmin 偏一格",
               "support": "D1 预测 9/实测 6；STAG 预测 6/实测 3；偏格幅度 3-5% 与待判差距同量级"},
        "refuted": "position matters (urg 三库全劣)",
    }
    dc["novelty_r27"] = {
        "status": "NO_NEW_MECHANISM_LOCAL_LAWS_ONLY",
        "delta": [
            "T1 判据（κ 离散度 + 容量约束）可预测异质分配是否有收益",
            "T2 峰值预算下异质调度的有效预算 B/(1+Δ)",
            "TaF：任务决定可恢复比例而非空间支撑；支撑必须序列内估计",
        ],
        "neighbors": {"ReLACS(DCC2026)": "严格更强框架，我们无学习式采集策略",
                      "ACTS/ACO(ICML2024)": "我们独立复现其贪心短视论点（urg 全劣）",
                      "TADRED(ICLR2024)": "固定子集=永久盲区，被本轮份额任务否证"},
    }
    dc["decision_r27"] = {
        "status": "KEEP_DEP_DEPTH_HETEROGENEITY_DROP_FREQ_AND_URGENCY",
        "lines": {
            "dep_mse(EGO/STAG)": {"verdict": "KEEP", "evidence": "-40.4%(11/11) / -12.2%(81/82)"},
            "uni6(D1)": {"verdict": "KEEP_AS_POSTHOC_ONLY", "evidence": "-4.3% 不可部署；规则 +0.2%、实测选 -2.5%"},
            "freq_axis": {"verdict": "DROP", "evidence": "三库不优于等深度；打包损失 Δ 解释结构原因"},
            "urgency_position": {"verdict": "DROP", "evidence": "D1 +2.5%、EGO +36.8%、STAG -1.8%"},
            "cs": {"verdict": "KEEP_CONDITIONAL", "evidence": "EGO -31%~-45%；D1 反向"},
            "taf_task_conditioning": {"verdict": "KEEP_AS_SCIENTIFIC_CLAIM",
                                      "evidence": "6/6 目标优于 shared，但必须序列内估计"},
        },
    }
    dc["h8_r27"] = {
        "status": "PENDING_AUTHOR",
        "verdict": "CLAIM_NARROWED_TO_DEPTH_AXIS",
        "claim_after_r27": "预算守恒下的深度轴（每区每次读多少）+ 峰值约束下的打包损失 + 容量/κ 判据；"
                           "频率轴与位置轴不再作为主张。",
        "needs_author": [
            "D1 是否保留在主表（可部署仅 -2.5%）",
            "TaF 任务条件化是否独立成文（与 D1/M4a 无耦合）",
            "TCSA 是否只以 EGO 为主证据（单库 11 折，n 偏小）",
        ],
    }
    dc["r28_preregistration_r27"] = {
        "P1": "峰值约束下的打包损失：对 (s_r,P_r) 做精确 min-peak 装箱（当前为贪心），要求 D1 的 B_eff 从 12.0 提到 ≥16 且 M4a 不劣于 uni6。",
        "P2": "κ 判据的外推检验：在 EGO 上人为把 6 个大区拆成 24 个区（容量不再绑定），若 dep 收益消失则 T1 成立。",
        "P3": "TaF 少量标定的跨受试者泛化：n_cal=50/100/200 × 留一受试者，检验『标定帧数-可迁移性』曲线是否有平台。",
        "budget": "≤120 min CPU；不新下载。",
    }
    dc["corrections_r27"] = {
        "E1": "DP 选项按 0 号区定序 → 改为逐区选项表",
        "E2": "均值预算当逐帧预算 → 峰值回退 + 记录 Δ",
        "E3": "风险表 M_t 未封底 → 0.05×中位数封底",
        "E4": "TaF 小样本标定病态 → 迹启发式 λ",
        "E5": "聚合未按折对齐 → 取共同折交集",
        "E6": "urg 配置名随折变化 → 统一命名",
    }

    for path, obj in ((CV, cv), (DC, dc)):
        txt = json.dumps(obj, ensure_ascii=False, indent=1)
        open(path, "w", encoding="utf-8", newline="\n").write(txt)
    print("CODE_VERSION revision =", cv["revision"], "| keys:", len(cv))
    print("DECISIONS keys:", len(dc), "| r27 blocks:",
          len([k for k in dc if k.endswith("_r27")]))
    print("breakdown sum =", round(sum(BREAK.values()), 1),
          "| script_reported =", cv["executed_r27"]["script_reported_s"])


if __name__ == "__main__":
    main()
