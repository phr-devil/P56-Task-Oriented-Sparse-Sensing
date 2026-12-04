# -*- coding: utf-8 -*-
"""R25 台账补写：p_b/CODE_VERSION.json 与 p_b/DECISIONS.json 追加 R25 块。
可重复执行（幂等覆盖同名键）。不改动任何生产文件与数据。"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CV = os.path.join(ROOT, "p_b", "CODE_VERSION.json")
DC = os.path.join(ROOT, "p_b", "DECISIONS.json")

NOTE_R25 = (
 "R25 是只读 + 解码器研发 + 采样—解码联合实验 + 外部物理最小验证"
 "（0 新 Run、0 GPU、0 下载、0 训练、0 SEALED、0 正式绘图、0 写稿；"
 "CPU 脚本自报 1493.9 s = 24.9 min，含装载与 RG 全量 CSV 解析实测 1652 s ≈ 27.5 min，上限 180 min）。"
 "口径纪律：所有 M4a 一律 r24_lib.score -> r19_a0.m4a_of -> protocol.cvar_region_activity"
 "（逐折逐区 CVaR -> 区等权 -> 折等权），未用全局 CVaR 替代。"
 "结构改造：r25_lib.py 把 R24 焊死的『选点』与『未读区先验』拆成 policy.select / decoder.decode 正交组件；"
 "拆分后与 R24 六格点逐位相同（D1 0.1654=sb / 0.1423=ucb；EGO 0.0985 / 0.0965；STAG 0.0513 / 0.0622）"
 "=> 跨库差异不是端口差异。"
 "恒等式 shat_r - s_r = (e_r - s_r·E)/(M+E) 在五库 max|残差| <= 7.8e-16；M+E<=0 出现 0 次"
 "（解码输出逐区 max(.,0)）；零真值区不剔除（s_r=0 时损失= shat_r，全额计入）。恒等式代数恒真，不构成原创理论。"
 "DISCOVERY（实质修正 R24）：零真值率 D1 0.784 / EGO 0.257 / STAG 0.000；"
 "D1 42% 损失落在真值为零的区（截距 b_r>0 在无接触区凭空造质量）；"
 "D1 已读损失 0.0814 > 未读 0.0464（EGO 反向 0.0354<0.0736；STAG 持平）"
 "=> 『未读误差传播到已读区』被否证（传播斜率 0.227/0.341/0.381、R2 0.024/0.042/0.070，若成立应为 1）；"
 "E 可预测 R2 D1 0.507 / EGO 0.803 / STAG 0.213（预告 N1 在 STAG 必败，实测 +0.0003 确认）。"
 "DECODER（9 个解码器 x 固定采样）：先验是一阶因素（D1 0.0084-0.0116、EGO 0.0511）；"
 "D1 最优 zero 0.1538（-0.0116，t=-4.19，18/22）、mridge_log 0.1553（-0.0101，t=-6.18，19/22）；"
 "EGO 最优仍是 mean 0.0985（b2/zero 各 +0.0511）；STAG 最优 mridge_log 0.0504（-0.0008，t=-2.49，45/82）。"
 "zero 符号 5/5 与零真值率一致、幅度不单调（D1 0.790->-0.0116、RG 0.775->-0.0097、EGO 0.257->+0.0511、"
 "TaF 0.093->+0.0025、STAG 0.000->+0.0388）；理论交叉点 q=0.5 与实测 0.09-0.26 不闭合 => 未闭合的理论缺口。"
 "dual（份额均值 L1 重加权）三库 ~0 => 质量—份额双目标无独立收益；但拟合空间有（质量 MSE -> log 空间，D1 +0.0127 -> -0.0101）。"
 "先验同源：UCB 用 b2 索引 + mean 解码 D1=0.1719 vs 全 b2=0.1423 => 不一致代价 +0.0296（量化 R24 2x2 混淆）；"
 "固定解码器后 D1 探索净效应 -0.0147、先验净效应 -0.0084..-0.0116。"
 "JOINT：static_greedy（训练侧按份额 L1 贪心选 9 区，允许训练侧密集真值）三库全正 0.0069/0.0042/0.0028"
 "（与 top9 重叠 7.0/8.0/4.5），联合 0.0114/0.0042/0.0028；ncats 仅 D1 优于 UCB（0.1585 vs 0.1719），"
 "份额项在 EGO 反向 -0.0098；逐帧闭环（ncats/acap）在 EGO 劣化 0.015-0.050。"
 "神谕交换（仅诊断）：单步可消 13%-24% 每帧损失（D1 20.6% / 13.5%、EGO 24.3%、STAG 16.5%），"
 "rho(sigma) 全负（-0.155..-0.491）=> 秩可预测；但 sigma top-1 捕获率 D1 static +0.29 / D1-ucb -0.10 / "
 "EGO -0.52 / STAG +0.10 => 秩可预测 != 可干预，逐帧贪心不仅无益且有害（独立复现 ACO 的贪心短视论点）。"
 "PHYSICAL：RG（158 csv / 10 受试者 / 58 力通道，共激活谱 k-means(18)，零率 0.775）"
 "0.1366 -> mridge_log 0.1184 -> zero|ucb 0.0955 -> origin|zero|ucb 0.0910（-0.0455，-33%），两轴都复现且联合更好；"
 "TaF（24 序列 / 12x12 压阻 / 3x6 块 18 区，零率 0.093）无可用增益（0.1001 -> 0.0980，-0.0021），"
 "但 18 点预算保留 |Fz| 排序（Spearman 0.671）；高频接触变化被否证为主通道"
 "（高 |dFz| 帧份额变动 0.264 vs 低 0.037 = 7.1x，损失仅 1.05x：0.0359 vs 0.0342）。"
 "NOVELTY：无原创差额。ReLACS（DCC 2026，联合学习采样器+稀疏重建）是本轮框架的严格更强版本；"
 "ACTS/ACO/SEFA/TADRED 全部占机位，static_greedy = TADRED 的无网络版本。"
 "DECISION：KEEP（仅工程基线）联合线；HOLD 逐帧闭合分配；KEEP/REFRAME 解码先验线（先验一致性 + 区域制式选择）；"
 "DROP dual/sridge/n1；REFUTED 高频接触主通道。须提交 H8：本轮无可称原创的算法差额。"
)

FILES_R25 = [
 "_evidence/R25_RESULTS_2026-11-24.md",
 "_evidence/H8_REVIEW_R25_2026-11-24.md",
 "_evidence/r25_lib.py",
 "_evidence/r25_identity.py",
 "_evidence/r25_decoder.py",
 "_evidence/r25_swap.py",
 "_evidence/r25_joint.py",
 "_evidence/r25_phys.py",
 "_evidence/r25_origin.py",
 "_evidence/R25A_IDENTITY_D1.json",
 "_evidence/R25A_IDENTITY_EGO.json",
 "_evidence/R25A_IDENTITY_STAG.json",
 "_evidence/R25B_DEC_D1_static.json",
 "_evidence/R25B_DEC_D1_ucb.json",
 "_evidence/R25B_DEC_EGO_static.json",
 "_evidence/R25B_DEC_EGO_ucb.json",
 "_evidence/R25B_DEC_STAG_static.json",
 "_evidence/R25B_DEC_STAG_ucb.json",
 "_evidence/R25C_SWAP_D1_static.json",
 "_evidence/R25C_SWAP_D1_ucb.json",
 "_evidence/R25C_SWAP_EGO_static.json",
 "_evidence/R25C_SWAP_STAG_static.json",
 "_evidence/R25D_JOINT_D1.json",
 "_evidence/R25D_JOINT_EGO.json",
 "_evidence/R25D_JOINT_STAG.json",
 "_evidence/R25E_PHYS_RG.json",
 "_evidence/R25E_PHYS_TAF.json",
 "_evidence/R25F_ORIGIN_D1.json",
 "_evidence/R25F_ORIGIN_EGO.json",
 "_evidence/R25F_ORIGIN_STAG.json",
]

CHANGES_R25 = [
 "新增共享库 _evidence/r25_lib.py：沿用 r24_lib.DS，把『选点』与『未读区先验』拆成正交组件——BaseDecoder（与 policy 无关）与 Policy（与 decoder 无关）；"
 "run_cfg(recs,pol,dec,nreg,a2,b2) 走 policy.select -> rd=max(a2*sum x+b2,0) -> decoder.decode -> R.score。"
 "拆分后六格点与 R24 逐位相同（D1 0.1654/0.1423、EGO 0.0985/0.0965、STAG 0.0513/0.0622）。",
 "九种解码器：MeanPrior（按区无条件均值 = R24 fit_affine 兜底）、InterceptPrior（b2）、ZeroPrior、"
 "N1Scale（标量 gamma 校准 E，L2 闭式 + L1 网格）、DualWeights（份额空间 L1 坐标下降逐区权重 w_r，只调区间相对尺度不动全局尺度）、"
 "MaskRidge（已观测区质量 -> 未读区质量，内层留一折选 lambda in {0.01,0.1,1,10,100}）、"
 "MaskRidge(log)（log 质量空间 + 内层选零膨胀阈值）、ShareRidge（覆盖率 alpha + 未读成分 q）、过原点变体（r25_origin）。",
 "新增 _evidence/r25_identity.py -> R25A_IDENTITY_{D1,EGO,STAG}.json：逐帧逐区核份额恒等式、分母条件计数、零真值区损失占比、"
 "读/未读损失分解、传播回归（充分统计量 P={n,sx,sy,sxx,sxy,syy} + _ols_from_sums，避免帧级 (T,nreg) 列表爆内存）、"
 "_plan_from 把 (policy,decoder) 折成 R.Plan 以复用 R24 评价器。",
 "新增 _evidence/r25_decoder.py -> R25B_DEC_*_{static,ucb}.json：9 解码器 x 2 策略 x 3 库；内层 fdesc=arange(n) % max(nfold-1,2) 供训练折留一选 lambda；每折只算一次 train_frames（n_per_rec=2, max_frames=200）。",
 "新增 _evidence/r25_swap.py -> R25C_SWAP_*.json：等预算反事实交换——每帧枚举 9x9 个 in/out 交换，用真值算份额 L1 差 dL，"
 "得 oracle 单步增益、有改进候选占比、rho(sigma/prior/age)、sigma top-1 捕获率。神谕仅诊断，不进部署决策。",
 "新增 _evidence/r25_joint.py -> R25D_JOINT_*.json：greedy_layout(Y,za,prior,nreg,m=9) 训练侧贪心前向选 9 区"
 "（目标 = 训练样本份额 L1，允许训练侧密集真值）；8 策略 x 3 解码器；"
 "decomposition = decoder_gain / sampling_gain / joint_gain / marginal_sampling_given_best_decoder。",
 "新增 _evidence/r25_phys.py -> R25E_PHYS_{RG,TAF}.json：RG 读 158 个 sub-*_task-*_tactile.csv，力通道有符号 -> np.maximum(X,0) 整流"
 "（记录在案），按共激活谱 kmeans(18) 分区（区大小 1-6 通道），100 Hz 降采样 <=700 帧/文件；"
 "TaF 读 24 序列（pyarrow list<list<float>> 需两层 np.stack），3x6 块 -> 18 区（每区 8 taxel）。附 fz_checks / regime_stats。"
 "未把 M4a 或 D1 区域定义套用到 TaF。",
 "新增 _evidence/r25_origin.py -> R25F_ORIGIN_{D1,EGO,STAG}.json：过原点回归 a_r = sum(xy)/sum(xx)（b_r=0）六个格点"
 "（affine|mean/zero、origin|mean/zero、origin|mean_ucb/zero_ucb）。事后读数，不作为预注册主张。",
 "恒等式与分解：五库 max|残差| 7.8e-16 / 2.7e-16 / 8.3e-17 / 1.7e-16 / 8.3e-17；n_frames_den_nonpos=0；"
 "D1 1.2% 无接触帧由评价器自带 tot_t>0 掩码剔除，不进入统计。",
 "关键量：D1 零真值率 0.784、零区占损失 0.423（零区平均虚假份额 0.0297）、已读 0.0814 > 未读 0.0464；"
 "EGO 0.257 / 0.19 / 0.0354<0.0736；STAG 0.000 / 0.00 / 0.0176~0.0168（抵消率 0.36 最高）。",
 "联合与交换：static_greedy 三库全正；oracle 单步增益 20.6% / 13.5% / 24.3% / 16.5%；捕获率 +0.29 / -0.10 / -0.52 / +0.10。",
 "物理：RG -33%（0.1366 -> 0.0910）；TaF -0.0021（无可用增益）但 fz_spearman_readbudget=0.671；"
 "高频接触变化否证（7.1x 份额变动 vs 1.05x 损失）。",
 "最近邻核查令本轮原创差额归零：ReLACS（Poppert/Slepyan/Thakor/Tran, DCC 2026）联合学习采样器+稀疏重建，"
 "是本轮框架的严格更强版本；ACO（ICML 2024）非贪心子集获取被本轮捕获率负值独立复现其贪心短视论点；"
 "SEFA（ICML 2025）跨实现期望本轮无对应机制；TADRED（ICLR 2024）任务驱动固定子集 = static_greedy 的有网络版本。",
]

EXECUTED_R25 = {
 "label": "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24",
 "authorization": "R25 §6：六个已验收库上的准入检查 + 有界 CPU 探索、轻量拟合、算法原型；总 CPU <=3 h",
 "actual_minutes": 27.5,
 "script_reported_s": 1493.9,
 "wall_clock_s": 1652,
 "overhead_note": "差额约 158 s = 数据装载 + RG 全量 CSV 解析 + Python 启动（记在实测值里，不摊到脚本自报）",
 "breakdown_s": {
  "R25A_D1": 59.6, "R25A_EGO": 55.8, "R25A_STAG": 75.2,
  "R25B_D1_s": 74.4, "R25B_D1_u": 98.7, "R25B_EGO_s": 72.7, "R25B_EGO_u": 99.0,
  "R25B_STAG_s": 59.2, "R25B_STAG_u": 77.0,
  "R25C_D1s": 30.5, "R25C_D1u": 34.5, "R25C_EGO": 17.9, "R25C_STAG": 21.3,
  "R25D_D1": 223.6, "R25D_EGO": 226.1, "R25D_STAG": 117.1,
  "R25E_RG": 25.2, "R25E_TAF": 3.6,
  "R25F_D1": 49.8, "R25F_EGO": 49.9, "R25F_STAG": 22.8,
 },
 "databases": {
  "D1": {"nreg": 18, "nch": 361, "folds": 22, "unit": "subject"},
  "EgoTactile": {"nreg": 11, "nch": 137, "folds": 11, "unit": "subject"},
  "STAG": {"nreg": 18, "nch": 548, "folds": 82, "unit": "recording"},
  "ReachGrasp": {"nreg": 18, "files": 158, "channels": 58, "folds": 10, "unit": "subject", "zero_true_rate": 0.775},
  "TaF": {"nreg": 18, "sequences": 24, "taxels": 144, "folds": 24, "unit": "sequence", "zero_true_rate": 0.093},
 },
 "key_numbers": {
  "identity_max_abs_resid": {"D1": 7.8e-16, "EGO": 2.7e-16, "STAG": 8.3e-17, "RG": 1.7e-16, "TAF": 8.3e-17},
  "zero_true_rate": {"D1": 0.784, "EGO": 0.257, "STAG": 0.0, "RG": 0.775, "TAF": 0.093},
  "loss_share_zerotrue": {"D1": 0.423, "EGO": 0.19, "STAG": 0.0},
  "loss_read_vs_unread": {"D1": [0.0814, 0.0464], "EGO": [0.0354, 0.0736], "STAG": [0.0176, 0.0168]},
  "propagation_slope_r2": {"D1": [0.227, 0.024], "EGO": [0.341, 0.042], "STAG": [0.381, 0.07]},
  "E_predictability_r2": {"D1": 0.507, "EGO": 0.803, "STAG": 0.213},
  "best_decoder_static": {"D1": {"zero": 0.1538}, "EGO": {"mean": 0.0985}, "STAG": {"mridge_log": 0.0504}},
  "prior_mismatch_cost_D1": 0.0296,
  "exploration_net_effect_D1": -0.0147,
  "static_greedy_gain": {"D1": 0.0069, "EGO": 0.0042, "STAG": 0.0028},
  "joint_gain": {"D1": 0.0114, "EGO": 0.0042, "STAG": 0.0028},
  "oracle_single_swap": {"D1_static": 0.0132, "D1_ucb": 0.0077, "EGO_static": 0.0103, "STAG_static": 0.0028},
  "capture_sigma_top1": {"D1_static": 0.291, "D1_ucb": -0.097, "EGO_static": -0.523, "STAG_static": 0.098},
  "phys_RG": {"base": 0.1366, "best": 0.0910, "relative": -0.333},
  "phys_TAF": {"base": 0.1001, "best": 0.0980, "delta": -0.0021, "fz_spearman": 0.671},
 },
 "predeclared_refutations_triggered": [
  "『未读误差传播到已读区』：若已读区 e_r~0，传播斜率应为 1；实测 0.227-0.381、R2 0.024-0.070 => 否证；D1 已读损失反而大于未读。",
  "『高频接触变化是可干预主通道』：TaF 高 |dFz| 帧份额变动 7.1x 但损失仅 1.05x => 否证，撤回该假设。",
  "『质量—份额双目标有独立收益』：dual 三库 -0.0006 / +0.0017 / +0.0001 => 否证；有收益的是拟合空间（log 质量）而非份额目标。",
  "『sigma 秩可预测 ⇒ 可干预』：捕获率 -0.52（EGO）/ -0.10（D1-ucb）=> 否证，秩预测与可干预必须分开陈述。",
  "『标量校准（N1）可通用』：STAG 的 E 可预测 R2 仅 0.213，实测 N1 +0.0003 => 否证。",
 ],
 "not_authorized_and_not_done": ["新下载", "GPU", "大规模训练", "SEALED", "正式绘图", "写稿", "修改生产代码", "写入数据目录"],
}

READONLY_R25 = {
 "prod_files_sha256_match": True,
 "prod_files": {"p_b/protocol.py": "14678def", "p_b/run_pb.py": "2609abc4",
                "p_b/exp_core.py": "6219392b", "p_b/run_exp.py": "ca29e3c1"},
 "protocol_sha256_unchanged": True,
 "unit_tests": 120,
 "unit_tests_passed": 120,
 "unit_tests_note": "pytest p_b/tests -q -> 120 passed（R25 只读，未改动 p_b/）",
 "runs_dir_count": 5,
 "data_writes": 0,
 "data_dir_newest_mtime": "2026-11-24 18:16",
 "data_write_check": "find 56-data -newermt '2026-11-24 22:05' -type f => 0（数据目录最新 mtime 18:16，早于本轮 22:11 起跑）",
 "subtask_workspace_untouched": True,
 "garbled_chars": 0,
 "json_parse_check": "21 个 R25*.json 全部可解析；CODE_VERSION.json / DECISIONS.json 可解析，indent=1 往返逐字节一致",
}

CORRECTIONS_R25 = [
 {"target": "R24 §2『三库交互一致为负』与 R23『探索有益』的口径",
  "action": "DECOMPOSED",
  "detail": "R24 的 I=-0.0518 混了『解码先验变化』与『探索』。固定解码器后 D1：static(b2) 0.1570 -> ucb(b2) 0.1423 = 探索净效应 -0.0147；"
            "先验净效应 -0.0084..-0.0116；两者不可加（有交互项）。今后报交互必须写明两格的解码器与先验是否同源。"},
 {"target": "R24 §2『误差主要在未读单元』（mae_unread 口径）",
  "action": "QUALIFIED_NOT_RETRACTED",
  "detail": "M4a 份额口径下 D1 已读损失 0.0814 > 未读 0.0464、EGO 反向 0.0354<0.0736。两者不矛盾：mae_unread 是质量口径、逐区标准化前；"
            "M4a 是份额口径、逐区 CVaR 后。今后必须标明口径，不得互相引用。"},
 {"target": "R25 预案『归一化耦合恒等式』的表述",
  "action": "DOWNGRADED_TO_TOOL",
  "detail": "恒等式代数恒真（五库残差 <=7.8e-16），只能作为分解工具，不得称为原创理论或新科学机制。"},
 {"target": "R25 预案『高频接触变化是耦合误差主通道』",
  "action": "REFUTED",
  "detail": "TaF 高 |dFz| 帧份额变动 0.264 vs 0.034（7.1x），但损失 0.0359 vs 0.0342（1.05x）=> 它解释的是份额变动量，不是误差。"},
 {"target": "R24C 的 beta 公平性问题（R24C2 已修）",
  "action": "CARRIED_FORWARD",
  "detail": "R25 全部配置不再使用 beta 网格；策略固定同一预算、比较在 (policy, decoder) 格点上做，避免同类不公平。"},
 {"target": "R25 预案『零先验 vs 均值先验』的解析阈值",
  "action": "UNRESOLVED_GAP",
  "detail": "粗略推导给 q=0.5（零率 0.5），实测交叉点在 0.09-0.26。CVaR 尾部聚合与 E 项都可能贡献，本轮未闭合，列为 R26 P3。"},
]


def patch_code_version():
    d = json.load(open(CV, encoding="utf-8"))
    if d.get("revision") != "R25":
        d["note_r24"] = d.get("note", "")
    d["revision"] = "R25"
    d["status"] = "EXECUTED_DECODER_JOINT_PHYSICAL"
    d["note"] = NOTE_R25
    base = d.get("note_previous_revision_summary", "")
    tail = "R25 已完成解码器研发 + 采样—解码联合 + 外部物理最小验证；R24 全文见 note_r24（保存以免覆盖）。"
    if not base.endswith(tail):
        d["note_previous_revision_summary"] = base + tail
    d["files_r25"] = {f: f for f in FILES_R25}
    d["changes_r25"] = CHANGES_R25
    d["executed_r25"] = EXECUTED_R25
    d["readonly_check_r25"] = READONLY_R25
    d["corrections_r25"] = CORRECTIONS_R25
    open(CV, "w", encoding="utf-8").write(json.dumps(d, ensure_ascii=False, indent=1))
    return d


def patch_decisions():
    d = json.load(open(DC, encoding="utf-8"))

    d["authorization_r25"] = {
        "granted_at": "2026-11-24",
        "granted_by": "AUTHOR",
        "basis": "R25 指令 §6：六个已验收库上的准入检查 + 有界 CPU 探索、轻量拟合、算法原型；总 CPU <=3 h",
        "scope": ["D1", "EgoTactile", "STAG", "ReachGrasp", "TaF"],
        "not_authorized": ["新下载", "GPU", "大规模训练", "SEALED", "正式绘图", "写稿"],
        "decision_rule": "普通 DEV 连续自主推进；重大 Claim 变化提交 H8；0.005 仅作 D1 的工程筛选值，不机械外推到其他库",
    }

    d["identity_r25"] = {
        "status": "VERIFIED_IDENTITY_USED_AS_TOOL",
        "form": "shat_r - s_r = (e_r - s_r*E)/(M+E)，e_r=rhat_r-y_r，E=sum rhat - M，s_r=y_r/M，M=sum y_r",
        "unit_mass_form": "(e_r - y_r*E)/(1+E) 当 sum y = 1",
        "max_abs_resid": {"D1": 7.8e-16, "EGO": 2.7e-16, "STAG": 8.3e-17, "ReachGrasp": 1.7e-16, "TaF": 8.3e-17},
        "denominator_condition": {
            "M": "由评价器自带 ok = tot_t>0 掩码保证；被剔无接触帧 D1 338/28240 = 1.2%",
            "M_plus_E": "五个库中 n_frames_den_nonpos = 0（解码输出逐区 max(.,0)）",
        },
        "zero_true_handling": "真值为零的区不剔除：s_r=0 时损失 = shat_r，即凭空造出的份额全额计入；这是本库族损失的主要来源",
        "m4a_convention": "r24_lib.score -> r19_a0.m4a_of -> protocol.cvar_region_activity（逐折逐区 CVaR -> 区等权 -> 折等权），未使用全局 CVaR",
        "claim_status": "NOT_A_THEORY",
        "claim_note": "恒等式代数恒真，只能作为分解工具；不得称为原创理论或新机制",
    }

    d["discovery_r25"] = {
        "status": "SUBSTANTIVE_CORRECTION_TO_R24",
        "zero_true_rate": {"D1": 0.784, "EGO": 0.257, "STAG": 0.0, "ReachGrasp": 0.775, "TaF": 0.093},
        "loss_share_at_zero_true": {"D1": 0.423, "EGO": 0.19, "STAG": 0.0},
        "mean_false_share_at_zero_true_D1": 0.0297,
        "loss_read_vs_unread": {"D1": {"read": 0.0814, "unread": 0.0464}, "EGO": {"read": 0.0354, "unread": 0.0736}, "STAG": {"read": 0.0176, "unread": 0.0168}},
        "cancellation_rate": {"D1": 0.06, "EGO": 0.12, "STAG": 0.36},
        "propagation_test": {
            "claim_tested": "未读区误差 E 是否传播到已读区（若已读 e_r~0 则斜率≈1）",
            "slope": {"D1": 0.227, "EGO": 0.341, "STAG": 0.381},
            "r2": {"D1": 0.024, "EGO": 0.042, "STAG": 0.070},
            "verdict": "REFUTED",
            "detail": "已读区自身误差与未读区同量级甚至更大（D1 0.0814 > 0.0464）=> R24『误差主要在未读单元』是质量口径结论，不能搬到 M4a 份额口径",
        },
        "E_predictability_r2": {"D1": 0.507, "EGO": 0.803, "STAG": 0.213},
        "mechanism_of_mismatch": "读数模型 max(a_r*sum x + b_r, 0) 的截距 b_r>0：无接触的已读区凭空产生质量；份额口径全额计为损失，质量口径只记很小的绝对误差 => 两个口径系统性错配",
    }

    d["decoder_r25"] = {
        "status": "EXECUTED_PRIOR_IS_FIRST_ORDER_COMPONENTS_ALL_STANDARD",
        "design": "采样固定为训练侧 b2 前 9 区 x 2 点 = 18 点，只换解码器；lambda 与零膨胀阈值由训练侧内层留一折选",
        "D1_static": {"mean": 0.1654, "b2": 0.1570, "zero": 0.1538, "n1": 0.1629, "dual": 0.1648, "mridge": 0.1781, "mridge_log": 0.1553, "sridge": 0.1773,
                      "best": "zero", "best_delta": -0.0116, "t": -4.19, "win_folds": "18/22"},
        "EGO_static": {"mean": 0.0985, "b2": 0.1496, "zero": 0.1496, "n1": 0.11, "dual": 0.1002, "mridge": 0.1128, "mridge_log": 0.116, "sridge": 0.116,
                       "best": "mean", "note": "b2/zero 各 +0.0511（t=6.10, 1/11）=> 零先验在稠密库反向"},
        "STAG_static": {"mean": 0.0513, "b2": 0.0645, "zero": 0.0901, "n1": 0.0515, "dual": 0.0513, "mridge": 0.0511, "mridge_log": 0.0504, "sridge": 0.0508,
                        "best": "mridge_log", "best_delta": -0.0008, "t": -2.49, "win_folds": "45/82"},
        "sign_law": {
            "rule": "zero 先验相对 mean 的符号由零真值率决定（5/5 一致），幅度不单调",
            "table": {"D1": [0.790, -0.0116], "ReachGrasp": [0.775, -0.0097], "EGO": [0.257, 0.0511], "TaF": [0.093, 0.0025], "STAG": [0.000, 0.0388]},
            "unresolved": "理论交叉点 q=0.5，实测 0.09-0.26 => 幅度不闭合（R26 P3）",
        },
        "dual_target_verdict": {"status": "NO_INDEPENDENT_GAIN", "delta": {"D1": -0.0006, "EGO": 0.0017, "STAG": 0.0001}},
        "fitting_space_verdict": {"status": "MATTERS", "detail": "质量 MSE -> log 质量：D1 从 +0.0127 翻到 -0.0101（差 0.023）=> 有害的是质量空间 MSE 目标本身，不是缺份额目标"},
        "direct_share_decode": {"status": "DROP", "delta": {"D1": 0.0119, "EGO": 0.0175}},
        "scalar_calibration": {"status": "DROP", "delta": {"D1": -0.0025, "EGO": 0.0115, "STAG": 0.0003}, "why": "E 在 STAG 不可预测（R2 0.213），单标量 gamma 无法承载"},
        "prior_source_consistency": {
            "rule": "解码先验与策略先验必须同源",
            "evidence": {"ucb_with_mean_decode_D1": 0.1719, "ucb_with_b2_decode_D1": 0.1423, "cost_of_mismatch": 0.0296},
            "implication": "这正是 R24 的 2x2 混淆；本轮的 0.0296 就是它的量化",
        },
        "known_gap": "本轮未把 CVaR 写进训练目标（只用均值 L1），也未做与 M4a 同聚合方式的尾部目标；CVaR 不可微且与训练侧帧-区-活动结构耦合，需单独设计",
    }

    d["swap_oracle_r25"] = {
        "status": "DIAGNOSTIC_ONLY",
        "design": "等预算反事实：每帧枚举 9x9 个 in/out 交换，用真值算份额 L1 差 dL；神谕仅用于诊断，不进入部署",
        "D1_static": {"n_frames": 32799, "L0": 0.0640, "oracle_gain": 0.0132, "pct_of_L0": 0.206, "frac_cand_improve": 0.289, "rho_sigma": -0.491, "capture_sigma_top1": 0.291},
        "D1_ucb": {"n_frames": 32799, "L0": 0.0574, "oracle_gain": 0.0077, "pct_of_L0": 0.135, "frac_cand_improve": 0.209, "rho_sigma": -0.419, "capture_sigma_top1": -0.097},
        "EGO_static": {"n_frames": 23746, "L0": 0.0425, "oracle_gain": 0.0103, "pct_of_L0": 0.243, "frac_cand_improve": 0.396, "rho_sigma": -0.184, "capture_sigma_top1": -0.523},
        "STAG_static": {"n_frames": 16937, "L0": 0.0172, "oracle_gain": 0.0028, "pct_of_L0": 0.165, "frac_cand_improve": 0.485, "rho_sigma": -0.155, "capture_sigma_top1": 0.098},
        "verdict": {
            "oracle_headroom": "REAL（13%-24% 每帧损失可由一次交换消掉）",
            "rank_predictability": "SUPPORTED（rho 全负）",
            "intervenability": "REFUTED（捕获率可为负：EGO -0.52、D1-ucb -0.10）",
            "hard_consequence": "秩可预测 != 可干预；逐帧单步贪心在当前信息下不可用，策略轴收窄为『聚合布局』",
            "independent_reproduction": "此结论独立复现 ACO（ICML 2024）对贪心短视的论点",
        },
    }

    d["joint_r25"] = {
        "status": "AGGREGATE_LAYOUT_TRANSFERS_FRAME_CLOSED_LOOP_DOES_NOT",
        "design": "8 策略 x 3 解码器；static_greedy = 训练侧按份额 L1 贪心前向选 9 区（允许训练侧密集真值），ncats = 预期耦合风险 sigma_r + s_r*sum_{u not in A} sigma_u 乘年龄因子",
        "static_greedy": {"gain": {"D1": 0.0069, "EGO": 0.0042, "STAG": 0.0028}, "overlap_with_top9": {"D1": 7.0, "EGO": 8.0, "STAG": 4.524390243902439}, "verdict": "TRANSFERS_ALL_THREE"},
        "joint_best_cell": {"D1": {"cell": "static_greedy|dual", "M4a": 0.1540}, "EGO": {"cell": "static_greedy|mean", "M4a": 0.0943}, "STAG": {"cell": "acap|mean", "M4a": 0.0485}},
        "joint_gain": {"D1": 0.0114, "EGO": 0.0042, "STAG": 0.0028},
        "ncats": {"status": "HOLD", "D1": [0.1585, 0.1548, 0.1663], "EGO": [0.1245, 0.1181, 0.1055], "STAG": [0.0497, 0.0499, 0.0505],
                  "note": "仅 D1 优于 UCB（0.1585 vs 0.1719）；份额项 D1 +0.0021、EGO -0.0098（反向）；EGO 劣于固定布局 0.016-0.030"},
        "acap": {"status": "LOCAL_ONLY", "STAG": 0.0485, "note": "STAG 最好（-0.0028，与 R24 一致），D1/EGO 明显更差 => 可迁移性为零"},
        "random_and_rr": "全部最差（D1 0.195-0.218）=> 任何比较都在有信息的策略之间进行",
        "decomposition": {"D1": {"decoder_gain": 0.0003, "sampling_gain": 0.0069, "joint_gain": 0.0114}, "EGO": {"decoder_gain": 0.0, "sampling_gain": 0.0042, "joint_gain": 0.0042}, "STAG": {"decoder_gain": 0.0001, "sampling_gain": 0.0028, "joint_gain": 0.0028}},
    }

    d["physical_r25"] = {
        "status": "RG_REPLICATES_TAF_DOES_NOT",
        "ReachGrasp": {
            "admission": {"files": 158, "subjects": 10, "channels": 58, "nreg": 18, "region_method": "通道共激活谱 kmeans(18)", "region_sizes": "1-6 通道", "frames_per_file": 700, "zero_true_rate": 0.775, "activity_rate": 0.225},
            "preprocess_note": "力通道有符号（-338..4475 N），整流为 >=0，记录在案",
            "ladder": {"static|mean": 0.1366, "mridge_log": 0.1184, "zero": 0.1269, "zero|ucb": 0.0955, "origin|zero|ucb": 0.0910},
            "best_delta": -0.0455,
            "best_relative": -0.333,
            "verdict": "两轴（解码 + 采样）在同一条物理管线上都复现，且联合优于单轴",
        },
        "TaF": {
            "admission": {"sequences": 24, "sensor": "12x12 压阻 = 144 taxel", "nreg": 18, "region": "3x6 块，每区 8 taxel", "frames_per_seq": 500, "zero_true_rate": 0.093, "activity_rate": 0.907},
            "baseline": 0.1001,
            "best": {"cell": "b2|ucb", "M4a": 0.0980},
            "best_delta": -0.0021,
            "verdict": "NO_USABLE_GAIN（<0.005）",
            "fz_spearman_readbudget": 0.671,
            "fz_note": "18 点读预算保留了法向力信息（与 |Fz| 的帧级 Spearman 0.671）",
            "region_definition": "未把 M4a 或 D1 区域定义套用于 TaF（按指令）",
        },
        "high_freq_contact_change": {
            "TaF_share_change_ratio": 7.1,
            "TaF_loss_ratio": 1.05,
            "detail": "高 |dFz| 帧份额变动 0.264 vs 低分位 0.037（7.1x），但损失 0.0359 vs 0.0342（1.05x）",
            "verdict": "REFUTED_AS_MAIN_CHANNEL",
            "note": "它解释份额的变动量，不解释误差；撤回 R25 预案『高频接触变化是可干预主通道』",
        },
        "RG_high_change": {"loss_high": 0.0507, "loss_low": 0.0449, "ratio": 1.13, "verdict": "存在但很弱"},
    }

    d["origin_r25"] = {
        "status": "POST_HOC_DIAGNOSTIC",
        "design": "过原点回归 a_r = sum(xy)/sum(xx)（b_r=0），六个格点；事后读数，不作为预注册主张",
        "cells": {
            "D1": {"affine|mean": 0.1654, "affine|zero": 0.1538, "origin|mean": 0.1765, "origin|zero": 0.1541, "origin|mean_ucb": 0.1912, "origin|zero_ucb": 0.1372},
            "EGO": {"affine|mean": 0.0985, "affine|zero": 0.1496, "origin|mean": 0.0918, "origin|zero": 0.1696, "origin|mean_ucb": 0.1557, "origin|zero_ucb": 0.0751},
            "STAG": {"affine|mean": 0.0513, "affine|zero": 0.0901, "origin|mean": 0.0641, "origin|zero": 0.1221, "origin|mean_ucb": 0.0603, "origin|zero_ucb": 0.1221},
        },
        "reading": {
            "D1": "origin 与 mean 配对更差（+0.0111），origin 与 zero 配对持平（-0.0113 vs -0.0116）；origin|zero|ucb 最佳 0.1372（-0.0282，t=-11.38，22/22）",
            "EGO": "origin 与 mean 配对更好（-0.0067，10/11）；origin|zero|ucb 0.0751（-0.0234，t=-4.23，11/11）",
            "STAG": "origin 全面更差（mean +0.0129、zero +0.0708）=> 无接触帧为零率 0 的库不需要零截距约束",
        },
        "consequence": "『去掉截距』在 D1/EGO 有效、在 STAG 有害，方向与零真值率一致；但它是标准技巧（through-origin regression），不构成新组件",
    }

    d["novelty_r25"] = {
        "status": "NO_ORIGINAL_DELTA",
        "neighbors": [
            {"name": "ReLACS", "ref": "Poppert, Slepyan, Thakor, Tran, DCC 2026", "occupies": "固定预算下联合学习自适应采样器 + 稀疏重建网络（大面积触觉皮肤，1 kHz 实时）", "relation": "本轮全部框架的严格更强版本；我的『采样 x 解码』是它的无学习、无重建网络简化版"},
            {"name": "ACTS", "ref": "Slepyan et al., arXiv:2410.13847", "occupies": "自适应压缩触觉子采样 + 稀疏恢复", "relation": "同路线前作（R24 已标）"},
            {"name": "ACO", "ref": "Valancius, Lennon, Oliva, ICML 2024", "occupies": "非贪心子集获取（k-NN 条件插补估计期望损失下降）", "relation": "本轮交换诊断 + 风险代理是它的标量/单步/贪心简化；其贪心短视论点被我 §4 捕获率负值独立复现"},
            {"name": "SEFA", "ref": "Norcliffe et al., ICML 2025", "occupies": "随机潜变量编码，跨未观测实现做非短视获取", "relation": "本轮风险代理没有任何跨实现期望机制"},
            {"name": "TADRED", "ref": "Blumberg, Slator, Alexander, ICLR 2024", "occupies": "任务驱动实验设计：选固定通道子集支撑给定任务", "relation": "我的 static_greedy 就是它的无网络版本"},
        ],
        "components_check": "过原点回归 / 零先验 / UCB / log 变换 / 掩码 Ridge / 份额空间重加权 / k-means 分区 / 贪心特征选择 —— 全部标准工具，无一是本工作产出",
        "what_remains": [
            "份额空间耦合恒等式在 5 个触觉库上残差 <=1e-15 的逐位验证与三库分解（工具，非理论）",
            "『解码先验与策略先验混用会仿真出 0.03 量级的假效应』这一量化，直接解释了 R24 的 2x2",
            "『神谕交换秩可预测但捕获率不可靠 ⇒ 逐帧决策不可用、聚合布局可用』的分野",
            "5 库上『零先验符号随零真值率翻转』的一致方向（5/5）与不闭合的幅度",
        ],
        "classification": "测量与协议层面的产出，不能写成算法贡献",
    }

    d["decision_r25"] = {
        "status": "NO_ORIGINAL_ALGORITHM_DELTA",
        "screening_value_note": "0.005 仅作 D1 的工程筛选值，不机械外推到其他库（按 R25 §5）",
        "lines": {
            "joint_static_greedy_plus_decoder": {"verdict": "KEEP_AS_ENGINEERING_BASELINE", "evidence": "D1 -0.0114、EGO -0.0042、STAG -0.0028、RG -0.0455（-33%）、TaF -0.001", "caveat": "组件 = TADRED + 标准解码器 => 不作为原创主张"},
            "frame_closed_loop_allocation": {"verdict": "HOLD", "evidence": "D1 优于 UCB 0.0134；EGO 劣于固定布局 0.016-0.030；份额项 EGO -0.0098；捕获率负值"},
            "decoder_prior_line": {"verdict": "KEEP_AS_DIAGNOSTIC_REFRAME_AS_PRIOR_CONSISTENCY", "evidence": "单库增益 0.008-0.046，符号 5/5 与零率一致", "caveat": "全部是标准校准组件"},
            "dual": {"verdict": "DROP", "evidence": "三库 -0.0006/+0.0017/+0.0001"},
            "sridge": {"verdict": "DROP", "evidence": "D1 +0.0119、EGO +0.0175"},
            "n1": {"verdict": "DROP", "evidence": "仅 D1 -0.0025；STAG E 不可预测 R2=0.213"},
            "high_freq_contact_change": {"verdict": "REFUTED", "evidence": "TaF 7.1x 份额变动 vs 1.05x 损失"},
        },
        "must_submit_h8": "本轮没有产生可称为原创的算法差额；可迁移收益全部来自已发表组件，真正需要新机制的地方（逐帧、非短视、以份额尾部风险为目标的分配）被捕获率诊断判定为当前信息下不可实现",
    }

    d["h8_r25"] = {
        "status": "PENDING_AUTHOR",
        "verdict": "NO_ORIGINAL_DELTA_CONFIRMED",
        "trigger": "① 9 解码器 x 8 策略已到顶，组件全部有前作（ReLACS 更强版本、TADRED 同构、ACO 同论点）；② 解码轴有一阶效应（0.008-0.051）但都是标准校准；③ 神谕余量真实（13-24%）但捕获率可为负 => 逐帧决策不可干预；④ 物理库 RG 全面复现（-33%）而 TaF 无增益，说明增益依赖库制式而非机制",
        "options": [
            {"id": "A", "name": "TAIL-OBJECTIVE", "detail": "把逐区 CVaR 份额损失写进解码/布局的训练与选择目标，配非短视集合价值估计（训练侧密集真值）。与 ReLACS/ACO 的差别必须是『份额-CVaR 目标 + 硬预算 + 触觉分区』，而非『非贪心』本身"},
            {"id": "B", "name": "MEASUREMENT-PAPER", "detail": "放弃算法主张，转为测量/协议论文：5 库份额恒等式 + 解码-策略混淆量化 + 秩可预测/不可干预分野 + 零先验符号律（含未闭合阈值）"},
            {"id": "C", "name": "CLOSE-ALGORITHM-AXIS", "detail": "承认在 18 点硬预算 + 18 区制式下算法余量已挖尽，保留 static_greedy 作工程基线，研究问题改为『这类触觉读出任务的可辨识上限』"},
        ],
        "recommendation": "A（仅当 R26 的 P1/P2 预注册能被数据否证）；若 A 失败则立即转 B，不再追加组件变体",
        "retry_boundary": "不重复已失败的条件图推断、age 先验、简单 UCB 加权；不再加解码器变体；不再调 beta；不用诊断量做部署决策",
    }

    d["r26_preregistration_r25"] = {
        "status": "PROPOSED_NOT_EXECUTED",
        "direction": "份额尾部目标 + 非短视集合价值（tail-objective joint design）",
        "P1": "把解码器训练目标从『均值份额 L1』换成『逐区 CVaR_alpha 份额损失』，在 D1 与 RG 上应带来 >=0.005 的额外下降；若 <=0.005 或不能两库复现 => 尾部目标线作废",
        "P2": "把布局选择从『单区贪心』换成『集合级价值估计（训练侧密集真值 + 硬预算 + 非短视）』，应优于 static_greedy >=0.005；若否 => 采点线整体关闭，只保留 static_greedy 作工程基线",
        "P3": "给出『零先验 vs 均值先验』的解析阈值（含 CVaR 尾部与 E 项），要求同时预测 5 库的符号与幅度（当前符号 5/5、幅度不闭合）",
        "budget": "<=90 min CPU；三库 + RG；不新下载",
        "kill_criteria": "P1 与 P2 同时失败 => 停止算法线，转 B（测量/协议）",
    }

    d["corrections_r25"] = CORRECTIONS_R25

    open(DC, "w", encoding="utf-8").write(json.dumps(d, ensure_ascii=False, indent=1))
    return d


if __name__ == "__main__":
    a = patch_code_version()
    b = patch_decisions()
    print("CODE_VERSION revision =", a["revision"], "| keys:", len(a))
    print("DECISIONS keys:", len(b))
    # 回读校验
    json.load(open(CV, encoding="utf-8"))
    json.load(open(DC, encoding="utf-8"))
    print("reparse OK")
