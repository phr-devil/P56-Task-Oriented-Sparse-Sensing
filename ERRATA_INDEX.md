# P56｜撤回与收窄台账（ERRATA INDEX）

**作用**：登记历史上出现过、但已被**取代、撤回、收窄或更名**的科研表述，指明原文出处、当前状态、
取代者与证据文件。历史报告与冻结 JSON **一律保留不改**；本索引是"哪句话现在还算数"的唯一入口。

**适用版本**：`main`（唯一正式版本，2026-12-16）。**条目数**：49 条（E-01 ~ E-49），另有阴性结果 N-01 ~ N-10。
**数字权威表**：`VERIFIED_DATA_MASTER.md`。**图数据入口**：`_release/FIGDATA.json`。
**原文出处**：R77 之前的轮次报告已移入 `_archive/history/`，仍可按文件名检索，但**不在现行证据链上**。

**状态标记**

| 标记 | 含义 |
|---|---|
| `SUPERSEDED` | 有更精确的数值/表述取代它，旧值不得再引用 |
| `WITHDRAWN` | 结论不成立或不可复现，整体撤回（保留原始证据） |
| `SCOPE-LIMITED` | 数值可用，但适用范围被显著收窄，超出范围不得引用 |
| `RENAMED` | 数值不变，名称/口径定义被更正 |

---

## 1. 零信息基线（最常被误引）

| ID | 原表述 | 原文出处 | 状态 | 取代者 | 证据 |
|---|---|---|---|---|---|
| E-01 | 零信息地板 = **27.15 px**（逐折 27.0/27.2/28.2/27.8/25.7） | `AGENTS.md`、`_archive/history/R77C_RESULTS.md`、`_archive/history/R77C_RESULTS.md`、`_archive/history/R76_RESULTS.md` | `SUPERSEDED` | **20.20 px**（5 折主体等权：19.93/20.11/20.80/20.67/19.49）。4 种常规口径复算全部落在 20.0–20.2，27.15 **无法复现** | `R77C_JOINT.json[zero_info_px]` |
| E-02 | "岭比零信息好 **6%**、JAPI 好 **43%**" | `_archive/history/R77C_RESULTS.md`、`_archive/history/R77C_RESULTS.md`、`AGENTS.md`、`README.md §7`、`COAUTHOR_GUIDE.md` | `WITHDRAWN` | **同协议**（20.20 地板、energy 布局、`region_mean`）：岭 k=4 **17.46 px（13.6%）**、k=8 16.54（18.1%）、k=12 **16.15 px（20.0%）**；JAPI 15.36 px（**24.0%**） | `R77C_TRANSFER.json`、`R77C_JOINT.json` |
| E-03 | 把岭的 **25.49 px** 与 20.20 px 相减，得出"岭差于地板" | R77-D 起草过程中的中间稿（已自行纠正） | `SCOPE-LIMITED` | 25.49 属 R72 `xdec` 五特征口径，**与 20.20 不同协议，不可相减**。同协议值是 17.46/16.54/16.15 | 同上 |

> **纪律**：任何"增益 %"必须与地板**同协议同折同聚合**。跨口径相减是本项目最容易犯的错误。

## 2. 拓扑与归一化（§2.2 统计修复后）

| ID | 原表述 | 原文出处 | 状态 | 取代者 | 证据 |
|---|---|---|---|---|---|
| E-04 | `A1−I1 = +0.249 px`（有链更差），单一数值 | `_archive/history/R77B_RESULTS.md`、`_archive/history/R77B_RESULTS.md` | `SCOPE-LIMITED` | 随 k 与布局变化：k≥8 的 **9 格全部可检出且未达等效**（+0.206~+0.476）；k=4 三格为"randA 等效未检出 / energy 等效但可检出非零 / randB 单项等效但族内同时等效未通过" | `R77C_STATS_V2.json` |
| E-05 | `A1−L1 = +0.029 px (NS)` → "**12/12 格等效**" | `_archive/history/R77C_RESULTS.md §2`、`KNOWLEDGE.md` | 保留（`SUPERSEDED` 为更精确版） | 12/12 格**单项与族内同时等效**均通过，\|Δ\|≤0.080 px；"不显著"与"等效"是两种结论，只能写后者 | `R77C_STATS_V2.json` |
| E-06 | `L0−L1` "12/12 格 TOST 等效 ⇒ 泄漏**与 0 不可区分**" | `_archive/history/R77C_RESULTS.md §2`、`KNOWLEDGE.md`、`AGENTS.md §4` 禁用表 | `SUPERSEDED` | 12/12 格**等效**（裕度 0.30），但其中 **8/12 格差异检验也显著**：L0 比 L1 低 **0.060–0.226 px** ⇒ 泄漏带来**可检出但小于裕度**的乐观偏差。"与 0 不可区分"**撤回** | `R77C_STATS_V2.json` |
| E-07 | `L1−L0 = +0.129 px`（"泄漏仅值 0.13 px"） | `_archive/history/R77B_RESULTS.md` | `SUPERSEDED` | 逐格为 +0.060 / +0.109 / +0.154 / +0.226（energy k=4/8/12/24），随 k 单调增大，不是单一 0.129 | 同上 |

## 3. 鲁棒优化（§2.1 约束修复后，本轮改动最大）

| ID | 原表述 | 原文出处 | 状态 | 取代者 | 证据 |
|---|---|---|---|---|---|
| E-08 | "名义约束 ε=0.30 内（**0/5 违反**）鲁棒搜索削减最坏损伤 **57–63%**（34.48 → 14.81/12.71）" | `_archive/history/R77C_RESULTS.md §4`、`KNOWLEDGE.md`、`PAPER_GUIDE.md`、`STATE.md` | `WITHDRAWN` | 旧搜索**从未执行约束**，且 `constraint_ok` 拿**设计验证集**的 `R0_ref` 去比**外层测试**误差（跨集合比较，无意义）。约束真正生效后，**最坏扰动损伤**降低 **41.38%（robust_greedy）/ 44.70%（robust_ls）/ 46.01%（IACS）**（最坏绝对误差只降 28.38%/30.45%/31.43%，两者分母不同），最坏损伤 34.48 → 20.21/19.07/18.62，**设计侧与外层均 5/5 可行** | `R77C_IACS_V2.json` |
| E-09 | "放弃名义约束可削 **90%**（+3.31），名义升到 17.62，违反 3/5" | 同上 | `WITHDRAWN` | 90% **不可复现**，且其来源是 `k<B` 的**退化布局**：名义误差本身已很差（≈19 px）⇒ "相对名义损伤"的分母小、损伤空间小，指标被误用。修正后的显式无约束对照（`robust_ls_uncon`）为 **64.7%**（34.48 → 12.18），但**设计侧 0/5、外层 0/5 满足名义约束** | `R77C_IACS_V2.json` |
| E-10 | "约束满足 **0/5 违反**" 被解释为"严格保证" | `_archive/history/R77C_RESULTS.md §4` | `SUPERSEDED` | 经验满足 ≠ 严格保证。现行报告分四栏：设计侧可行性 / 外层可行性 × 参考=名义最优 / 参考=能量序。两种参考给出的可行域差异极大（能量序参考下**所有**方法 100% 可行），因此**参考定义必须同时声明** | `R77C_IACS_V2.json[summary.*.design_feasible_frac]` |
| E-11 | "交互感知鲁棒优化（IACS）"作为算法创新 | `_archive/history/R77C_RESULTS.md §4` | `WITHDRAWN` | 加性单区脆弱度代理的 Spearman 仅 **0.111/0.183/0.202/0.259/0.276**（5/5 折 <0.5，代码当场退回真实评估）。IACS 与普通约束局部搜索同为 46.01% vs 44.70%（损伤口径），无稳定优势 ⇒ **只作为可信阴性结果与方法边界** | `R77C_IACS_V2.json[iacs_meta]` |
| E-12 | `m_random` 在 `k∈[B/3,B]` 上随机 | `r77c_iacs.py` R77-C 版 | `SUPERSEDED` | 固定 `k=B`（同测量预算），否则"同预算随机"被系统性削弱：少测几个区名义误差必然上升，随机搜索在约束下几乎必然不可行 | `R77C_IACS_V2.json` |
| **E-35** | "**鲁棒重排整条线已关闭**"、"花算力买可靠性没有免费午餐"（作为**领域级**总括） | `README.md §1`（R72 原文，已删）、`PROJECT_OVERVIEW.md §5`、`LIMITATIONS_AND_FAILURES.md §4`、`ALGORITHM_MASTER.md §5`、`KNOWLEDGE.md` | `SCOPE-LIMITED` | **R72 的否证只在其自身协议内成立**：固定 12 区、只换区（ECR / plainrob / rob6 / rob12 / DiffRob 五个选择器）、R72 的扰动度量；在该协议下名义代价 +0.31~+0.54 px、收益 ≤0 仍为真。**但不能推广为"鲁棒布局不可能有收益"**：R77-D 把搜索空间扩到**联合（布局 × 粒度）**、并把名义约束**写进搜索目标**（字典序 `(violation, worst, nominal)`）后，得到最坏损伤 **41.4%–46.0%** 的削减，名义代价仅 +0.04~+0.15 px（远小于 ε=0.30），设计侧与外层 **5/5 可行**（`R77C_IACS_V2.json`）。两者**不矛盾**：差在搜索空间与约束是否进入搜索。写作时只能写"R72 的固定 12 区重排协议下无收益"，不得写"鲁棒布局无收益" | `R77C_IACS_V2.json[summary]`、`VERIFIED_DATA_MASTER.md §8` |
| **E-36** | "`nomopt` 在四条扰动轴上都是 **Pareto 最优**" | `_evidence/R71_RESULTS_2026-12-02.md`（历史报告，不改） | `SCOPE-LIMITED` | 在 R71 的**候选集合**内为真（该集合不含粒度维度、且搜索不施加名义约束）。R77-D 的 `robust_ls`/`iacs` 在最坏轴上严格优于 `nominal_opt`（50.14 → 34.87/34.38 px），代价是名义 +0.15/+0.10 px ⇒ 在扩展搜索空间内 `nominal_opt` **不再** Pareto 最优。历史报告保留原样，引用须加"在 R71 候选集合内" | `R77C_IACS_V2.json` |

## 4. 联合优化与布局（§2.4 主张收窄）

| ID | 原表述 | 原文出处 | 状态 | 取代者 | 证据 |
|---|---|---|---|---|---|
| E-13 | `joint_layout()` 为"**联合最优**布局" | `_archive/history/R77C_RESULTS.md §3`、`r77c_transfer.py` 文档串 | `RENAMED` | 实际是**局部搜索**（多起点 + 邻域算子），只能称"联合搜索结果"。已改称 `joint search`；"穷举最优"仅用于小规模参考实验 | `r77c_transfer.py` |
| E-14 | "所有搜索结果都选 `region_mean` ⇒ `region_mean` 在**所有预算下全局最优**" | `_archive/history/R77C_RESULTS.md §3` | `SCOPE-LIMITED` | 仅在**所测**范围成立：线性标量成本、B=12/24、72 区网格、SLP 任务、masked Ridge 解码器。数学上未证明；`full` 在 B=12 不可行，`full→point` 迁移本轮未重验（已撤回） | `R77C_JOINT.json`、`R77C_BEDPRESS_V2.json` |
| E-15 | "JAGO 是性能优势型算法创新" | `_archive/history/R77C_RESULTS.md §4` | `WITHDRAWN` | JAGO 未超固定粒度贪心：B=12 **+0.136 px**（TOST 等效）、B=24 **+0.047 px**（等效）；BedPress 上 **+0.026**（13 主体等权，CI 含 0；旧值 +0.021 为折等权口径，见 E-37）。保留为**可信阴性结果**：线性标量成本下粒度维度无净增益 | `R77C_STATS_V2.json[joint]`、`R77C_BEDPRESS_V2.json[paired]` |
| E-16 | `R77B_GRAN_TRANSFER.json` 的全部迁移结论 | `_archive/history/R77B_RESULTS.md` | `WITHDRAWN` | 选择—评价耦合（同一集合既排序又评价）。由 `R77C_TRANSFER.json` 取代：Spearman 0.73–0.89 但 top-k 重合可低至 0.30；`region_mean`/`region_stats` k=12 上"排序取前 k"比联合搜索差 **4.1%/4.5%**，`point` 下差 ≤0.6% | `R77C_TRANSFER.json` |

## 5. 解码器与位置编码（§2.3 公平性修复后）

| ID | 原表述 | 原文出处 | 状态 | 取代者 | 证据 |
|---|---|---|---|---|---|
| E-17 | "位置元数据是**死权重**（定布局 MLP 效应 0.000）" | `_archive/history/R77B_RESULTS.md` | `SUPERSEDED` | 机制定位到**梯度层**（三变体对照，5 折 × k=4/8）：坐标列在训练输入上**零方差** ⇒ 经该列的数据梯度为 0 ⇒ 权重不被数据更新 ⇒ 位置效应在**全部 5 折 × 2 个 k 上恒为 0.000**。（不主张"weight decay 必然使权重归零"：本轮没有逐参数轨迹，只观察到该配置下效应恒 0。）喂不喂坐标、加不加 `sd` 保护都一样（`mlp_xc` / `mlp_coord_raw` / `mlp_coord_guard` 名义误差 17.56/17.65/17.65，k=4）。**附带发现**：`sd+1e-9` 会在训练**早期**把坐标列放大到 ~3×10⁷，20 epoch 时误差达 **5.99×10⁴ px**；150 epoch 后该权重实测回到 0，爆炸消失（观测，不推广为必然） ⇒ 这是一个只在短训练下出现的数值陷阱，复现时必须注意 | `R77C_MLP_POS.json`、`p_b/tests/test_r77c_methods.py` |
| E-18 | "位置编码**有效/无效**"（任一方向） | `PAPER_GUIDE.md` | `SCOPE-LIMITED` | 只能说：多布局 SetDecoder 的坐标/掩码通道**是活跃的**（+0.008~+0.021 px，3 折同号），但 80 epoch 单折为 **−0.010**，**符号不稳定**，且幅度比位移本身损伤小一个数量级 ⇒ 不是可用的损伤补偿通道。specialist 结构上无法检验这一点 | `R77C_SHARED_POS.json`、`R77C_SHARED_CONV.json` |
| E-19 | "非线性（SetDecoder）优于线性" | 无（预防性） | `WITHDRAWN`（未主张过，明确禁止） | SetDecoder 是 generalist：clean 上比 specialist 差 **1.5–2.1 px**，且 80 epoch 比 25 epoch **更差 +0.50 px** ⇒ 其绝对误差不得用于任何能力结论 | `R77C_SHARED_POS.json` |
| E-20 | 把 SetDecoder 的**鲁棒性差异**单独归因于"多布局训练" | `_archive/history/R77C_RESULTS.md §5` | `SCOPE-LIMITED` | 三者同时存在**架构**（Transformer vs MLP vs 线性）、**训练分布**（随机布局/粒度 vs 单布局）与**名义能力**（差 1.5–2.1 px）差异，无法单独归因。只能写"多布局 generalist 的损伤敏感度更低"，不得写"因为多布局训练所以更鲁棒" | 同上 |

## 6. 外部验证（§2.2/§5）

| ID | 原表述 | 原文出处 | 状态 | 取代者 | 证据 |
|---|---|---|---|---|---|
| E-21 | BedPress 目标标准化尺度用**全体 325 配置**（含外层测试受试者） | `r77c_bedpress.py` R77-C 版 | `SUPERSEDED` | 尺度只由**设计训练主体**拟合。实测影响 **≈3×10⁻⁹**（精确重参数化不变：单一 α 的岭对目标整体缩放不变），故 R77-C 数值不变，但协议必须修正 | `R77C_BEDPRESS_V2.json[scale_leak_effect]`、`p_b/tests/test_r77c_methods.py::test_ridge_raw_prediction_is_target_scale_invariant` |
| E-22 | "跨数据集验证 / 零样本迁移" | `_archive/history/R77C_RESULTS.md §5` | `SCOPE-LIMITED` | 只能称"在独立数据集**原生任务**上的方法论复验"。任务、分辨率（26×64 vs 192×84）、标签空间（11 质心 vs 14 关节）、主体划分全不同，**不可比像素误差** | `R77C_BEDPRESS_V2.json` |
| E-23 | "SLP 医院场景交叉验证" | 任务书 §5 期望 | `WITHDRAWN`（阻塞） | `slp_cache.npz` 的 `site` 在 13,770 帧 / 102 主体上**全为 0**，无场景标签，未做任何替代性伪验证 | `VERIFIED_DATA_MASTER.md §2` |
| E-24 | BedPress `C11` = "头/肩/臀/足跟"等解剖部位 | 无（预防性） | `SCOPE-LIMITED` | `C11` 直接取自源包 `label/centroid` 字段（11 个**压力场派生**质心，垫面像素坐标）⇒ 同模态标签，**不是**独立解剖关节真值；缓存亦未存质心→身体部位映射 ⇒ 按"11 个空间量"处理，不主张解剖学对应 | `R77C_BEDPRESS_V2.json[audit]` |

## 7. 统计口径

| ID | 原表述 | 原文出处 | 状态 | 取代者 | 证据 |
|---|---|---|---|---|---|
| E-25 | `variance_split` 的 `sd_fold` 称"配对效应的折间方差" | `r77c_stats.py` R77-C 版 | `RENAMED` | 原实现是**两个模型各自误差的折均值**之间的离散，不是配对差。已重算并改名 `sd_fold_of_paired_diff` / `sd_seed_of_paired_diff` | `R77C_STATS_V2.json[topology.variance]` |
| E-26 | TOST 与差异检验共用一套 Holm | 同上 | `SUPERSEDED` | 两套独立 Holm：`p_holm_diff` 与 `p_holm_tost`；并区分 `equiv_single`（单项）与 `equiv_family`（族内同时等效） | 同上 |
| E-27 | "TOST 未通过且差异检验也不显著" ⇒ 判为"存在可检出差异" | 同上（判定逻辑 bug） | `WITHDRAWN` | 改为四象限：允许"等效且可检出非零差异"；两者都不成立时只写"**证据不足**" | 同上；`test_claim_never_reports_detectable_when_both_tests_fail` |
| E-28 | `I1` 只有 1 个种子，其"重训不确定性"被当作已知 | `_archive/history/R77B_RESULTS.md` | `SCOPE-LIMITED` | 逐格记录 `n_seeds_per_variant`；`retrain_var_available=False` 时不得声称已估计重训方差 | `R77C_STATS_V2.json` |

## 8. 理论表述（§2.4）

| ID | 原表述 | 原文出处 | 状态 | 取代者 | 证据 |
|---|---|---|---|---|---|
| E-29 | "人体运动链/骨链先验**无效**" | 早期文档 | `SCOPE-LIMITED` | 仅在被测 JAPI 协议（refine=0、宽度 32、`H_opt/H_test` 扰动族）下 TOST 等效。**不得**推广为"所有解剖结构先验无效" | `R77C_STATS_V2.json`、`_archive/history/R77B_RESULTS.md` 修正表 |
| E-30 | "父节点误差**传播**到子节点" | 早期文档 | `SCOPE-LIMITED` | 只观测到**相关结构**（r≈0.44、斜率≈0.65），非因果传播 | `R77B_TOPO.json` |
| E-31 | "一阶可加代理**失效**"（普适） | 早期文档 | `SCOPE-LIMITED` | 仅限 k=4–12、`region_mean`/`full`、energy/randA、本 JAPI 协议；且必须同时报绝对误差 | `ADD69.json`、`R77B_PERT.json` |
| E-32 | C3.3 锐界可作"未知扰动风险保证" | `ALGORITHM_MASTER.md §C3` | `SCOPE-LIMITED` | 只在**实际采样范围**（k=4–12）与本次扰动/布局族内成立；k>12 未采样不可推断 | `R77B_C3.json` |
| E-33 | "标准化读数 1.6 的卡死" = 实体传感器**满量程故障** | `r77c_pert.py` 注释 | `SCOPE-LIMITED` | 是**数字模拟**（把标准化读数置 1.6），不是硬件故障实测 | `r77c_pert.py`、`p_b/tests/test_r77c_methods.py` |
| E-34 | "鲁棒布局**通过**挑低信息量区来规避饱和" | `_archive/history/R77C_RESULTS.md §4` | `SCOPE-LIMITED` | 无直接证据（未做逐区饱和诊断），只能作为**解释性假设** | — |


---

## 8b. R77-Final-Patch 新增条目（统计口径与计算公平性）

| ID | 原表述 | 原文出处 | 状态 | 取代者 | 证据 |
|---|---|---|---|---|---|
| E-37 | BedPress `summary[*].err_raw_subject_equal` 是"主体等权" | `R77C_BEDPRESS_V2.json`（R77-C/D 产出的 `summary` 块） | `SUPERSEDED` | 13 名受试者在 3/3/3/2/2 不等大折里，"每折主体等权再对 5 折等权平均"得到的是**折等权**（与 `err_raw_config_equal` 逐位相同）。真主体等权：energy **3.191343**、uniform 3.463465、random 3.327128、greedy_fixed **2.808697**、jago 2.834561（n=13）。排序不变 | `r77c_derive.bedpress_agg`、`T6/T7` |
| E-38 | "鲁棒搜索把最坏风险降低 **44.7%**"（把 50.14→34.87 标成 −44.7%） | `README.md §2`、`PROJECT_OVERVIEW.md §5`、`PAPER_GUIDE.md §4`、`COAUTHOR_GUIDE.md §2`、`ALGORITHM_MASTER.md §5.3` | `SUPERSEDED` | **两个分母不同的比率**：`I_abs = 30.4506%`（最坏绝对 50.140→34.872 px）、`I_damage = 44.7040%`（最坏损伤 34.482→19.067 px）。旧写法把损伤率贴到绝对误差上 | `r77c_derive.robust_rates`、`VERIFIED_DATA_MASTER.md §8.1` |
| E-39 | "各搜索方法 **300 次评估上限**，等计算预算公平比较" | `VERIFIED_DATA_MASTER.md §8` 标题行、`FIGURE_GUIDE.md` B4 元信息、`PAPER_GUIDE.md` | `SUPERSEDED` | 声明上限 200/300，记录用量 200–3181。`nominal_opt` 的 200 **从未生效**（`_JointWrap.calls` 不自增）；其余只在循环边界检查。只能称"**相同标量测量预算**"，不得称等计算预算 | `r77c_derive.budget_audit`、`LIMITATIONS_AND_FAILURES.md L24` |
| E-40 | "联合粒度优化**普遍无效**"、"`region_mean` 在所有线性标量预算下**必然全局最优**"、"**已充分探索**全部粒度组合" | `AGENTS.md §4`、`LIMITATIONS_AND_FAILURES.md`、`KNOWLEDGE.md` | `SCOPE-LIMITED` | 只能写"在所实施的搜索空间 / 成本模型 / 评价协议下无净增益"。可达空间受限：满预算 `region_mean` 起点、升粒度须先释放标量、邻域以换区为主、只接受严格改进 | `VERIFIED_DATA_MASTER.md §9.3`、`r77c_derive.gran_attribution` |
| E-41 | H_OPT 的 41%–46%（损伤）被当作"鲁棒改善率"通用于未优化扰动 | `README.md §2`、`PAPER_GUIDE.md`、`ALGORITHM_MASTER.md §5` | `SCOPE-LIMITED` | H_TEST 上同一批布局只剩 `I_abs = 3.299%`、`I_damage = 23.697%`。H_TEST 的 4 类扰动**曾在项目历史研究中被考察**，只是未进入本轮搜索目标 ⇒ 既不是泛化率，也不是"完全未接触的扰动分布" | `r77c_derive.robust_rates`、`VERIFIED_DATA_MASTER.md §8.2` |
| E-42 | "鲁棒收益来自布局×粒度联合优化" / "IACS 交互代理解释了鲁棒收益" | `ALGORITHM_MASTER.md §5`、`PAPER_GUIDE.md` | `WITHDRAWN` | 6 个鲁棒方法的 5 折最终布局**全部**是 `region_mean`（12/12 读数）；代理 ρ=0.11–0.28，5/5 折退回真实评估。收益归因于**固定粒度条件下的任务导向鲁棒布局优化** | `r77c_derive.gran_attribution`、`VERIFIED_DATA_MASTER.md §8`、`ALGORITHM_MASTER.md §5.3b` |

> 这 6 条由 **R77-Final-Patch** 收口：全部为**口径/表述收窄**，没有一条改动算法、重训权重或重跑搜索。
> 冻结证据 JSON（`R77C_*_V2.json`、`R77C_JOINT.json`）**逐字节未动**；修正只发生在派生层
> （`_evidence/r77c_derive.py`）与文书层。

---

## 8c. 最终文字收口（2026-12-15，无数据变更）

| ID | 原表述 | 原文出处 | 状态 | 取代者 | 证据 |
|---|---|---|---|---|---|
| E-43 | "候选只需解 **51×51** 子矩阵"、"增广 Gram **577×577**"、"无内核需 **~10³ 倍**" | `ALGORITHM_MASTER.md §3`、`VERIFIED_DATA_MASTER.md §7`、`PROJECT_OVERVIEW.md §3`、`_evidence/r77c_fast.py` 注释 | `SUPERSEDED` | 实际维度：648 特征列（72 × 1/3/4/1）⇒ 增广 Gram **649×649**；单候选只解 **(m+1)×(m+1)**（12 区 `region_mean` ⇒ 13×13），`m` 随候选变，**不存在固定 51×51**。649² 是**元素数**、不是每次求解的计算量。删除未实测的加速比，只保留实测 `max\|Δ\|=4.5e-8` 与 ≈40 µs | `r77c_fast.py: D=648`、`selftest` |
| E-44 | "`B` 个标量预算"被读成"`B` 个传感器 / 与硬件能耗对应" | `README.md §1`、`PROJECT_OVERVIEW.md §1` 的"硬件假设" | `SCOPE-LIMITED` | `B` 是**标量输出个数**预算，**不等于**实体传感器数量、底层采样点数（`samples`，一个 `region_mean` 走 224 px）或硬件能耗。算子作用在**标准化对数场**上 ⇒ `region_mean` 是 log 域均值，**不是**物理平均压力（未换算 kPa） | `r77_measure.py` 三本账、`VERIFIED_DATA_MASTER.md §3` |
| E-45 | 主体级 95% CI / TOST 被当作"总体泛化区间 / 重训后仍成立" | `PAPER_GUIDE.md`、`COAUTHOR_GUIDE.md`、`REPRODUCIBILITY.md` 的统计段 | `SCOPE-LIMITED` | 全部外层区间是**条件推断**：条件于固定权重、固定折划分、固定 2,000 帧/折；**不覆盖**重训、模型/超参选择、训练折重叠。`0.30 px` 是**度量等效裕度**，**不是临床阈值**。可写上界："在固定模型与固定划分下，主体级条件差异为 X [lo, hi]" | `LIMITATIONS_AND_FAILURES.md` L8 / L18 |

> E-43/E-44/E-45 均为**表述纠正**：没有重算、没有重绘数值、没有改协议或权重。
> `FIGDATA.json` 仅 `B5_bedpress.meta` 增加 `label` 字段与两条 `claims_not_supported`，24 个面板的
> 数值与字节未变。

---

## 8d. 投稿前最终定向审核（2026-12-16，四处明确文档错误 + 证据补强）

| ID | 原表述 | 原文出处 | 状态 | 取代者 | 证据 |
|---|---|---|---|---|---|
| E-46 | "在线性标量成本下每区 1 读数最省，最优解**恒为**全 `region_mean`" | `VERIFIED_DATA_MASTER.md` N-01 行、`PROJECT_OVERVIEW.md` §3、`ALGORITHM_MASTER.md` §5 | `SCOPE-LIMITED` | 只能写"在所实施的受限搜索空间（满预算 `region_mean` 起点、升粒度须先释放标量、邻域以换区为主、只接受严格改进）内，最终布局均选 `region_mean`（6 方法 × 5 折）"，**不能**推出全局最优 | `R77C_CONFIRM.json`、`r77c_derive.gran_attribution` |
| E-47 | 鲁棒收益归因于"布局与粒度联合优化" / "联合（布局×粒度）搜索" | `LIMITATIONS_AND_FAILURES.md` X3、`README.md` 已知边界、`PAPER_GUIDE.md`、`ALGORITHM_MASTER.md` §5 | `WITHDRAWN` | 归因改为**固定粒度（`region_mean`）下的名义精度约束鲁棒布局优化**；粒度维度本身无净增益 | `R77C_CONFIRM.json:folds[*].layouts`、`r77c_derive.gran_attribution` |
| E-48 | "BedPress 五折 3/3/3/2/2，折等权会被大折主导" | `REPRODUCIBILITY.md` §9 第 9 条 | `SUPERSEDED` | 方向写反：折等权均值（每折算主体均值再对 5 折等权）让**小折中的单个主体获得更高权重**（大折主体被多除一次），故折等权 ≠ 主体等权；主体等权须跨折池化每人 1/13 | `r77c_derive.bedpress_agg`、`R77C_BEDPRESS_V2.json` |
| E-49 | "评估侧 2,000 帧、内层 60 人"被推广到全部实验 | `README.md` §7、`LIMITATIONS_AND_FAILURES.md` L6/L7/U8、`PAPER_GUIDE.md`、`HANDOFF.md` U8、`KNOWLEDGE.md` K23 | `SCOPE-LIMITED` | 该限制**仅适用于历史 R69–R75 冻结 JAPI 链**（每折 2,000 帧 spread 子集仍覆盖全部测试主体；内层 4 组训练 60–62 人，非恒 60）。现行 R77-C/D 使用完整外层测试折（2,835/2,835/2,700/2,700/2,700 帧；21/21/20/20/20 主体）与设计侧 25% 主体划分（61/61/62/62/62 训练、20 验证，与外层测试零交集），无 60 人内层限制 | `R77C_COVERAGE.json`、`r55_data.py::folds`、`r77c_common.py::outer` |

> 以上四条为**表述纠正**，未改算法、权重、协议或冻结证据字节。同日新增证据（不改旧结论）：
> 固定布局复算逐位一致（max|Δ|=0）；`figdata-final-3`；C4 增加主体聚类条件 95% CI 误差棒；
> T5 尾部扩 CI 列，新增 T10（有限敏感性）与 T11（确认统计）。

---

## 9. 保留但不再作为主张的阴性结果（不撤回，作为方法边界）

| 编号 | 阴性结果 | 证据 |
|---|---|---|
| N-01 | JAGO 未超固定粒度贪心（+0.136 / +0.047 / +0.026 px，等效） | `R77C_STATS_V2.json`、`R77C_BEDPRESS_V2.json` |
| N-02 | IACS 交互代理 5/5 折失效（ρ=0.111–0.276） | `R77C_IACS_V2.json` |
| N-03 | 拓扑先验在所测协议下无可检出收益 | `R77C_STATS_V2.json` |
| N-04 | 位置元数据通道活跃但无可利用收益、方向不稳定 | `R77C_MLP_POS.json`、`R77C_SHARED_POS.json` |
| N-05 | `masked Ridge` 只值 0.05–0.14 px | `R77C_STATS.json` |
| N-06 | C3.3 尖锐区间界在真实模型上不可用（单调/次模/凹性大面积不成立） | `R77B_C3.json` |
| N-07 | 共享解码器绝对误差不可用于能力结论（80 epoch 反而更差） | `R77C_SHARED_CONV.json` |
| N-08 | 同标量预算随机搜索在名义约束下几乎必然不可行（设计侧 0/5、外层 1/5） | `R77C_IACS_V2.json` |
| N-09 | "等计算预算公平比较"不成立：声明 200/300，记录 200–3181 | `r77c_derive.budget_audit` |
| N-10 | 联合（布局×粒度）搜索在所实施空间内最终布局全为 `region_mean` | `r77c_derive.gran_attribution` |

---

## 10. 引用纪律（写作时逐条对照）

1. **地板成对**：任何 px 数字要说明与哪个地板、哪个折集合、哪种聚合一起算。
2. **等效 ≠ 不显著 ≠ 无影响**：三种说法分别对应 TOST、差异检验、以及"两者都不成立"。
3. **单项 ≠ 多项同时**：族内 m 个格子各自等效，不等于"这 m 项同时等效"。
4. **px 与 % 不混**：像素差一律写 px；相对量一律写 %；不使用"百分点"表述像素差。
5. **参考定义必须声明**：名义约束的参考是"名义最优布局"还是"能量序布局"，两者可行域差异极大。
6. **绝对与相对损伤不互替**：`worst_abs`（px）与 `worst_rel_damage`（%）必须同时给。
7. **经验满足 ≠ 严格保证**：约束满足率是实测比例，不是定理。
8. **不跨数据集比误差**：SLP 是 px，BedPress 是原生质心单位。
9. **两种改善率不互换**：`I_abs`（分母 `W_ref≈50 px`）与 `I_damage`（分母 `D_ref≈34 px`）；
   写百分数必须说明是哪一个（E-38）。
10. **折等权 ≠ 主体等权**：BedPress 五折 3/3/3/2/2，主体等权才是主口径（E-37）。
11. **声明上限 ≠ 实际调用**：记录值 200–3181，只作同标量预算比较（E-39）。
