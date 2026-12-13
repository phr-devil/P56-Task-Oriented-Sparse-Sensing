# P56｜论文写作接力与主张证据索引（R77-A）

## 1. 使用方法与科研定位
科学基线：R74 `c99489969a642ae1b9078c3e34f59d7424628ad4`（主线 R72 + 理论 T05-C），R76 交付标签 `v1.2-r76-delivery`（`2c7d99f6`）。R75 增加写作/图表导航与 14 通道勘误，R76 补齐入口与缺失原始证据，R77-A 做科学正确性修复与统一实验基础（**不改任何冻结数字**，只修正口径与补齐接口）——均不是新实验、独立复现或已投稿论文。**写作取数的唯一机器源是 `_release/PAPER_TABLE77.json`**（14 条，带统计总体/样本范围/CI/边界）；它与旧 JSON 冲突时以它为准，并注明旧值。Manuscript ID: NOT_ASSIGNED。先记录实际 Git SHA，再读 README、manifest.json、AGENTS。本文件限定**写作口径**；冻结文档、代码和原始结果保持原样。若数据源之间冲突，保留原件并说明核对结果，未核实的数字不写入正文。所有引用须附实际路径/键/公式/Run ID。

**建议题目（可改）**：Task-Oriented Sparse Pressure Sensing: Conditional Information Value and Decoder-Dependent Reliability Limits
研究对象是 SLP 床垫压力场上的人体卧床姿态估计（14 个二维人体关节），不是手部姿态。72 个读取区域是人为划分的 12×6 网格，每区 16×14 压力像素，不等于单个真实 taxel/ADC。科学问题：有限读取预算下的任务精度、名义选点与扰动可靠性是否可由简化指标确定；不同解码器、扰动算子、上下文如何影响结论。目标不是声称已发明普适鲁棒选点算法。以任务相关读出设计、两级不可辨识反例、解码器条件下的实证为主线。最近邻及原创差额见 theory/REFERENCES_INDEX.md 与 theory/THEORY_HANDOFF.md §7；文献仅既有定向检索，书目及全文优先权待确认，不宣称首创/SOTA。

## 2. 建议论文组织（规划，不是已完成稿）
| 章节 | 内容与来源 |
|---|---|
| Introduction | 任务导向稀疏测量、预算限制、可靠性评价的信息不足；PROJECT_OVERVIEW §1、theory/THEORY_HANDOFF §1/7；以实际床垫任务为例，不写硬件加工或实体失效实验。 |
| Theory | theory/THEORY_MASTER §1–4，C1 双布局同名义 Bayes 平方风险但噪声敏感性不同；C2 方向/高阶反例；C3 代数分解、条件锐界；A01–A09 仅必要者入补充。命题成立条件照录；实际欧氏误差与平方风险不混用。 |
| Methods | ALGORITHM_MASTER §1–7 + 实际实现：JAPI、严格嵌套 OOF、nomopt、逆向设计、数字扰动与跨解码器；同主体/场景、设计侧和外层留出分离，明确基线是否池内。 |
| Results 1 | 经验误差-预算关系与名义选点；FINAL67 / KSTAR66 / XDECANA72.q4_external。 |
| Results 2 | 数学反例与合成验证（不是床垫实测）；T02/T03 增量/T04 原始脚本与 EVIDENCE.json。 |
| Results 3 | 真实压力数据上的数字扰动与解码器反证；PERTANA71 / XDECANA77（修正 pp 分母），样本集合与单位见 FIGURE_GUIDE。**跨解码器比较必须先声明测量信息**（JAPI 全场 896 px vs 岭 4–12 标量），否则比较无效。 |
| Results 4 | 鲁棒重排阴性结果、候选选择评价条件的修订、逆向设计经验工具；ALG71/ALG71F/RESTAT72/DESIGN71。 |
| Discussion | 区分存在性定理、代数恒等式、合成验证、实证动机与待验证机制；如实说明单库、弱岭、模拟扰动、功效、无全文原创性核证。 |

## 3. 主张—理论—实现—证据
| 主张 | 数学/实现 | 实际证据与允许解释 | 图数据 |
|---|---|---|---|
| 预算与名义误差 | theory/THEORY_MASTER §1,A04；_evidence/r63_japi3.py JAPI/Trunk, make_batch, gauss_nll | FINAL67.json[table][str(k)][plain]：k=1..12 中已测预算；KSTAR66.json[folds/summary] 另为经验预算曲线。不同协议不可拼成一条曲线。不是 Bayes 极限或硬件物理下界。 | G0, F9 |
| 任务导向选点 | _evidence/r66_oof2.py inner_groups; r67_sel.py score/greed/greed2/load_net；ALGORITHM_MASTER §2 | FINAL67 配对主体 bootstrap；XDECANA72.q4_external（15 个岭口径×预算格子，每格六个基线），正差为基线误差较高；JAPI k4 energy 同解不是胜出。不是全局最优、独立 15 次实验或跨数据库证明。 | G0, G1 |
| C1 名义风险不足以确定可靠性 | theory/THEORY_MASTER §2 C1.1/1.2；theory/56_sub_T02/t02_reliability.py | 同目录 T02_EVIDENCE.json[equal_pairs,random_checks] 合成（TC1 为其示意图）；真实 X1/X2/X3 只是动机，不证明同 Bayes 风险或近奇异性。 | 理论示意 TC1/合成 |
| C2 局部标量损伤不足以确定整体风险 | theory/THEORY_MASTER §3；theory/56_sub_T03_increment/t03_interactions.py | T03_INCREMENT_EVIDENCE.json[example,context_reversal,nonlinear]（TC2 为其示意图）；ADD69.json 给出 R69 的可加性 A/B/C 分解，R71 §3.3 / F8 支持所测协议一阶预测局限，未验证真实方向相消为主因。 | 理论示意 TC2, F8 |
| C3 条件分解与有限测量界 | theory/THEORY_MASTER §4/A08；theory/56_sub_T04/t04_subset_risk.py | T04_EVIDENCE.json[checks]；C3.1–2 为代数恒等式，C3.3 要求单调次模或平均曲线离散凹且非降、精确端点；未在真实 JAPI 验证条件或风险覆盖。 | 理论示意, F8 |
| 解码器与扰动依赖 | _evidence/r71_lib.py resolve71, subset_rule, zero_mean_pairs；r71_pert.py；r72_xdec.py Ridge, fit_model, run_fold；r72_xdec_ana.py | PERTANA71.summary / rows, XDECANA72.q1_magnitude/q2_transfer/flags；岭五个口径三预算方向反向，弱对照不等价于强解码器，不隔离特征、模型容量、掩码处理或 softmax。 | F1/F2/F7 |
| 重排与评价条件 | _evidence/r71_alg.py/r71_alg4.py, r70_sig.py re_stats/mdd_of/boot_cluster/contrast, r72_restat.py | ALG71, ALG71F, RESTAT72；比较族 m=40/12；DiffRob3 未见规则 −0.014 px；早期 −0.303 撤回；同时发生多项修订，不能将差额全部唯一归因于选择耦合。 | F3/F4/F6/F6b |
| 逆向设计 | _evidence/r71_design.py；ALGORITHM_MASTER §5 | DESIGN71.rows 的 ε=14/16 满足率及 KSTAR66 每折测试序列；rob6 约+5 pp 未检验。不是前瞻性人群保证或未知扰动认证。 | F5/F9 |

## 4. 写作必须遵守的科学边界（覆盖旧文档中的强措辞）
- 真实 SLP 记录 13,770、102 名主体、5 外折（21/21/20/20/20），按主体划分。SLP 的覆盖条件/同姿态重复不是独立主体；评估帧抽样见 DATA_SPLITS 和运行脚本。单位是归一化关节欧氏误差乘 209.57 px；不当作 mm/MSE。14.92（选定布局）与 15.36（池均值）不可混用。
- **关节语义（R75 勘误 / R76 统一）**：正文与图注一律用官方 SLP 名序（`R75_ERRATA.md` §2），旧名 `LShin/LHand/LFoot/Waist` 不得再用。原 JAPI 的 `ORDER/PARENT` 是**按数组下标固定写死的连接表（fixed-index connectivity）**：13 条父子边中 5 条与解剖父子一致、2 条方向相反、1 条左右髋横向、5 条跨身体（旧文"7 条解剖相邻"是无向计数，偏乐观）；它**不是人体解剖拓扑或骨链**，不得写成"运动链先验""骨链约束""解剖先验"。W1–W3 已撤下。N3（R60 硬上限重算）**已在 R77-A 完成并确认结论成立**（42.2% @5% / 49.0% @50%，对应官方踝+腕 `[0,5,6,11]`）；N1（正确骨链重训）、N2（真远端专项）、N4（左右手性）**仍未做**，不得当已解决。逐关节数字的 `energy` 序列均值 15.17/12.81 px 与主表 14.92/12.24 不同，不可互换。
- 所有缺测/偏移是对真实压力数据施加的数字干预，不是物理脱落实测；whole 移全部，partial 移部分，zeromean 平衡符号，dropm 改掩码。风险可改善；不宣称位移必然降低信息、预算通道普适无效、次可加必然次模。
- R71 k=12 的 +5.37/+5.14/+8.04/+23.90% 是指定布局的 JAPI 相对误差增量（F1 实际 n=30）。R72 岭结果来自各自候选池和不同特征口径；不能未经逐行配对核对宣称两组每个布局完全一致。跨解码器的观察方向相反，但不是 15 个独立检验；补 mask 不足以隔离原因。保留反例与实际结果并列。
- **百分点差 ≠ 相对变化**（R77-A 修正）：`100(a−b)/R_nominal` 是 pp，`100(a−b)/b` 是相对变化。R72 的 `pair_zm_minus_partial_pp` 实际是后者，正确 pp 为 **−15.7~−26.9**（旧标 −12.6~−19.6）；**15/15 方向判定一条未翻转**，结论不变。两套数各有明确名字（`pair_*_pp` / `pair_*_relpct`），引用时须说明用的是哪个。
- MDD 是功效阈值，不是 p 值或显著性检验；RESTAT72 的旧 verdict 是原报告判定，ALG71F has_ci=false，不能写“统计显著”或画虚构 CI。F6 中 cluster CI 的统计假设及比较校正需单独确认；不使用星号。无显著差不等效；退化自比较不是等效。不要复述内部不一致的显著条目总数。报告统计均非独立复现。
- nomopt 是已测候选中默认选择器；有些鲁棒方法改善共模但付出名义/其他轴代价，不能无权重宣称净亏或全局支配。岭上的名义代价换共模改善也需保留。ECR/DiffRob 等退役不代表所有鲁棒设计不可能。
- 9.5 px 阈值在 f0 未达，但 KSTAR66.summary 有 f2、f4 在 k=72 达标；不能写“72 区内普遍不可达”。零信息常数基线不是严格 Bayes 地板；容量/训练试验不能证明数据固有下界。
- 理论原包 THEORY_HANDOFF（T05-C）覆盖 T05-A/B 当时未读取 R72 的实证状态。C1–C3/A01–A09 的原证明未修改，数学首创未核验。输出交互、注意力、几何破坏机制均不得当作已实证唯一原因。
- 旧 VDM 是冻结报告索引，不是覆盖可核验原始 JSON 的命令；具体冲突见 FIGURE_GUIDE。不能用报告中的手工转录数值覆盖同口径机器源。MECH66/MEAS67/ADD69/REG69_f*/REP69/CTXANA70 已在 **R76 入仓**（`_evidence/r62_out/`，生成脚本 `r66_mech.py`…`r70_ctx.py`）；它们是 R66–R70 的单库单模型读数，引用时仍标探索性/报告级，不因入仓升级为已验证规律。无机器源可重绘的条目仍须明确缺口，不补造。

## 5. 写作与复现工作流
1. 先用 manifest 索引确认理论与代码，按 FIGURE_GUIDE 取已有数据；运行 tools/plot_paper.py 或按同一数据重画，给每个图记录来源键、样本单位、误差棒含义和版本。图号 F/G 是资产 ID，非论文固定图号。
2. 生成稿件时每一条实证数字可回查机器源；理论使用原 LaTeX 与证明，C1/C2 为存在性反例、C3.3 为条件界。已有代码保留，若伪代码与实现冲突，查实际函数；缺失证据写明。引用前核实 REFERENCES_INDEX 的真实书目，不编造作者、DOI 或优先权。
3. 未获授权不启动训练、不更新冻结权重/协议、不上传 SLP。仅写稿/重画已有数据不需要原始数据；真正复现须按 REPRODUCIBILITY、_data_staging/README 和 tools/README 获取许可、重建缓存、记录环境与数据身份。npz 压缩字节差异不证明数组等价；没有参考数组时不得把重建缓存宣称逐元素相同。
4. 研究缺口：独立数据集、强解码器、物理扰动、同帧输出分解、形状约束验证、统计功效及文献全文核证，见 LIMITATIONS_AND_FAILURES 与 theory/THEORY_HANDOFF §8。合作作者可在新授权下继续，不为完成写作强行补实验。

本文件为导航与保守写作口径，不是完整独立理论审计；原科学材料保持冻结。

---

## R77-B 增补（2026-12-13，commit 见交付记录）

本节由 R77-B 追加，不覆盖以上任何冻结内容。**唯一权威结果文档：`R77B_RESULTS.md`**。

- 统一基础：`_evidence/r77_contract.py`（观测契约 v2）、`r77_measure.py`（五算子公平成本）、
  `r77_train.py`（正式训练 + 严格内层 α）、`r77_c3.py`（欧氏/平方双口径）、`r77_fig.py`（FIGDATA77 入口）。
- 拓扑受控（5 折 × 2 种子 / I1 为 seed 0）：`A1−L1 = +0.029 px (Holm p=0.176，NS)`、
  `A1−I1 = +0.249 px (Holm p=2.2e-16，有链更差)`、`L1−L0 = +0.129 px (全局归一化泄漏仅值 0.13 px)`。
- 多粒度：同 k 下 `sub2x2` 最优、`point` 最差；同 12 标量预算下
  `region_mean(12区)=15.99 < sub2x2(3区)=16.54 < region_stats(4区)=17.12 ≪ point(12点)=18.21`，
  `full` 在 B=12 不可行。
- 解码器：MLP 在 18/19 个格子优于同信息岭回归；`full+ridge` 是伪强对照（比零信息基线还差 0.17–0.78 px）。
- 扰动：损伤排序**不是数据属性**——k=8 下同一批读数，1 区位移对 JAPI 是 +0.31 px、
  对 MLP 是 +18.09 px；R72 的"缺测 vs 位移"排序在 k / 位置知识 / 解码器上都会翻转。
- C3：欧氏恒等式残差 ≤7e-16、上界 35/35 成立但松 2.4–11 倍；上下文项恒为负且随 k 增大（k=12 达 −0.45）；
  C3.3 的单调/次模/凹性在真实模型上大面积不成立，**尖锐区间界不可用**。
- 证据文件：`_evidence/r62_out/R77B_TOPO.json` / `R77B_DECODERS.json` / `R77B_PERT.json` /
  `R77B_C3.json` / `R77B_GRAN_TRANSFER.json` / `R77B_STATS.json`；图数据 `_release/FIGDATA77.json`
  （`FIGDATA72.json` 逐位未动）。
