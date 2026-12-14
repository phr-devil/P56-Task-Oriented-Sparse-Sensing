# P56｜图表资产与绘制指南（R77-A）

直接从冻结 JSON 画图；不需要原始 SLP/模型权重。所有输出是基于现有数据的重绘，非新实验。建议安装 matplotlib（已有 requirements.txt / ENV.json 记录历史环境），在仓库根目录运行：

```bash
python -m pip install numpy matplotlib
python tools/plot_paper.py --out paper_figures
```

输出 **17 个面板**，每个 SVG、PNG（300 dpi）与图源 CSV，共 **51 个文件**；无需安装 torch。默认输出目录不应覆盖冻结材料；建议保存到未跟踪目录或仓库外。允许按目标期刊调整视觉样式、合并面板，但不改变单位/样本/统计口径。G0/G1 是新增绘制入口，不是新科研数据；TC1/TC2 是**合成构造示意**（不是床垫实测）。F1–F9 是冻结数据资产 ID。

## 1. 实际数据与面板对应
| ID | 数据路径/键 | 内容、单位与绘法 |
|---|---|---|
| G0a/b | _evidence/r62_out/FINAL67.json: ks, table[k].plain.err_px, delta_px, ci | 名义误差 vs k（仅已测 k）；配对差 energy−ours，正为 ours 更好，CI 原始 cluster bootstrap；不把两个误差统计口径混为一体。 |
| G1 | _evidence/r62_out/XDECANA72.json:q4_external | 15 个岭特征×k 组合，各六个基线相对池内 nomopt 的名义误差差值 px；正表示基线更差；热图/表。 |
| F1 | _release/FIGDATA72.json:F1_class_magnitude；PERTANA71.json:summary | JAPI k12，whole 12 区、partial/zeromean/fail 6 区，实际聚合 n=30 个布局-折记录；相对名义 %，棒为 SD 不是 SE/CI。 |
| F2 | FIGDATA72:F2_axis_scatter；PERTANA71.json:rows/order_corr | 同布局 whole vs fail % 散点，30 条；原 layout 字段为 null，勿虚构区域 ID；按 PERTANA71.rows 中 F/bi 查原记录。 |
| F3 | FIGDATA72:F3_algorithm；ALG71.json | 与 nomopt 的误差差值 px，负为更好；列 common/diff_sel/diff_unseen/zeromean/nom；保留代价与改进并列。 |
| F4 | FIGDATA72:F4_coupling；ALG71.json/STAT71.json | 选择相关规则与未见规则比较；成对柱，不能将差直接当作因果耦合量。早期 −0.303 在 R70 报告，仅作撤回历史；终验 −0.014，不把二者当严格控制实验。 |
| F5 | FIGDATA72:F5_design_satisfaction；DESIGN71.json | ε=14/16 px 的已测候选满足率 ×100；无其他 ε 的逐候选库，不插值。 |
| F6 | FIGDATA72:F6_forest；RESTAT72.json:ALG71 | 点与已有 cluster CI；不以 MDD 判断显著；多重比较族40，退化自比较不作独立效应。 |
| F6b | FIGDATA72:F6_forest_fail；RESTAT72.json:ALG71F | 点估计与 MDD 阈值（族12），无 CI；以 x 标记阈值，不画区间。failrob3|fail1 +0.232 不过正确阈值。 |
| F7a/b/c | FIGDATA72:F7_cross_decoder.magnitude/transfer；**XDECANA77**.q1_magnitude/q2_transfer/q3_selection | 五特征×3 k 的 fail/partial 比值及 zm−partial 配对差 **pp**（R77 修正分母：`100(a−b)/R_nominal`；旧 `XDECANA72` 的 −12.6~−19.6 实为相对变化，新值 −15.7~−26.9，方向 15/15 未翻转）。JAPI F1 只作参考，非同布局配对强对照；**且 JAPI 吃全场 896 px、岭吃 4–12 标量，此面板不是同信息对照**；k4 的 170 布局-折 Spearman 热图，不能将 n=170 当独立主体；selection 另有各轴 px。 |
| F8 | FIGDATA72:F8_subadditive；_evidence/R71_RESULTS_2026-12-02.md §3.3 | 仅 D 侧 m=2/3/6/11 已测组合 vs 一阶求和；沿原记录损伤百分比口径，D 与 T 不混。R² 在 m2 为 +0.053，非全部负。 |
| F9 | FIGDATA72:F9_kstar；KSTAR66.json:summary/folds | 各折 g/energy 的经验阈值—最小已测预算；null=未达，不填 0/72/∞；画各折点，注明未达数量，不画理论下界。 |
| TC1 | theory/56_sub_T02/T02_EVIDENCE.json:equal_pairs[fragile/stable].risk_by_noise | **合成构造**（非实测）：三组 ε 下 fragile 与 stable 的同名义风险（噪声方差 0 处同为 ≈0.2）、不同噪声敏感度；横轴 symlog、纵轴 log 的 Bayes risk。用于 C1 反例示意，不能读成实测风险曲线。 |
| TC2 | theory/56_sub_T03_increment/T03_INCREMENT_EVIDENCE.json:context_reversal | **合成构造**（非实测）：同一单区扰动在 isolated 与 in_layout 两种上下文下第 2 分量符号翻转（+1.0 → −1.0）；用于 C2 反例示意，不当作实测方向相消证据。 |

## 2. 必须处理的已知转录/解释差异
- FINAL67 的 k4 plain.delta_px = 0.324108，k12 = 0.570268；VDM §2 配对差分别 +0.13/+0.43 与此不符。G0 使用机器键，同时报告该键的 CI，不混用表内其他统计量。FINAL67.ks 不含 72；全读出点另查 KSTAR66 等，不拼接。
- F1/F2 真实汇总长度 30，R71 标题“5 折×16 布局”描述原覆盖而非实际绘图样本数；旧 VDM §5 “5折×34”不能作为 F1 样本数。F7 岭不同格子的有效记录数见 magnitude 各 n，不能直接把两组写成相同配对集合。
- F7 transfer 的 pool 原始 q2_transfer：nom=0.333651, whole=-0.000673, partial=-0.404974, fail=0.024583；VDM 中 pool 旧转录值不同。用实际机器值，不能写所有 fail 都负或全体排名绝对不迁移。XDECANA72 含 NaN，Python json 可读取；非有限项作为缺失，禁止补0。
- F8 m2 的 +0.053 与 VDM 的 −0.05 不同；R71 §3.3 D 行和 FIGDATA 一致。其余 D 行负，只支持已测组合的一阶预测局限。
- F9 9.5 px 的 g/energy 五折结果为 [null,null,72,null,72]。f0 未达与普遍不可达不同；空值不要插值。
- F6b 不含 CI，原 verdict 含“显著变差”仅指报告 MDD 判定，不可升级为推断显著。R71/R72 的显著条目计数文字不一致，不在图中统计星号。
- 原始 MECH66、MEAS67、ADD69、REG69_f*、REP69、CTXANA70 已在 **R76 入仓**（此前本地存在但被 `.gitignore` 挡住，R74/R75 误登记为缺失）。F8 的 `measured_D` 与 `CTXANA70.json[curve]` 逐值一致（2.217/3.143/5.067/6.409），因此 F8 可追溯到机器源；MECH66/MEAS67/ADD69/REG69/REP69 可按 `_evidence/r66_mech.py`…`r70_ctx.py` 重跑。**但**这些是 R66–R70 的单库、单模型结果，仍按 `VERIFIED_DATA_MASTER` 的档位引用（探索性/报告级），不因文件入仓而升级为已验证规律。
- **关节命名（R75 勘误 / R76 统一 / R77-A 落实）**：F1–F9 全部没有关节维；TC1/TC2 是数学合成构造，不含 SLP 关节标签。若新增逐关节面板或图注，必须使用官方名序（`R75_ERRATA.md` §2），数据源写 `JOINT67.json[per_k]`；该序列的 14 关节均值为 15.17/12.81 px（k=4/12，`energy` 布局），**不可与主表 14.92/12.24 混用**。图注不得再出现 `LShin/LHand/LFoot/Waist` 等旧名。**"真远端"必须写 `R_Ankle/L_Ankle/R_Wrist/L_Wrist`（`[0,5,6,11]`）**；R60 的 42.2%/49.0% 正是这四个关节的份额（已复算确认），不要沿用旧的 `LFoot/RHand` 标签。
- **R77-A 之后画图的三档状态**（合作作者按此判断能不能用）：
  1. **可直接用**：G0a/b、G1、F3、F4、F5、F6、F6b、F8、F9、TC1、TC2 ——不涉及本轮修正的语义/分母。
  2. **需换数据源后可用**：F7a/b/c ——把 `XDECANA72` 换成 `XDECANA77`（只影响两个 pp 字段，其余逐位相同）。
  3. **必须等 R77-B 新训练**：任何"骨链 vs 无链""多粒度测量 vs 多解码器""新预处理"的面板——目前 `anatomical`/`independent` 无权重，画出来只能是结构示意。
- **不得再画**：W1–W3 三张（"误差在骨段方向"等已撤回，见 `R75_ERRATA.md` §6.3）。

## 3. 理论图与论文编排（可由合作作者重组）
建议 5 个主图组：研究系统/严格嵌套协议（根据 ALGORITHM_MASTER §1–3 与代码绘制示意）、任务预算与选点 G0/G1/F9、两级不可辨识 C1/C2 的数学示意（MASTER §2–3 与 T02/T03 JSON）、解码器反证 F1/F2/F7、选择方法与限制 F3/F4/F5/F6/F8。理论图必须标注 mathematical construction / synthetic，而非实验。流程图不编造硬件照片或实验设备；可在 caption 中给出处。图组只是建议，不固定期刊格式。

所有数据的证据索引见 PAPER_GUIDE.md；原始工件优先于不一致的人工摘要，冻结文件不修改。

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

---

## R77-C/D 增补：7 个面板 + 9 组表格（R77-D 修正后）

本节由 R77-D 重写，**取代 R77-C 同名小节**。
**入口：`python _evidence/r77c_fig.py --render _release/fig77c`**
**图数据：`_release/FIGDATA77C.json`（v2，每面板带 `meta`）**
**表格：`_release/fig77c/tables/*.csv` 与 `*.tsv`（UTF-8 无 BOM，Origin/pandas 直接读）**

| 面板 | 科研目的 | 数据源 | 单位 / 误差棒 | 可支持的 claim |
|---|---|---|---|---|
| `C1_joint.png` | 七方法 × 两预算的外层测试误差 | `R77C_JOINT.json` | px；误差棒 = 5 折 `sd_fold`；虚线 = 地板 20.20 | 任务导向布局 ≫ 能量/均匀/随机 |
| `C2_transfer.png` | k=12 跨粒度迁移惩罚 | `R77C_TRANSFER.json` | %（相对目标自身联合布局） | 粒度错配代价小（0.5–2.3%） |
| `C3_equivalence.png` | 拓扑/归一化森林图（k=12） | `R77C_STATS_V2.json` | px；误差棒 = 主体级 bootstrap 95% CI；点线 = ±0.30 裕度；蓝=族内等效、红=未通过 | A1−L1 等效；A1−I1 可检出；L0−L1 等效但可检出 |
| `C6_joint_equiv.png` | JAGO vs 六基线森林图 | `R77C_STATS_V2.json` | px（负=JAGO 更好）；CI 同上 | JAGO ≫ energy/uniform/random；= greedy |
| `C4_robust.png` | 名义 vs 最坏（六方法） | `R77C_IACS_V2.json` | px | 约束内削减 41–46%；无约束 64.7% 但 0/5 可行 |
| `C5_bedpress.png` | BedPress 原生任务五方法 | `R77C_BEDPRESS_V2.json` | 原生质心单位；误差棒 = 5 折 sd | 方法论在独立数据集复现 |
| `C7_mlp_position.png` | 位置通道三变体（全 0） | `R77C_MLP_POS.json` | px（known−unknown） | specialist 位置效应恒 0（机制：零梯度+weight decay） |

### 表格清单（Origin 用）

| 表 | 行数 | 关键列 |
|---|---|---|
| `T1_joint_layout` | 14 | `budget_scalars, method, err_px_mean, err_px_sd_fold, scalars_used, zero_info_px` |
| `T2_transfer_grid` | 48 | `kind_from, kind_to, k_regions, err_px_test` |
| `T3_topology_equivalence` | 36 | `layout, pair, k_regions, mean_paired_px, ci_lo, ci_hi, p_holm_diff, p_holm_tost, equiv_single, equiv_family, claim` |
| `T4_joint_equivalence` | 12 | `budget_scalars, rival, jago_minus_rival_px, ci_lo, ci_hi, p_holm_diff, p_holm_tost` |
| `T5_robust_design` | 6 | `method, nominal_px, opt_worst_abs_px, opt_worst_damage_px, worst_abs_drop_px, worst_rel_damage_drop_frac, *_feasible_frac_*` |
| `T6_bedpress` | 5 | `method, err_native_config_equal, sd_fold, err_native_subject_equal` |
| `T7_bedpress_paired` | 4 | `pair, mean_diff_native, sd, se, ci_lo, ci_hi, n_subject` |
| `T8_mlp_position` | 6 | `k_regions, variant, position_effect_px, sd_fold` |
| `T9_decoders` | 36 | `k_regions, condition, decoder, err_px_mean, sd_fold` |

### 不画的面板（明确缺口，不生成占位图）

- SLP 医院场景：数据无 `site` 标签（13,770 帧全 0）。
- SetDecoder 收敛曲线：只有 25/80 epoch 两个点，不足以画曲线，以表格形式写在结果文档。
- 任何"预测/外推"曲线：未做外推实验，不画。

### 与旧图的关系

`FIGDATA72.json` + R76 面板：**保留、逐位未动**。
`FIGDATA77.json` + R77-B 面板：**保留但降级**（拓扑与粒度部分结论已被
`R77C_STATS_V2` / `R77C_TRANSFER` 取代，引用时须加勘误注）。
`R77B_GRAN_TRANSFER.json`：**撤回**，不得再据其作图。
