# R77-A｜科学正确性修复与统一实验基础

> 分支 `r77-a-fix`，基线 `v1.2-r76-delivery`（`2c7d99f`）。
> 性质：**代码/统计/协议修复 + 既有数据复算**。不重训、不改冻结权重、不改理论原件、
> 不覆盖 R76 交付面。R77-B 才做新训练。
> 所有"已修复"项都有可跑代码与测试；所有"待验证"项都明确标未运行。

---

## 0. 一句话结论

R76 的科学结论**没有崩塌**：主表、聚合读数、冻结权重、理论原件全部保持。
但存在四类真问题：

1. **语义层**：关节名在 R55–R76 一直错位（R75 已定位），模型内的拓扑表从未真正修过；
2. **测量层**：JAPI 与岭回归的"架构对照"根本不成立——一个吃 896 像素、一个吃 4–12 标量；
3. **统计层**：`pair_*_pp` 用的分母是 partial 而非 nominal（名义上叫"百分点"，实为相对变化）；
4. **隔离层**：归一化 mu/sd 用全数据集（弱泄漏），R72 岭的 α 在内层 OOF 场景下可能有超参级污染。

本轮全部修好并给出可复用模块；**没有一项修复改变已有聚合结论的方向**。

---

## 1. 缺陷清单

| ID | 缺陷 | 严重度 | 状态 | 证据 |
|---|---|---|---|---|
| **D1** | `r55_data.JOINT_NAMES` / `r63_japi3.JN` 用错名序（Head↔R_Ankle 倒置） | 高（语义） | **已修**：新增 `r77_semantics`，旧名降级为 `LEGACY_NAMES` | `R77SEM.json`、`test_r77_semantics.py` |
| **D2** | `ORDER/PARENT/GRAND` 建在错名上，13 边仅 5 条与解剖父子一致（2 条反向、1 条髋横向、5 条跨身体） | 高（模型结构） | **部分修**：三模式已实现；**权重未重训** | `r63_japi3.py`、`R77TOPO.json` |
| **D3** | `DISTAL=[7,10,11,12]` 被当成"双踝+双腕"，实际是 R_Elbow/L_Elbow/L_Wrist/Thorax | 高（结论） | **已修**：新口径 `DISTAL_TRUE=[0,5,6,11]`；旧值保留为 legacy | `R77SEM.json` |
| **D4** | `pair_zm_minus_partial_pp` / `pair_fail_minus_partial_pp` 分母是 partial | 中（统计） | **已修**：新增 `ppdiff`（÷nominal），旧口径改名 `*_relpct` | `XDECANA77.json` vs `XDECANA72.json` |
| **D5** | `if z and f_` 让 fail−partial 依赖 zeromean 非空 | 低（样本量） | **已修**：改为 `if f_ and p_` | 同上（n 未变，198–200） |
| **D6** | 归一化 mu/sd 与填充值 x0 用全数据集 | 中（弱泄漏） | **已修接口**：`r77_prep.Preproc` 折内拟合；冻结权重仍配全局参数 | `R77PREP.json` |
| **D7** | R72 岭 α 在外层训练集 CV，内层 OOF 场景可能含内层留出组 | 中（超参级） | **已建接口**，**未运行**：`nested_alpha(strict=True)` | `R77PREP.json:channels.P6` |
| **D8** | "架构对照"不区分测量信息（896 px vs 4 标量） | 高（实验设计） | **已建框架**：`r77_measure` 五种算子 + 三口径 | `R77MEAS.json`、`R77BENCH.json` |
| **D9** | 扰动只返回 `(charged, actual, σ)`，越界/碰撞/可见性无显式字段 | 中（协议） | **已修**：`r77_contract.Observation` 9 字段 9 条件 | `R77CONTRACT.json` |
| **D10** | "未知失效"用填充值替换，却称"不可检测" | 中（语义） | **已修**：显式 `fill_leak` 标志 | 同上 |
| **D11** | MDD 被当显著性检验使用 | 低（统计） | **已修**：`r77_stats` 把 `p` 与 `mdd` 分开 | `test_r77_methods.py` |
| **D12** | C3 分解未实装，理论"非可加性"无数据接口 | 中（理论-实验） | **已修**：`r77_c3` 恒等式 + 形状诊断 | `R77C3.json` |
| **D13** | R60「49% 硬上限」分组名可疑 | 低 | **已复算，N3 关闭**：42.2%/49.0% 与官方踝+腕一致 | `R77RECHECK.json` |
| **D14** | R67「数据集标签不一致」误诊 | 高（已撤） | R75 已撤，R77 复核确认 | `R77SEM` + `R77MAP` |
| **D15** | `GRAND` 三处非 parent-of-parent（legacy 手写遗留） | 低（历史） | **保留并测试锁定**（改则破坏可复现） | `test_r77_semantics.py` |

---

## 2. 关节语义与拓扑（D1–D3、D15）

### 2.1 唯一权威定义

`_evidence/r77_semantics.py` 是唯一源。官方名序（`SLP_RD.joints_name[:14]`）：

```
0 R_Ankle   1 R_Knee   2 R_Hip    3 L_Hip   4 L_Knee   5 L_Ankle
6 R_Wrist   7 R_Elbow  8 R_Shoulder  9 L_Shoulder  10 L_Elbow  11 L_Wrist
12 Thorax   13 Head
```

真远端 `DISTAL_TRUE = [0, 5, 6, 11]`。左右对称对 6 组。手性**未核证**
（`CHIRALITY_VERIFIED=False`）——在此状态解除前不得输出具解剖意义的左右差异。

### 2.2 三种拓扑模式

| 模式 | 用途 | 权重 | 结构 |
|---|---|---|---|
| `legacy` | 复现 R72 冻结行为 | 30 个冻结 `.pt` | 原 `ORDER/PARENT/GRAND/DISTAL/DIRJ`，**逐字保留** |
| `anatomical` | 正确解剖树（13 边，根 Thorax） | **无**（待 R77-B 训练） | 2 条 `spine_proxy`（Thorax→Hip，因数据无 Pelvis）+ 11 条直接骨段 |
| `independent` | 无父/祖父对照 | **无**（待 R77-B） | 全 `parent=-1`，`use_chain=False` 结构上不读链 |

**结构自检**（`r77_semantics.check_tree`）：14 节点 / 13 边 / 单根 / 连通 / 无环 / 父先于子，全部通过。
`anatomical` 的 13 条边全部落在解剖相邻集合内；`legacy` 存在 4 条明确跨身体边
（`R_Wrist←L_Ankle`、`L_Wrist←R_Hip`、`R_Shoulder←L_Knee`、`Head←L_Hip`）。

### 2.3 Legacy 数值等价（关键验证）

用 R76 基线代码（`git show v1.2-r76-delivery:_evidence/r63_japi3.py`）与本分支代码，
在**同一 30 权重、同一 32 帧、同一布局**上前向对比：

| 量 | 结果 |
|---|---|
| 参数数 | 926,889 = 926,889 |
| state_dict 缺/多 | 0 / 0 |
| max\|Δpred\| | **0.0**（逐位相同） |
| max\|Δlogσ\| / max\|Δw\| | 0.0 / 0.0 |
| 判定 | **PASS** |

`independent` 模式另验证：把 `parent/grand` 改成任意表，前向输出**逐位不变**（`PASS`）。

### 2.4 修复边界（必须说清）

`ionly` + `refine=0` 的实际前向里：
- `DISTAL` 只在 `refine=True` 时被读（`self.refine` 为 False 时整段跳过）；
- `DIRJ` 只影响 `self._dir` 诊断输出。
⇒ **改 `DISTAL/DIRJ` 不会改变主模型精度**。本轮不动冻结权重，因此
"正确骨链是否更好"**必须靠 R77-B 重训回答**，不能从本轮数字推断。

---

## 3. 预处理与信息隔离（D6–D7）

### 3.1 折内拟合接口

`r77_prep.Preproc`：

```python
pr = fit(P, J, V, train_idx, sid, fold=0, scope="outer_train")
xn = pr.apply(P); x0 = pr.x0; pr.to_json(...)
outer, inner_list, (tr, te) = nested_preproc(ds, fold=0)
```

参数文件带 `version="r77-prep-v1"` + 主体集合 sha256，保证"权重 ↔ 配置 ↔ 归一化"一一对应。

### 3.2 泄漏量化（不推断性能）

| fold | Δmu/sd | Δsd/sd | mean\|Δxn\| 全量 | 测试折 |
|---|---|---|---|---|
| 0 | +0.0045 | +0.0064 | 0.0045 | 0.0044 |
| 1 | −0.0009 | −0.0013 | 0.0009 | 0.0010 |
| 2 | −0.0085 | −0.0131 | 0.0086 | 0.0090 |
| 3 | +0.0017 | +0.0034 | 0.0017 | 0.0017 |
| 4 | +0.0032 | +0.0045 | 0.0032 | 0.0031 |

量级 < 1.3% 个标准差 ⇒ **弱泄漏**。**不得**用"换参数后精度变化"解释泄漏影响：
冻结权重只在全局参数下有意义。

### 3.3 全链路审计（`R77PREP.json:channels`）

| 通道 | 状态 |
|---|---|
| P1 归一化 mu/sd 全数据集 | **LEAK(weak)** → 已修接口 |
| P2 填充值 x0 全数据集 | **LEAK(weak)** → 已修接口 |
| P3 先验用测试主体 | OK（`build_prior(ds, tr)`） |
| P4 区域能量用测试主体 | OK（`build_cand` 用折内场） |
| P5 候选布局读测试折评估结果 | OK（R67 已修） |
| P6 内层 α 含内层留出组 | **SUSPECT**（超参级，未重跑） |
| P7 同姿态跨折 | OK（按 sid 分组） |
| P8 部署不可得特征 | **WATCH** → `r77_measure` 粒度检验 |

---

## 4. 多粒度测量（D8）

### 4.1 五种算子与四本账

| 算子 | 每区标量 | 4 区覆盖 | 空间粒度 | 特征维 |
|---|---|---|---|---|
| `point` | 1 | 4 px | 1 px | 4 |
| `region_mean` | 1 | 896 px | 224 px | 4 |
| `sub2x2` | 4 | 896 px | 56 px | 16 |
| `region_stats` | 3 | 896 px | 224 px | 12 |
| `full` | 224 | 896 px | 1 px | 896 |

**粒度隔离检验**（`assert_no_hidden_info`）：在"聚合粒度以下"扰动（点测扰动非中心像素、子块内重排、整区重排），
读数 max\|Δ\| = **0.0**（5/5 通过）。⇒ 聚合没有留下可回收的内部信息。

### 4.2 三种比较口径（不可混用）

- **C-R** 同区域数：k 相同，标量数随算子变；
- **C-S** 同标量预算：12 标量 ⇒ point 12 区 / region_mean 12 区 / sub2x2 3 区 / region_stats 4 区 / full 1 区；
- **C-A** 同覆盖面积：point 需 k=覆盖像素数，标量预算爆炸，**不得**当同预算比较。

### 4.3 冒烟证据（不是性能结论）

fold0，400 训练帧 / 200 测试帧，布局 `[38,40,9,21]`：

| 测量 | 解码器 | 标量 | 名义误差 |
|---|---|---|---|
| `full` | JAPI-Legacy（冻结） | 896 | **15.62 px** |
| `region_mean` | JAPI-Legacy（冻结） | 4 | 19.77 px |
| `region_mean` | MLP（独立非线性） | 4 | 18.63 px |
| `region_mean` | Ridge | 4 | 25.41 px |

**读法**：`full` 15.62 与 R72 主表 15.57/15.62 一致 ⇒ 框架正确。
同一冻结模型换成 `region_mean` 掉到 19.77 ⇒ **4.15 px 的差来自测量信息，不是解码器**。
这直接证明 D8 的严重性：R72 的"JAPI vs 岭"从来不是同信息对照。

⚠ 单折 / 小样本，**不是**"MLP 优于 JAPI"的证据；R77-B 才做公平对照。

---

## 5. 扰动与信息契约（D9–D10）

`Observation` 九个字段：`nominal_layout / actual_layout / observed_values /
availability / exposed_mask / nominal_budget / effective_budget / failure_state / fill_leak`。

9 种条件实测（k=4）：

| 条件 | 名义预算 | 有效预算 | 唯一实际区 | 碰撞 | 越界 | fill_leak |
|---|---|---|---|---|---|---|
| normal | 4 | 4 | 4 | 0 | 0 | False |
| shift_known / unknown | 4 | 4 | 4 | 0 | 0 | False |
| loss_known | 4 | 3 | 3 | 0 | 0 | False |
| loss_unknown | 4 | 3 | 3 | 0 | 0 | **True** |
| noise / drift | 4 | 4 | 4 | 0 | 0 | False |
| stuck | 4 | 4 | 4 | 0 | 0 | False |
| multi_fail | 4 | 3 | 4 | 0 | 0 | False |

关键裁决：
- **刚体平移不会碰撞**（所有区同步移动）——R68 的隐含前提，本轮显式记录；碰撞只在逐区不同位移时出现；
- **越界会静默丢区**：`dr=-1` 于首行布局 ⇒ 4 区全丢、有效预算 0，旧实现不报；
- **`loss_unknown` 的填充值本身是线索**（`fill_leak=True`），不能称"统计不可检测"；
- 信息隔离测试：改不可读区域压力，模型输入**逐位不变**（`PASS`）。

---

## 6. 统计（D4–D5、D11）

### 6.1 百分点差修正

```
旧：100(R_c − R_partial) / R_partial      ← 命名为 pp，实为相对变化
新：100(R_c − R_partial) / R_nominal      ← 真百分点差
```

15 个（解码器口径 × k）组合全部复算：

| 组合 | 旧"pp" | 新 pp | 方向翻转 |
|---|---|---|---|
| mean k4 | −12.84 | −15.92 | 否 |
| mean k12 | −19.22 | −25.51 | 否 |
| rich k12 | −17.99 | −24.36 | 否 |
| pool k12 | −19.56 | −26.85 | 否 |
| …（15/15） | — | — | **0 条翻转** |

**旧值 = 新 `*_relpct` 逐位一致**（误差 <1e-9）⇒ 确认旧命名就是错在分母。
除两个 pair 指标外，`q1_magnitude` 其余字段与 `XDECANA72` **逐位相同**（0 处差异），样本量也未变。

### 6.2 `r77_stats` 提供的口径

`subject_mean / mean_of_max / max_of_mean / paired(diff|pct|pp) / ratio /
bootstrap_ci / paired_test(t|wilcox) / holm / mdd / noninferiority / equivalence`。

明确写进返回值的边界：
- bootstrap 是"固定 OOF 预测下的抽样不确定性"，**不含重训方差**；
- MDD 是功效量，**不作显著性判据**；
- 非劣效/等效的 margin 必须预先给定，不得按结果反挑；
- 5 折训练集重叠，不是 5 次独立实验。

---

## 7. R60 硬上限：N3 关闭（D13）

按**官方**踝+腕 `[0,5,6,11]` 复算 `ERRDEC.json` 的 `per_joint`：

| 预算 | 官方 4 关节份额 | 旧分组 `[7,10,11,12]` 份额 |
|---|---|---|
| 5% | **42.2%** | 33.2% |
| 14% | 45.7% | 32.0% |
| 28% | 48.0% | 33.2% |
| 50% | **49.0%** | 29.9% |

R60 原文的 42.2%/49.0% 与官方分组**逐位吻合**（差 <0.15 pp）。
⇒ 结论成立，只是"踝+腕"这个说法在当时没有可核对的索引定义。**N3 关闭。**

---

## 8. C3 分解与形状诊断（D12）

恒等式（平方损失，逐关节平均）：

```
R_AB − R_A − R_B + R_0 = ‖J‖² + 2⟨d_A,d_B⟩ + 2⟨J, e0+d_A+d_B⟩
J = f_AB − f_A − f_B + f_0,  d_A = f_A − f_0,  e0 = f_0 − y
```

fold0 / 256 帧 / 布局 `[38,40,9,21]` 实测：

| 区对 | J_loss | J_output | 恒等式残差 | 交互占损伤比 |
|---|---|---|---|---|
| (0,1) | +1.0e−5 | +1.9e−4 | −6.2e−19 | +0.02 |
| (0,2) | +2.7e−4 | +1.8e−4 | −8.1e−19 | +0.28 |
| (1,2) | +1.5e−4 | +1.1e−4 | −4.3e−19 | +0.17 |
| (2,3) | −8.0e−5 | +2.4e−4 | +4.1e−19 | −0.14 |

- 恒等式残差 ~1e−19 ⇒ 代数实现正确；
- **次模性 1/4 成立**（3/4 超模：双区损伤 > 单区之和）⇒ 理论侧"次模"假设**不默认成立**；
- 单调性 3/3 通过；**离散凹性在 k=3→4 处轻微违反**（d²=+7.2e−5）；
- `J_output > 0` 全部成立，但量级与 `J_loss` 同阶 ⇒ 输出交互不是唯一来源。

**警告**：这是平方损失的代数重写，不是因果机制证明；碰撞/编码交互会破坏"扰动"的良定义。

---

## 9. 为 R77-B 准备的入口

| 入口 | 文件 | 说明 |
|---|---|---|
| 语义 | `r77_semantics.py` | `TOPO[mode]`、`DISTAL_TRUE`、`SCHEMA`（`describe()`） |
| 预处理 | `r77_prep.py` | `Preproc`、`nested_preproc`、`nested_alpha(strict=True)` |
| 测量 | `r77_measure.py` | `measure / to_field / cost / plan` |
| 契约 | `r77_contract.py` | `Observation`、9 条件、`information_isolation` |
| 统计 | `r77_stats.py` | 主体级配对 + CI + 检验 + 多重比较 |
| 模型 | `r77_models.py` | Ridge / MLP / JAPI×3，统一 `fit/predict` |
| 基准 | `r77_bench.py` | `smoke_matrix()` 8 组对照；`--full` 打印矩阵 |
| C3 | `r77_c3.py` | `run_pair`、`save_predictions`、形状诊断 |

**建议实验矩阵**（R77-B）：

1. 测量：`region_mean` / `region_stats` / `full`；
2. 解码器：Ridge、MLP、JAPI-Legacy、JAPI-Anatomical、JAPI-Independent；
3. 口径：C-S（12 标量）为主，C-R（k=4）为辅；
4. 划分：外层 5 折 + 内层 4 组，预处理与 α **全部折内**；
5. 扰动：9 条件 × {暴露, 不暴露} 两种掩码；
6. 指标：主体级配对差、CI、Holm 校正；MDD 只作功效报告。

---

## 10. 验证记录（本轮实测）

| 项 | 结果 |
|---|---|
| `pytest p_b/tests` | **155 passed**（原 120 + 新增 35） |
| `py_compile _evidence/r7*.py tools/*.py` | 通过 |
| Legacy 前向等价 | max\|Δ\| = 0.0，参数 926,889 一致 |
| 拓扑结构 | 三模式自检通过；anatomical 13 边全解剖相邻 |
| 粒度隔离 | 5/5 算子 max\|Δ\| = 0.0 |
| 信息隔离 | 不可读区扰动下输入逐位不变 |
| pp 修正 | 15/15 方向不变；旧值 = relpct 逐位一致 |
| R60 复算 | 42.2% / 49.0%，差 <0.15 pp |
| C3 恒等式 | 残差 ≤ 8.1e−19 |
| 权重/协议/理论 | 未改动（`protocol.py` sha256 与 `theory/SHA256SUMS.txt` 由 CI 校验） |

---

## 11. 未运行 / 未验证（不得当作已解决）

| 项 | 状态 | 说明 |
|---|---|---|
| N1 正确骨链重训 | **未运行** | `anatomical` 模式已实现，无权重 |
| N2 真远端专项重训 | **未运行** | `DISTAL` 已改官方口径，无权重 |
| N4 左右手性核证 | **未验证** | `CHIRALITY_VERIFIED=False` |
| 内层严格 α | **未运行** | 接口 `nested_alpha(strict=True)` 已建 |
| 全量 102 人缓存重建 | **未验证** | 仅 3 人抽样逐数组一致 |
| 公平对照（同测量） | **仅冒烟** | 单折、400 训练帧 |
| 外部数据（BedPress 等） | **未配置** | 需许可与标签兼容核验 |
| 鲁棒优化目标 | **仅接口** | 未求解 |

---

## 12. 图表与合作作者可用性

**已落地的图数据变化**：`_release/FIGDATA72.json` 的 `F7_cross_decoder` 段已改读 `XDECANA77.json`
（`src` 字段 = `XDECANA77.json`）。15 个格子里 `pair_fail/zmean_minus_partial_pp` 换成真百分点，
并新增 `pair_*_relpct` 保存旧口径 —— 新增的 `relpct` 与改动前的 `pp` **逐位相同**
（如 −12.835838587720836），这本身就是"旧字段实为相对变化"的机器证明。面板数与其余面板数据未变。

| 类别 | 图 | 状态 |
|---|---|---|
| 可直接用 | G0a/b、G1、F3、F4、F5、F6、F6b、F8、F9、TC1、TC2 | 数据源未变；图注需按 R75 官方名重标关节 |
| 换源后可用 | F1、F2、F7a/b/c | F7 已换到 `XDECANA77`；F1/F2 本身未变，只是图注"净零 vs 同向"的 pp 必须用新值（−15.7~−26.9） |
| 需改解释 | 任何"运动链先验"、"远端专项"、"架构对照"图注 | 见 §2.4、§4 |
| 等待新训练 | JAPI-Anatomical / Independent / 同测量对照 | R77-B |
| 不得再画 | R67「标签不一致」、T4 骨向解释、旧 DISTAL 当踝腕 | R75 + 本轮 |

---

## 13. 与 R76 的关系

- R76 交付面（171 条 / 170 唯一）**未被覆盖**；本分支**只增**（现 184 条 / 183 唯一），旧数字保留可追溯。
  唯一"就地更新"的是 `FIGDATA72.json` 的 F7 段（换源 + 加字段），且旧值原样保留在 `_release/FIGDATA72.json`
  的 `pair_*_relpct` 与冻结的 `XDECANA72.json` 里。
- 冻结标签 `v1.0` / `v1.1` / `v1.2` **未移动**。
- 新口径以本文件 + `PAPER_TABLE77.json` + `XDECANA77.json` 为准；
  旧 `XDECANA72.json` / `R72_RESULTS` 保留为历史证据，引用时注明"旧 pp 实为 relpct"。
