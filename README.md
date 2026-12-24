# P56｜Task-Oriented Sparse Sensing

**任务导向的稀疏压力测量：给定"只能读 k 个区域"的硬预算，读出点该放在哪里、每个点用什么粒度读。**

仓库：<https://github.com/phr-devil/P56-Task-Oriented-Sparse-Sensing>　·　
交付：`main`（唯一正式版本，2026-12-15，R77-Final-Patch）　·　许可：MIT（代码）；数据按原数据集许可

---

## 1. 这个仓库回答什么问题

压力床垫铺满传感器，但真正能落地的系统只允许读少数通道。于是有两个必须一起回答的问题：

1. **读哪里**——72 个候选区（12×6 网格）里选 k 个；
2. **怎么读**——每个区用点、均值、统计量还是 4 个子格（粒度），直接决定读数个数与噪声。

判别标准只有一个：**下游任务误差**（14 关节坐标，px）。因此本仓库把"选点"写成
**带预算约束的下游误差最小化**，而不是"重建压力场"或"最大化覆盖"。

难点不在压缩，而在**测量布局与下游任务的耦合**：同一组 k 个区域，对不同关节、不同解码器、
不同扰动条件的价值完全不同。本仓库的核心资产就是把这层耦合做成**可精确、可复算、可统计判定**的流程。

---

## 2. 六条站得住的结论

全部为 5 折受试者隔离、主体等权、仅可见关节的 px 误差；零信息地板 **20.20 px**（常数均值姿态）。
完整口径与证据路径见 [`VERIFIED_DATA_MASTER.md`](VERIFIED_DATA_MASTER.md)。

| # | 结论 | 关键数值 |
|---|---|---|
| 1 | **任务导向布局显著优于能量序/均匀/随机**，且在独立数据集原生任务上复现 | B=12：15.52 vs 17.19 / 17.09 / 17.72（好 7–13%）；BedPress 排序一致 |
| 2 | **单区价值排序 ≠ 联合布局**；"按重要性排序取前 k"只对极低信息量粒度近似成立 | k=12：`region_mean` +4.1%、`region_stats` +4.5%，`point` ≤0.6% |
| 3 | **名义精度约束下的鲁棒布局**：可量化的名义—鲁棒权衡 | 最坏**绝对误差** 50.14 → 34.87 px（**−30.45%**，主体级条件 CI [29.95, 30.94]%）；最坏**扰动损伤** 34.48 → 19.07 px（**−44.70%**，CI [43.90, 45.55]%）；名义代价 +0.147 px（CI [+0.047, +0.241]，非零）；设计侧与外层 **5/5 可行**；放弃约束损伤可到 −64.7% 但 **0/5 可行**（仅在 5 个已优化扰动上；未优化扰动集合上仅 −3.30% / −23.70%）；有限敏感性：`stuck` 0.8/1.6/2.4 在 5/5 折改善、0.0 仅 3/5 折，随机 `loss_known/loss_unknown/multi_fail` 15 个新实例中 **12 个方向反转** |
| 4 | **精确 Gram 子矩阵评分**让联合搜索在 CPU 上可行（计算方法，非理论原创） | 单候选 **≈40 µs**；与 `Ridge(masked=True)` 偏差 **4.5e-8** |
| 5 | **四个可信阴性结果**：粒度维度、交互代理、位置元数据、解剖拓扑 | JAGO +0.136 px；IACS ρ=0.11–0.28；位置效应 0.000；拓扑 ≤0.080 px |
| 6 | **两处口径修正**（本次）：预算与改善率 | 评价调用 200–3181 不等 ⇒ 只能作**相同标量预算**比较；`I_abs` 与 `I_damage` 分母不同，不可互换 |

> 第 5 条同样是交付物：它解释**为什么**在"每区 1 个标量读数"的线性成本下，
> 更复杂的搜索与更强的先验都拿不到收益。见 [`LIMITATIONS_AND_FAILURES.md`](LIMITATIONS_AND_FAILURES.md)。

---

## 3. 快速开始

```bash
git clone https://github.com/phr-devil/P56-Task-Oriented-Sparse-Sensing.git
cd P56-Task-Oriented-Sparse-Sensing

# ① 门禁：交付面哈希 + 协议测试（约 1 分钟；不需要 GPU，不需要原始数据）
pip install "numpy==2.5.4" "pytest==9.2.0" h5py "matplotlib==3.11.2"
python tools/verify_release.py
python -m pytest p_b/tests -q

# ② 出图：唯一绘图入口，一次画完全部 24 个面板 + 11 组 Origin 可读表格
python tools/build_figdata.py          # 重建 _release/FIGDATA.json（确定性，figdata-final-3）
python tools/plot_paper.py --out paper_figures
#   → 24 × {png, svg} + 17 个面板 CSV + tables/T1–T11.{csv,tsv}
```

原始数据（SLP 受压卧床、BedPress）**按许可不入库**，获取与放置见
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) §3。缺数据时相关测试自动 `skip`，不会假通过。

---

## 4. 仓库地图

| 路径 | 是什么 |
|---|---|
| `p_b/` | **SEALED 协议**：数据划分、指标、扰动契约；`protocol.py` 哈希被 CI 锁死 |
| `_evidence/` | 全部结果脚本与证据 JSON；`r62_out/*.json` 是数字的机器源 |
| `_release/` | 交付面：`FIGDATA.json`（唯一图数据）、`ASSET_MANIFEST.json`、`MODEL_INDEX.json`、`figures/` |
| [`_release/P56_Paper_Figure_Data.xlsx`](_release/P56_Paper_Figure_Data.xlsx) | **论文绘图数据 Excel**：每幅数据类分图一个 Sheet，英文表头 + 数值，可直接复制到 Origin 绘图 |
| `theory/` | T05-C 理论包（C1–C3 命题、反例与证明），27 项 SHA256SUMS |
| `tools/` | `plot_paper.py`（唯一绘图入口）、`build_figdata.py`、`verify_release.py`、`build_manifest.py` |
| `_archive/` | 历史轮次文档（R12–R20 早期路线、R75 勘误、R77-A/B/C/D 轮次报告）。**不参与现行交付** |

**文档只有一套**：

| 文档 | 用途 |
|---|---|
| [`PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md) | 问题、路线、成果分级——**先读这个** |
| [`VERIFIED_DATA_MASTER.md`](VERIFIED_DATA_MASTER.md) | **数字的唯一入口**：口径 + 七条主线结果 + 每条数字的证据路径 |
| [`ALGORITHM_MASTER.md`](ALGORITHM_MASTER.md) | 有效算法的原理、结构、复杂度、实现要点 |
| [`PAPER_GUIDE.md`](PAPER_GUIDE.md) / [`FIGURE_GUIDE.md`](FIGURE_GUIDE.md) | 论文主线与图表规范 |
| [`LIMITATIONS_AND_FAILURES.md`](LIMITATIONS_AND_FAILURES.md) | 局限、失败方法、阴性结果 |
| [`ERRATA_INDEX.md`](ERRATA_INDEX.md) | 已被取代/撤回/收窄的主张台账（引用前必查） |
| [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) | 环境、数据、命令、校验点 |
| [`KNOWLEDGE.md`](KNOWLEDGE.md) | 机制事实台账（误差结构、先验、校准、协议陷阱） |
| [`HANDOFF.md`](HANDOFF.md) / [`STATE.md`](STATE.md) | 交接清单 / 当前状态快照 |
| [`ASSET_MANIFEST.md`](ASSET_MANIFEST.md) | 资产清单（由 `_release/ASSET_MANIFEST.json` 生成） |

---

## 5. 三条阅读路径

- **写论文**：`PROJECT_OVERVIEW` → `VERIFIED_DATA_MASTER` §1 → `PAPER_GUIDE` → `FIGURE_GUIDE` → `ERRATA_INDEX`
- **复现数字**：`REPRODUCIBILITY` §2–§4 → `tools/verify_release.py` → `_evidence/r62_out/*.json`
- **接手代码**：`ALGORITHM_MASTER` → `p_b/protocol.py` → `_evidence/r77c_*.py` → `LIMITATIONS_AND_FAILURES` §9

---

## 6. 数字怎么查（避免引用错误）

1. **只从** [`VERIFIED_DATA_MASTER.md`](VERIFIED_DATA_MASTER.md) 取数；它是唯一权威表。
2. 每个数字都带**证据文件 + 字段路径**；与行文冲突时以证据 JSON 为准。
3. 图与文字不一致时以 `_release/FIGDATA.json` 为准（由 `tools/build_figdata.py` 从证据确定性生成）。
4. 引用任何"某方法更好/更差"之前先过 [`ERRATA_INDEX.md`](ERRATA_INDEX.md)：那里登记了
   49 条被取代、撤回、收窄或更名的表述。

**禁止**：跨数据集比误差（SLP 的 px ≠ BedPress 的原生质心单位）；把"未检出差异"写成"等效"；
把"等效"写成"无影响"；把置信区间当作保证。

---

## 7. 已知边界（16 条，逐条可查）

1. 单一任务、单一传感器：卧床压力 → 14 关节；BedPress 是**原生任务复验**，不是零样本迁移。
2. SLP 数据**无场景标签**（`site` 全 0）⇒ 不谈医院/家庭差异。
3. 扰动是**数字模拟**（含"卡死"= 读数置 1.6），不是实体传感器故障实测。
4. 约束满足是**经验比例**（设计侧/外层各 5/5），不是定理保证；换参考定义会翻转可行性。
5. 鲁棒布局的作用机制**无直接证据**，只能作解释性假设。
6. 统计功效有限：**历史 R69–R75 链**为内层 60–62 人、评估侧每折 2,000 帧子集；**现行 R77-C/D**
   使用完整外层测试折（2,835/2,835/2,700/2,700/2,700 帧、21/21/20/20/20 主体）与设计侧 25%
   主体划分（61/61/62/62/62 训练、20 验证，与外层测试零交集），无 60 人内层限制；
   拓扑变体 I1 只有单种子，重训方差不可估。所有主体级区间都是**条件推断**（条件于固定权重、
   固定折划分、完整测试帧与固定 α/解码器），**不覆盖**重训、模型/超参选择与训练折重叠带来的
   不确定性；`0.30 px` 是度量层面的等效裕度，**不是临床阈值**。
7. **评价调用不等量**：声明上限 200/300，记录用量 200–3181（`nominal_opt` 的上限未生效）。
   方法比较只在**相同标量测量预算**下成立，不能当"等计算预算"证据，也不能推出搜索效率优势。
8. **鲁棒收益只在已优化的 5 个扰动上大**：未优化扰动集合上只剩 −3.30%（绝对）/ −23.70%（损伤），
   后者不得当作未知扰动分布的泛化率。鲁棒方法的最终布局**全部**是固定 `region_mean` 粒度，
   因此收益归因于"固定粒度条件下的任务导向鲁棒布局优化"，不是布局×粒度联合优化。
   有限扰动敏感性（固定布局/模型/协议，新增实例未参与选择/训练/调参）：`stuck` 0.8/1.6/2.4
   在 5/5 折改善、`stuck=0.0` 仅 3/5 折；`noise_s/noise_l` 各 5/5 改善；随机
   `loss_known/loss_unknown/multi_fail` 15 个实例中 **12 个方向反转**（退化 +0.119~+0.255 px）。
   这些幅值与实例是离线数字模拟，不是标定实体故障强度，也不保证对其他扰动实现稳健。
9. Gram 内核是**经典方法的组合**，理论原创性未做近邻文献核证。
10. C3.3 的尖锐区间界只在采样范围（k=4–12）内成立，不能当未知扰动风险保证。
11. 72 区是人为网格；网格外的粒度与形状未验证。固定 12 标量预算下的五折均值只给出
    描述性排序（`region_mean < region_stats < sub2x2 ≪ point`），未做显著性检验，
    不得解读为"统计显著"或"`region_mean` 全局最优"；k=24 粒度曲线仅折 0（不完整，不入图）。
    预算曲线/配对差统一用主体等权口径（`_evidence/r62_out/R67_SUBJEQ.json`），
    9 个预算点中 k=2/5/6 的 95% CI 跨零，不得写"所有预算显著优于能量序"。
12. **BedPress 的 `C11` 是压力场派生质心**（源包 `label/centroid` 字段，同模态标签），
    不是独立解剖关节真值；不能当"稀疏接触即可反推人体姿态"的证据。
13. **`B` 是标量输出个数预算**，不等于实体传感器数量、底层采样点数或硬件能耗；
    `region_mean` 是标准化对数场上的算术平均，不是物理平均压力（未换算 kPa）。
14. 已被撤回的结论（27.15 px 地板、57–63%/90% 鲁棒削减等）留在 `_archive/` 与
    [`ERRATA_INDEX.md`](ERRATA_INDEX.md) 作为证据，**不得引用**。
15. **测量链与硬件非宣称**：这是离线公开压力阵列数据上的数字测量设计与数字扰动研究；
    设备型号、物理 kPa 标定、采样率、功耗与硬件成本**未知/未核证**；不宣称实体稀疏采集链、
    传感器数量减少、硬件减量、功耗下降或真实故障保证；`region_mean` 是标准化对数场均值，
    不是物理平均压力。详见 [`VERIFIED_DATA_MASTER.md`](VERIFIED_DATA_MASTER.md) §15。
16. **标签与外推**：SLP 关节标签来自 RGB 视频估计并单应配准到压力栅格，含遮挡/位姿/配准误差，
    不是独立物理真值；任务预测误差 ≠ 参考标注误差 ≠ 仪器测量不确定度；`C11` 是压力场派生质心。
    优先权与近邻文献核证留给合作作者，不写"首次/原创"。

---

## 8. 冻结资产与历史

- **冻结**：30 个权威权重（`_release/MODEL_INDEX.json`）、`theory/`（27 项哈希）、
  `p_b/protocol.py`（SEALED，CI 锁哈希）、R72 起全部历史结果 JSON。
- **标签**：`v1.0-r72-frozen`、`v1.1-r74-final`、`v1.2-r76-delivery`、`v1.3-r77-delivery`、
  `v1.4-r77-final`、`v1.5-r77-final-patch` 都是**历史快照**；`main` 是唯一正式版本。
- **历史文档**：`_archive/history/`。保留是为了科研溯源（协议演进、撤回理由），
  **不在现行证据链上**；`git log` 与上述标签是第二重保险。

---

## 9. 许可与引用

代码 MIT（见 `LICENSE`）。SLP 与 BedPress 数据按各自原始许可使用，仓库不分发原始数据。
引用本工作请注明仓库 URL，并引用所引结果对应的证据文件（`_evidence/r62_out/*.json`）。
