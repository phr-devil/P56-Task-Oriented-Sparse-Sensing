# R77-D｜最终科研缺陷收口、论文材料修订与正式交付

**日期**：2026-12-20 ｜ **基线**：`r77-c` @ `c5f332b68a30a86c20a367bf1c0d92dfb0af9106` ｜ **交付标签**：`v1.3-r77-delivery`
**性质**：**最后一次集中修复与交付**。不做大规模算法开发，不重训 JAPI，不跑全量消融，不继续优化已失败的 JAGO / IACS。
**权威取数**：`PAPER_RESULTS_MASTER.md` ｜ **勘误索引**：`ERRATA_INDEX.md`（36 条）｜ **机器可读**：`_release/fig77c/tables/T1–T9.{csv,tsv}`

---

## 0. 一句话结论

本轮找到并修复了 **6 个实质性缺陷**，其中 **1 个足以推翻 R77-C 的核心鲁棒结论**：
R77-C 报的"约束内削减最坏损伤 57–63%（0/5 违反）"是**约束从未真正执行**的产物。
修正后约束内削减为 **41.4% / 44.7% / 46.0%**，设计侧与外层**均 5/5 可行**；显式放弃约束可到 **64.7%**，但 **0/5 可行**。
R77-C 报的"90%"**不可复现**，已撤回。

---

## 1. 本轮发现并修复的实质性缺陷

### D1｜鲁棒优化的名义约束从未进入搜索（最严重）

| 项 | R77-C（错） | R77-D（修正） |
|---|---|---|
| `m_robust_ls` / `m_robust_greedy` 的目标 | 只比 `worst`（最坏误差） | 字典序 `(violation, worst, nominal)`，`violation = max(0, nominal − (R0_ref + ε))` |
| 约束角色 | **事后检查**（`constraint_ok`） | **搜索目标的第一关键字** |
| `constraint_ok` 的比较对象 | 设计验证集的 `R0_ref` **vs** 外层测试误差（**跨集合**） | 两侧**各自重算** `R0_ref`，同集合比较 |
| 参考定义 | 单一（未声明） | `nominal_opt` 与 `energy` **两种都报** |

**为什么这是实质缺陷**：约束只做事后检查时，"满足 0/5 违反"只是**碰巧**；搜索本身在朝"最小化最坏误差"狂奔，
最坏误差与名义误差往往反向（名义最优在最坏轴上最差），所以搜索会系统性地牺牲名义精度。
实测：R77-C 的 `robust_ls` 名义误差确实被推高到超出 ε，只是 `constraint_ok` 用错了参考（跨集合 + 偏高/偏低的 R0），
把它判成了"可行"。

**修正后的事实**（`R77C_IACS_V2.json`，B=12，外层测试，主体等权 px）：

| 方法 | 名义 | 最坏绝对 | 最坏损伤 | 绝对下降 | 相对下降 | 设计可行 | 外层可行 | 调用 |
|---|---|---|---|---|---|---|---|---|
| nominal_opt | 15.66 | **50.14** | +34.48 | 0 | 0% | 5/5 | 5/5 | 2678 |
| robust_greedy | 15.70 | 35.91 | +20.21 | +14.23 | **41.4%** | 5/5 | 5/5 | 798 |
| robust_ls | 15.81 | 34.87 | +19.07 | +15.27 | **44.7%** | 5/5 | 5/5 | 300 |
| iacs | 15.76 | 34.38 | +18.62 | +15.76 | **46.0%** | 5/5 | 5/5 | 370 |
| **robust_ls_uncon**（显式无约束） | 16.27 | **28.46** | +12.18 | +21.68 | **64.7%** | **0/5** | **0/5** | 300 |
| random_search（同预算） | 16.02 | 58.81 | +42.80 | −8.67 | −24.1% | 0/5 | 1/5 | 300 |

**两种参考的可行域差异**：设计侧 `nominal_opt` 参考 14.34–15.37、`energy` 参考 16.35–17.42；
外层 15.17–16.22 / 16.49–17.60（宽约 1.5 px）。⇒ 若改用能量序参考，**所有方法 100% 可行**。
**参考定义必须同时声明**，否则"约束内"这句话没有意义。

### D2｜`m_random` 在 `k∈[B/3,B]` 上随机（同预算基线被系统性削弱）

原版随机搜索随机选 `k`（最少只测 `B/3` 个区），在约束下**几乎必然不可行**（设计侧 0/5），
且最坏风险反而更差（58.81 > 50.14）。**修正**：固定 `k=B`，与其它方法同测量预算。
修正后仍然 0/5 可行 —— 这说明**"同预算随机搜索在名义约束下不可行"是真实结论**，不是实现 bug。

### D3｜IACS 的"自适应节省"只是记账，不是真的省

原版 `pscore()` 内部调用 `_risk_tuple()`，**每次打分都产生真实前向**；所谓"代理"只是给调用加了个标签。
更糟的是探针开销吃掉了搜索预算（`cap = c_start + max_calls`，探针花掉 54 次后只剩 6 次搜索）。
**修正**：`pscore(lay) = Σ vul_full[r]`（纯探针，**零真实调用**），只把 `top_m` 升级为真实评估；
`cap = c_start + n_probe + n_check + max_calls`，并把 `probe_calls` / `search_calls` 单列。

**结果**：代理的 Spearman 仅 **0.202 / 0.111 / 0.259 / 0.183 / 0.276**（5/5 折 < 0.5，代码当场退回真实评估）。
IACS 与普通约束局部搜索 46.0% vs 44.7%，**无稳定优势** ⇒ 作为**可信阴性结果**保留，不作为创新点。

### D4｜BedPress 目标标准化尺度用了全体 `C`（含外层测试受试者）

**修正**：`src = C[dtr]`（只设计训练主体），并加 `--compare-scale` 量化影响。
**实测影响 ≈ 3×10⁻⁹**（所有方法 delta 1.9e-9~3.5e-9，`layout_identical=True`）。
原因：单一 α 的岭回归对目标整体缩放**精确不变**（已用测试 `test_ridge_raw_prediction_is_target_scale_invariant` 锁死）。
⇒ **数值不变，但协议必须修正**（口径正确性独立于数值影响）。

同时补齐的有效性核查（`audit()`）：325 配置 = 13 受试者 × 5 床垫 × 5 试次，每主体恰好 25 个，
无重复键、无 NaN、无全零压力图；`C11` = 11 个压力质心（x∈[7.364,70.434]、y∈[0.090,25.197]），
**数据未给出质心→身体部位的映射，不主张解剖对应**。

### D5｜统计判定逻辑会把"两个检验都不显著"判成"存在可检出差异"

| 项 | R77-C（错） | R77-D（修正） |
|---|---|---|
| `_claim()` | 只判 `equiv` 与 `diff`，两者都不成立时落到"存在可检出差异" | 四象限：等效×差异 = {T,T} / {T,F} / {F,T} / {F,F}；{F,F} 写"**证据不足**" |
| 多重比较 | 只对差异检验做 Holm（或都不做） | **双族各自 Holm**：`p_holm_diff` 与 `p_holm_tost` |
| 单项 vs 族内同时 | 混用 | `equiv_single`（单项 TOST）与 `equiv_family`（族内同时等效）分列 |
| 方差分解 | `sd_fold` = 两模型**误差折均值**的离散（不是配对差） | `sd_fold_of_paired_diff` / `sd_seed_of_paired_diff`（**配对差**） |
| 重训不确定性 | 单侧多种子即判"可估" | `retrain_var_available = (a>1 and b>1)`，两侧都要多种子 |

**修正带来的实质结论变化**：

- `L0−L1`（全局归一化泄漏）：**12/12 格 TOST 等效**，但其中 **8/12 格差异检验也显著**，
  L0 比 L1 低 **0.060 / 0.109 / 0.154 / 0.226 px**（energy k=4/8/12/24，随 k 单调增大）。
  ⇒ R77-C 的"与 0 不可区分"**撤回**；正确说法是"**泄漏带来可检出但小于裕度的乐观偏差**"。
- `A1−I1`：k=4 三族 12 格全部"等效"或"等效但可检出"；**k≥8 的 9 格全部"存在可检出差异，且未达等效"**（+0.206~+0.476）。
  R77-C 的单一 `+0.249` 是逐格平均，掩盖了随 k 的强依赖。
- `A1−L1`：**12/12 等效**（|Δ| ≤ 0.080），这条是稳的。

### D6｜位置元数据通道：从"活跃但无用"到"机制已查清"

R77-C 只知道"位置通道活跃、但方向不稳定"。本轮新建 `r77c_mlp_pos.py` 做三变体对照
（`mlp_xc` 只吃读数 / `mlp_coord_raw` 加坐标 + mask / `mlp_coord_guard` 加 `sd` 保护）：

**5 折 × k=4/8，位置效应全部 0.000**（三变体完全一致）。机制：
定布局 specialist 的位置列在训练集上**方差恒为 0**（`train_sd_min=0.0`，k=4 有 6 个常数列、k=8 有 11 个）
⇒ 梯度恒为 0 ⇒ 权重只受 weight decay 驱动衰减到 0 ⇒ **喂不喂坐标、加不加 `sd` 保护都一样**。

**附带发现（数值陷阱，不是模型能力）**：原版 `sd + 1e-9` 在 20 epoch 短训练时会把坐标列放大到 ~3×10⁷，
误差达 **5.99×10⁴ px**；150 epoch 后 Adam 把权重压回 0，爆炸消失。
⇒ `R77C_SHARED_POS.json` 里的爆炸值只能作为**短训练数值陷阱**引用。

---

## 2. 重算后的核心数值与变化

| 指标 | R77-C | R77-D | 变化 |
|---|---|---|---|
| 零信息地板 | 27.15 px（旧）/ 20.20 px（R77-C 已改） | **20.20 px** | 不变（5 折 19.93/20.11/20.80/20.67/19.49） |
| 约束内最坏损伤削减 | 57–63% | **41.4% / 44.7% / 46.0%** | **↓ 15–19 pp**（约束真正执行） |
| 无约束最坏损伤削减 | 90% | **64.7%** | **↓ 25 pp**，且 0/5 可行 |
| 设计侧约束可行率 | 5/5（判定错误） | **5/5（真执行）/ 0/5（无约束对照）** | 对照终于分开 |
| `L0−L1` | 12/12 等效，"与 0 不可区分" | 12/12 等效，**8/12 也可检出**（−0.060~−0.226） | **新增可检出性** |
| `A1−I1` | +0.249 单值 | k=4 等效 / **k≥8 九格全部可检出且未达等效** | 拆出 k 依赖 |
| `A1−L1` | 12/12 等效 | **12/12 等效**（≤0.080） | 不变 |
| BedPress 尺度泄漏 | 未量化 | **3×10⁻⁹**（`layout_identical=True`） | 量化 |
| BedPress 主体级配对 | 无 | greedy_fixed−energy **−0.383 [−0.528,−0.257]** | 新增 |
| 位置通道 | 方向不稳 | **三变体效应全 0.000**（零方差机制） | 机制查清 |
| IACS 代理 ρ | 未报 | **0.111–0.276（5/5 < 0.5）** | 新增 |

**BedPress 最终结果（B=12，原生单位）**：`greedy_fixed` **2.805±0.062** < `jago` 2.826±0.096 < `energy` 3.178±0.139
< `random` 3.326±0.164 < `uniform` 3.454±0.124。主体级配对（n=13，greedy−基线）：
energy −0.383[−0.528,−0.257]、uniform −0.655[−0.776,−0.544]、random −0.518[−0.678,−0.373]、
**jago −0.026[−0.062,+0.007]（CI 含 0）**。

---

## 3. 最终有效贡献与必须撤回的结论

### 3.1 可以写的贡献（按强度排序）

| 强度 | 贡献 | 位置 |
|---|---|---|
| **强** | 任务导向布局 ≫ 能量序 / 均匀 / 随机（B=12: 15.66 vs 17.19/17.09/16.02；主体级配对全部 CI 排除 0） | `PAPER_RESULTS_MASTER.md §1.1` |
| **强** | 名义精度约束下的鲁棒布局：**41–46%** 最坏损伤削减且 **100% 可行**；放弃约束可到 **64.7%** 但 **0% 可行** —— 可量化的名义—鲁棒权衡 | §1.6 |
| **强** | 精确 Gram 子矩阵评分（648×648 只算一次，单候选 51×51 ≈40 µs，与 `Ridge(masked=True)` 偏差 **4.5e-8**）+ 高效布局搜索 | §1.5 |
| **中** | 单区价值排序与联合布局的性能差异（Spearman 0.73–0.89，但 top-k 重合可低至 0.30） | §1.4 |
| **中** | 独立数据集原生任务方法验证（BedPress：greedy_fixed 比 energy 好 0.383 原生单位，CI 排除 0） | §1.7 |
| **中** | 名义信息价值与扰动可靠性的不可辨识理论 C1–C3（**必须结合近邻文献核证原创性**） | §1.2 |
| **弱（阴性）** | JAGO 未超固定粒度贪心（+0.136 / +0.047 px，均等效） | §1.3 / N-01 |
| **弱（阴性）** | IACS 交互代理 5/5 折失效（ρ=0.111–0.276） | §1.3 / N-02 |

### 3.2 必须撤回 / 收窄的结论

| 结论 | 处置 | 理由 |
|---|---|---|
| 鲁棒搜索削减 57–63% | **WITHDRAWN** | 约束从未执行 |
| 鲁棒搜索削减 90% | **WITHDRAWN** | 不可复现，源自 `k<B` 退化布局 |
| "0/5 违反 = 严格保证" | **SUPERSEDED** | 经验比例 ≠ 定理 |
| "鲁棒重排整线已关闭"（领域级） | **SCOPE-LIMITED（E-35）** | 只在 R72 的 34 候选、固定 12 区协议内成立 |
| "`nomopt` 全部 Pareto 最优" | **SCOPE-LIMITED（E-36）** | 扩展搜索空间内 `robust_ls`/`iacs` 在最坏轴上严格更好 |
| JAGO 作为性能优势型创新 | **WITHDRAWN** | 未超固定粒度贪心 |
| IACS 作为算法创新 | **WITHDRAWN** | 代理 ρ<0.5，无稳定优势 |
| "所有搜索结果都选 region_mean ⇒ 全局最优" | **SCOPE-LIMITED** | 数学未证明；仅所测范围 |
| `joint_layout()` = 联合最优 | **RENAMED** | 局部搜索 |
| 鲁棒差异单独归因于"多布局训练" | **SCOPE-LIMITED** | 架构/训练分布/名义能力三重混杂 |
| "位置编码有效/无效" | **SCOPE-LIMITED** | 零方差 ⇒ 无可利用信息 |
| "所有人体结构先验无效" | **SCOPE-LIMITED** | 仅被测 JAPI 协议 |
| BedPress 跨数据集零样本迁移 | **SCOPE-LIMITED** | 任务/传感器/标签语义/单位全不同 |
| 医院 vs 家庭场景差异 | **WITHDRAWN** | `site` 字段 13,770 帧全为 0 |
| 鲁棒布局"通过挑低信息量区规避饱和" | **SCOPE-LIMITED** | 无直接证据，解释性假设 |
| 1.6 卡死 = 实体传感器满量程故障 | **SCOPE-LIMITED** | 数字模拟 |
| 27.15 px 混入新协议 | **WITHDRAWN** | 不可复现 |

**全部阴性结果与已撤回结论的历史证据均保留**：`_evidence/R*_RESULTS_*.md` 与 `_evidence/r62_out/R77C_*.json`（旧版）
**字节未改**，通过 `ERRATA_INDEX.md` 标注被替代关系，不做静默覆盖。

---

## 4. 论文与图表材料状态

### 4.1 新建的两份权威文档

- **`PAPER_RESULTS_MASTER.md`**：口径声明（12 项）+ 七条主线结果表 + 图表清单与保留/更新/降级/撤回状态 + 贡献强度排序 + 一页速查。
- **`ERRATA_INDEX.md`**：**36 条**勘误，4 种状态（`SUPERSEDED` / `WITHDRAWN` / `SCOPE-LIMITED` / `RENAMED`），
  分 10 节 + 阴性结果 N-01~N-08 + 8 条引用纪律。

### 4.2 图表管线（`_evidence/r77c_fig.py` 重写）

`FIGDATA77C.json` 升级到 `version="figdata77c-v2"`，**8 个数据面板 → 7 张图**，每个面板带 `meta`
（purpose / sample / model / budget / error_bar / claims_supported / claims_not_supported）：

| 面板 | 内容 | 证据源 |
|---|---|---|
| `B1_joint` | 七方法 × B=12/24 联合优化 | `R77C_JOINT.json` |
| `B2_transfer` | 单区价值 / 贪心 / 联合搜索 + 迁移矩阵 | `R77C_TRANSFER.json` |
| `B3_equivalence` | 拓扑族等效（族内等效蓝 / 未通过红） | `R77C_STATS_V2.json` |
| `B3b_joint_equiv` | 联合族等效 | 同上 |
| `B4_robust` | nominal vs worst_abs（含无约束对照） | `R77C_IACS_V2.json` |
| `B5_bedpress` | 外部验证 + 主体级配对 CI | `R77C_BEDPRESS_V2.json` |
| `B6_decoders` | specialist vs SetDecoder | `R77C_SHARED_POS.json` |
| `B7_mlp_position` | 位置三变体（效应全 0.000） | `R77C_MLP_POS.json` |

**Origin 可直接读的数据**：`_release/fig77c/tables/` 下 **9 组 × 2 格式（csv/tsv）**，
UTF-8 无 BOM、float `%.6g`，附 `README_TABLES.md`（单位纪律）。
已有 SVG/PNG/绘图代码**全部保留**（`tools/plot_paper.py` 未改，`FIGDATA72.json`/`FIGDATA77.json` 字节未动）。
**未为任何未验证结果生成虚构数据**；**未重画合作作者已完成的图片**。

### 4.3 文档修订范围（不是追加说明，是修正正文）

已重写 R77-C 段的 8 份：`HANDOFF.md`、`KNOWLEDGE.md`、`STATE.md`、`VERIFIED_DATA_MASTER.md`、
`ALGORITHM_MASTER.md`、`PAPER_GUIDE.md`、`FIGURE_GUIDE.md`、`ASSET_MANIFEST.md`
（统一标题改为 `## R77-C/D 增补（R77-D 修正后）`，内含"与 R77-C 的关键差异"表与禁用表述替换表）。

已修正正文过期数字：`AGENTS.md`（地板 27.15→20.20 ×2、"岭好 6%"→同协议 13.6%/20.0%）、
`README.md`（§1 三条结论 + 口径注 + U1/U3）、`COAUTHOR_GUIDE.md`（D2 部分关闭、D3 数值）、
`ALGORITHM_MASTER.md §7.3`、`VERIFIED_DATA_MASTER.md §零信息参照/§10/E1`、`HANDOFF.md #62`。

本轮新增修正：`README.md §1.3`、`PROJECT_OVERVIEW.md §0/§1.2/§1.3/§4 线 3/§8`、
`LIMITATIONS_AND_FAILURES.md §0.1 + §R77-C/D 增补（L14–L23 + F11）`、`REPRODUCIBILITY.md §12`、
`manifest.json`（新增 `r77d` 段 + `figures.r77c_v2` + 重写 `delivery`/`revision`）。

---

## 5. 测试 / 冻结资产 / 远端 CI

| 项 | 结果 |
|---|---|
| `p_b/tests/test_r77c_methods.py` | **21 passed**（12 → 21，新增 9 项不变量） |
| `p_b/tests` 全套（本地，有 torch/scipy/数据） | **180 passed** |
| `p_b/tests` 全套（GitHub Actions，无 torch、无 scipy、无数据） | **175 passed / 5 skipped**，无失败 |
| GitHub Actions `verify` | **12/12 步全绿**（run `49209069433`） |
| `tools/verify_release.py` | 交付面 **263/263**、仓库面 **718/718**、未登记 **0**、theory **27/27** |
| SEALED `p_b/protocol.py` | sha256 `14678def…dec3c2`，**未变** |
| 冻结权重 | 未改（无重训） |
| `theory/` | 字节未改 |
| `_evidence/r62_out/R77C_*.json`（旧） | 字节未改（只新增 `*_V2.json`） |
| `_evidence/r62_out/R77B_*.json` | 字节未改 |
| `_release/FIGDATA72.json`、`FIGDATA77.json` | 字节未改 |
| `p_b/`（除 tests 追加/修正） | 未改 |
| 旧标签 `v1.0-r72-frozen` / `v1.1-r74-final` / `v1.2-r76-delivery` | **未移动**（peeled commit 分别为 `760517e` / `c9948996` / `2c7d99f`） |

### 5.1 交付验证阶段新发现并修复的 4 个问题（如实记录）

这些问题不是科学缺陷，但都会让"陌生合作者只凭 URL 复现"失败，因此必须在交付前修掉：

| # | 问题 | 为什么本地复现不出 | 修复 |
|---|---|---|---|
| P1 | `R77C_IACS_V2.json` 等 4 个 R77-D 权威证据**未入仓**（被 `_evidence/r62_out/*` 忽略规则挡住） | Windows 文件系统大小写不敏感 + 文件本地存在，`os.path.exists` 恒真 | `.gitignore` 补 R77-D 白名单；5 个文件入库 |
| P2 | `R77B_TOPO_SMOKE.json` 磁盘实际名是 `R77B_TOPO_smoke.json`，与清单登记名大小写不符 | 同上（Windows 上两者等价） | 重命名为登记名；对两份清单做了大小写一致性自检（0 处不符） |
| P3 | `test_r77c_methods.py` 顶层 `import r77_train`（→ `torch`），而 CI 按设计不装 torch ⇒ collection 阶段 ImportError，**一条测试都跑不起来** | 本地装了 torch | 删死导入；`r77c_iacs.py`/`r77c_joint.py` 的 `import r77_train` 下沉到函数内 |
| P4 | `test_r77_semantics.py` 把 `import r63_japi3`（模块级 import torch）写在 `importorskip` **之前**；`r77c_stats.tost` 硬依赖 scipy；2 个测试硬依赖不入库的数据文件 | 本地 torch/scipy/数据全都有 | `importorskip` 提前；`tost` 加正态近似回退并写 `dist="t"|"normal"` 自证；数据断言前加 `pytest.skip` |

**P3/P4 的连带确认**：加入 `dist` 字段后重跑 `r77c_stats.py`，`R77C_STATS_V2.json` 的
**全部数值逐位不变**（除新增字段外 JSON 完全相同）⇒ 正式数字未受影响，只是证据自带了分布标记。

### 5.2 远端核验（`gh api` / `git ls-remote`）

| 项 | 值 |
|---|---|
| `refs/heads/main` | `149ed4a484916e62e869e9efb60fa25c9dfa2fbd` |
| `refs/tags/v1.3-r77-delivery`（peeled） | `149ed4a484916e62e869e9efb60fa25c9dfa2fbd` |
| 远端 `PAPER_RESULTS_MASTER.md` | 16,997 B ✓ |
| 远端 `ERRATA_INDEX.md` | 17,792 B ✓ |
| 远端 `_evidence/r62_out/R77C_IACS_V2.json` | 97,157 B ✓ |

---

## 6. 真正影响论文与复现的剩余缺口

| # | 缺口 | 影响 | 是否可在本轮解决 |
|---|---|---|---|
| U1 | **无同任务第二数据集**。BedPress 是不同任务（质心 vs 关节）、不同传感器、不同单位 ⇒ 只能作"方法族在独立数据集原生任务上有效" | 削弱"方法可迁移"的强度 | **否**（无授权下载新数据） |
| U2 | **SLP 无场景标签**（`site` 全 0）⇒ 医院/家庭跨场景结论被阻塞 | 撤回 1 条主张 | **否**（数据本身没有） |
| U3 | **I1 只有单种子** ⇒ `A1−I1` 的"重训不确定性"不可估，只能报主体级条件推断 | 拓扑结论的强度受限 | **否**（需重训，§7 禁止） |
| U4 | **名义约束的满足率是经验值**，不是定理 | 不能写"保证" | **否**（需理论工作） |
| U5 | **鲁棒布局作用机制无直接证据**（未做逐区饱和诊断） | 只能作解释性假设 | **否**（需新实验） |
| U6 | **Gram 内核的理论原创性未做近邻文献核证** | 不能宣称"原创理论" | **部分**（需文献综述，非代码工作） |
| U7 | **C3.3 尖锐区间界在真实模型上不可用**（单调/次模/凹性大面积不成立） | 理论只能作诊断 | **否** |
| U8 | 评估侧只用 2,000 帧、内层模型只训练 60 人 | 统计功效受限 | **否**（需重训） |

---

## 7. 交付判定

**本轮自主连续完成，无新增授权请求。** 未重训、未下载、未调用付费模型、未扩大授权、未触碰其他 Agent。
单次真实恢复尝试未消耗（无失败需恢复）。

**验收判定：通过（有条件）**。条件即 §6 的 U1–U8，全部为**已知并如实记录的边界**，不是未披露的缺陷。

**交付面固定点**（用**标签**锚定，避免"文档记录自己的 commit"这类自指）：
- 权威锚点：标签 `v1.3-r77-delivery`；实际 commit 用 `git rev-parse v1.3-r77-delivery^{}` 取
- 固定链接（永远指向交付快照）：
  `https://github.com/phr-devil/P56-Task-Oriented-Sparse-Sensing/tree/v1.3-r77-delivery`
- `main` 与标签指向同一 commit；旧标签 `v1.0/v1.1/v1.2` 未移动
- GitHub Actions `verify` 12/12 全绿（`main` 上每次 push 都跑；本文件所在 commit 亦为绿）

---

## 附录：本轮命令

```bash
# 六个修复脚本（全部离线、CPU、复用 Gram 缓存与已训练权重）
python _evidence/r77c_iacs.py     --folds 0,1,2,3,4 --budget 12 --max-calls 300 \
  --out _evidence/r62_out/R77C_IACS_V2.json                      # 592 s
python _evidence/r77c_bedpress.py --folds 5 --budget 12 --max-calls 6000 \
  --compare-scale --out _evidence/r62_out/R77C_BEDPRESS_V2.json   # ~60 s
python _evidence/r77c_stats.py    --out _evidence/r62_out/R77C_STATS_V2.json      # ~20 s
python _evidence/r77c_mlp_pos.py  --folds 0,1,2,3,4 --ks 4,8 --epochs 150 \
  --out _evidence/r62_out/R77C_MLP_POS.json                       # 239 s
python _evidence/r77c_fig.py      --render _release/fig77c      # ~10 s（含 FIGDATA77C.json + 表格）
python -m pytest p_b/tests -q                                     # 180 passed
```
