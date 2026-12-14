# P56 — Task-Oriented Sparse Sensing

> **R76 交付入口（2026-12-06）**：以 R74 commit `c99489969a642ae1b9078c3e34f59d7424628ad4` 为科学基线，R75 写作/图表资产与 R75 通道勘误已合并。先读 [manifest.json](manifest.json)、[AGENTS.md](AGENTS.md)、[PAPER_GUIDE.md](PAPER_GUIDE.md) 和 [FIGURE_GUIDE.md](FIGURE_GUIDE.md)，按索引取理论、代码、真实结果；无需历史对话或另行上传 MD。**历史文档的过强表述以 PAPER_GUIDE 的引用边界为准**，原始结果与证明不改。只绘图时可运行 `python tools/plot_paper.py --out paper_figures`（需 matplotlib；不需要 SLP、权重或训练）。

> **R77-D 正式交付（2026-12-20，标签 `v1.3-r77-delivery`）**：R77-A/B/C/D 四个研发轮次的修复**已合并进 `main`**，
> 本文件即为最新交付面。**读论文数值前先读两份新文件**：
> [`PAPER_RESULTS_MASTER.md`](PAPER_RESULTS_MASTER.md)（最终权威结果总表：口径声明 + 七条主线 + 图表清单与保留/更新/降级/撤回状态）
> 与 [`ERRATA_INDEX.md`](ERRATA_INDEX.md)（34 条统一勘误索引：`SUPERSEDED` / `WITHDRAWN` / `SCOPE-LIMITED` / `RENAMED`）。
> 历史报告、冻结结果、理论原件**未改动**，被替代内容一律通过勘误索引标注，不做静默覆盖。
> 本轮修复记录见 [`R77D_RESULTS.md`](R77D_RESULTS.md)。
>
> **R77-A 研发分支（2026-12-13）**：`r77-a-fix` 在 R76 基线上修了关节语义、测量粒度、扰动契约与统计口径，
> 新增 `r77_semantics / r77_prep / r77_measure / r77_contract / r77_stats / r77_models / r77_bench / r77_c3`。
> **冻结权重、协议、理论原件、聚合主表均未改动**；新口径见 [`R77_FIXES.md`](R77_FIXES.md) 与 `_release/PAPER_TABLE77.json`。

**用少量压力读出区估计 14 个卧位全身关节的 2D 坐标，并回答"预算锁死时读出点该放在哪、被推动或脱落时会怎样坏"。**

> **接收说明（自包含）**：收到本项目 URL 后，首先阅读 `README.md`、`manifest.json` 和 `AGENTS.md`，固定实际 Git 版本（`git log -1`），再按索引读取核心理论、算法、原始结果、论文及图表材料。完整理解研究问题、理论与边界、算法、真实成果、失败经验、复现条件及后续任务，注明证据来源和不可读内容。**无需额外 Prompt、Skill 或 MD 文件**。默认只读；用户要求绘图、写作或继续研发时，按仓库内 `FIGURE_GUIDE.md`、`PAPER_GUIDE.md`、`HANDOFF.md` 的对应说明开展工作。

冻结版本 **R72（2026-12-03）**，理论副线 **T05-C（2026-12-04）** 已合入 `theory/`。
算法开发已停止；本仓库是**可复现的交付面**，不是活跃开发分支。
全 CPU、零训练即可复现全部主表（复用冻结权重）；理论包按原结构合入、字节未改。

> **⚠ 先读一条勘误（R75，R76 已合入）**：14 个通道的**名字**在 R55–R74 一直用错了——官方 SLP 名序是
> `R_Ankle, R_Knee, R_Hip, L_Hip, L_Knee, L_Ankle, R_Wrist, R_Elbow, R_Shoulder, L_Shoulder,
> L_Elbow, L_Wrist, Thorax, Head`（ch0 = 右踝，ch13 = 头）。**数组、权重、聚合数字都没错**，
> 错的是"哪个关节"的说法。原模型的 `ORDER/PARENT` 是**固定索引连接表，不是解剖拓扑/骨链**。
> 凡引用逐关节结论，先看 [`R75_ERRATA.md`](R75_ERRATA.md)（映射表 §2、重标清单 §6.2、撤下清单 §6.3）。

---

## 1. 三条结论

1. **恢复能力有一条经验边界。** 5 折受试者隔离、102 人、13,770 帧，14 关节平均误差从 k=1 的 **17.79 px**
   单调降到 k=72 的 **9.58 px**；要 12 px 需约 **20 个区**（27.8%），9.5 px 在 f0 已测布局中未达到（其他折见 F9）。
   这是固定模型及已测布局的经验曲线，不是数据固有或物理极限。
   > **口径**：17.79 / 9.58 属 **R72 `xdec` 口径**（逐关节标准化后反变换的 14 关节均值）。R77 统一口径下的
   > **零信息地板是 20.20 px**（5 折主体等权 19.93/20.11/20.80/20.67/19.49，帧均值 20.18，中位数姿态 20.01），
   > **两个数不能相减**。R77 同协议增益为 k=4 **13.6%** / k=12 **20.0%**（见 `PAPER_RESULTS_MASTER.md` §1.1）。
   > 历史 27.15 px 不可复现，已撤回（`ERRATA_INDEX.md` E-01）。
2. **选点必须用数据优化，"几何直觉"会输。** 同成本 + 严格嵌套（内层 4 组受试者隔离，选点只用训练折）下，
   `nomopt` 在已测候选与目标中未被支配；最远点采样 / 均匀网格 / 随机 / QR / k-means 等 6 个外部基线
   在评估侧全更差（**+0.11 ~ +2.53 px**，5 个线性口径 × 3 个 k = **15/15 全同向**）。
   **这是唯一跨解码器稳健的算法结论。**
3. **R72 的"鲁棒重排"否证只在它自己的协议内成立。** 固定 12 区、只换区的五个扰动感知选择器
   （ECR / plainrob / rob6 / rob12 / DiffRob）都要付 **+0.31 ~ +0.54 px** 名义代价，换来 0 或负的鲁棒收益；
   `plainrob` 在模拟缺测轴上观察到 +0.686 px 的误差增加（超过报告 MDD，未有对应 CI）⇒ **该协议下无免费午餐，这条线已退役**。
   > **R77-D 修正（E-35）**：把搜索空间扩到**联合（布局 × 粒度）**、并把名义约束**写进搜索目标**（字典序
   > `(violation, worst, nominal)`）后，最坏损伤可从 **34.48 px 削减到 19.07 px（44.7%）**，名义代价仅 **+0.15 px**
   > （远小于 ε=0.30），设计侧与外层 **5/5 可行**。因此**不得**再写"鲁棒布局不可能有收益"；
   > 只能说"R72 的固定 12 区重排协议下无收益"。见 `PAPER_RESULTS_MASTER.md §1.6`。

### 1.1 一条必须带前缀引用的否证

> R71 曾报「丢失 6 区比移动 6 区严重 **4.6 倍**」「净零形变比同向位移更糟 **+2.90 pp**」。
> **R72 用闭式岭回归（无注意力 / 无训练 / 无先验）在同一 SLP 与相应候选/扰动协议上对照（精确布局集合与聚合口径见 FIGURE_GUIDE），两条都不复现**：
> fail/partial = **0.32–0.43**（反而更轻 2.3–3.1 倍），zeromean−partial = **−15.7 ~ −26.9 pp**（反而更轻；R72 原文的 −12.6~−19.6 是"相对 partial 的百分比"，R77 已改为对名义误差的百分点，见 `R77_FIXES.md` §6）。
> **5 个特征口径 × 3 个 k = 15/15 全部反向。**
> 即使给线性解码器补上「每槽读数指示位 + 训练期丢槽增广」（`aug2_mask` 口径），结论一字不变
> ⇒ 补充指示位未复现 JAPI 的方向，注意力/掩码通道是待验证解释，非已隔离因果机制。
> **引用时必须写成"在 JAPI 上"**，不得当作数据的内在性质。详见 `LIMITATIONS_AND_FAILURES.md` §2。

---

## 2. 科研状态分层（本仓库的核心约定）

所有内容按**证据强度**分四档，不混写。分界线是：**换个解码器 / 换批受试者，它还成立吗？**

| 档 | 含义 | 数量 | 在哪 |
|---|---|---|---|
| **有效** | 跨解码器或跨折同向，可进论文 | 12 条 | `VERIFIED_DATA_MASTER.md` §2–§7 |
| **探索性** | 只在 JAPI 上成立，或样本不足（n<5） | 6 条 | `VERIFIED_DATA_MASTER.md` §9、`LIMITATIONS_AND_FAILURES.md` §2 |
| **退役** | 方法被否，代码保留作阴性证据 | 9 项 | `ALGORITHM_MASTER.md` §7、`LIMITATIONS_AND_FAILURES.md` §4 |
| **撤回** | 口径修正后不再显著 | 1 条 | `LIMITATIONS_AND_FAILURES.md` §3 |

退役 ≠ 删除。`ECR`、`DiffRob`、`plainrob`、`rob6`、`rob12` 的代码与结果都留着，
因为**"它不行"本身是可引用的证据**。

**理论副线另有一套等级**（T 条件性数学命题 / N 合成数值 / R 报告级真实证据 / S 待核证转述 / H 假设），
与上面四档**不可互换**。理论包的入口是 `theory/THEORY_HANDOFF.md`，其证据等级与成立条件见 `theory/README.md` §3。

---

## 3. 快速开始

### 3.1 没有数据（5 分钟，验证交付完整性）

```bash
pip install -r requirements.txt          # 实际只需 numpy + torch(cpu) + pytest
python tools/verify_release.py           # 校验全部交付文件的 sha256
pytest p_b/tests -q                      # 155 项测试（120 协议 + 35 R77），不读数据
python -m py_compile _evidence/r7*.py    # 语法门禁
```

### 3.2 有数据（30 分钟，复现 8 个关键数字）

数据**不在仓库里**（第三方许可，仅非商业科研）。放置方式见 `_data_staging/README.md`：

```
<ROOT>/_data_staging/R55/slp_cache.npz     # 30,194,068 B，sha256 见 _release/DATA_SPLITS.json
```

```bash
python tools/verify_release.py --data    # 先确认数据 sha256 对得上
bash _release/RUNBOOK.sh                 # 最短复现路径（零训练，复用冻结权重）
```

> 数据版本不同也能跑，但**不要**声称复现了本文档数字——见 `REPRODUCIBILITY.md` §3.4。

---

## 4. 仓库地图

```
.
├── README.md                     ← 你在这里
├── manifest.json                 机器可读入口（AI 先读这个）
├── R75_ERRATA.md                 **14 通道映射 + 标签勘误（引用逐关节结论前必读）**
├── R77_FIXES.md                  **R77-A 修复清单：语义/测量/契约/统计 + 未验证项**
├── AGENTS.md                     ← 给 AI 协作者的规则与检索协议
├── PAPER_GUIDE.md                论文写作口径 + 主张—理论—证据索引
├── FIGURE_GUIDE.md               17 面板的数据源、单位与统计边界
├── PROJECT_OVERVIEW.md           ① 研究背景 / 问题 / 技术路线 / 成果
├── ALGORITHM_MASTER.md           ② 有效算法：原理、结构、实现、创新点
├── VERIFIED_DATA_MASTER.md       ③ 可信数字：每个数都能反查到 JSON
├── REPRODUCIBILITY.md            ④ 环境、数据、命令、复现路径
├── LIMITATIONS_AND_FAILURES.md   ⑤ 局限、失败方法、撤回结论、交付缺口
├── ASSET_MANIFEST.md             ⑥ 资产清单（人读版）
├── HANDOFF.md                    交接手册（规则、坑、下一步）
├── KNOWLEDGE.md                  126 条硬事实（带证据路径）
├── STATE.md                      逐轮状态账本
├── theory/                       理论副线（T05-C 冻结包，28 文件，字节未改）
│   ├── README.md                 合入说明 + 外部源映射 + 阅读顺序（**先读这个**）
│   ├── THEORY_HANDOFF.md         **最新实证口径**（覆盖 T05-A 的临时表述）
│   ├── THEORY_CLAIMS.md          主张筛选：保留 / 降级 / 删除
│   ├── THEORY_MASTER.md          数学正文与附录
│   ├── 56_sub_T01…T04/, 56C_R21/ 各子任务推导 + 脚本 + EVIDENCE.json
│   ├── REFERENCES_INDEX.md       文献索引（未做全文优先权核证）
│   └── history/                  早期交接（只追溯，不是现行指令）
├── ARCHIVE_INDEX.md              根目录历史档案导航（R12–R20 早期路线）
├── .github/workflows/verify.yml  CI：哈希 + 120 项协议测试 + 17 面板重绘 + SEALED 校验
├── tools/
│   ├── verify_release.py         交付校验入口（纯标准库，不需要数据）
│   ├── build_manifest.py         生成仓库面清单（读 git ls-files）
│   └── plot_paper.py             17 面板 / 51 文件重绘入口（需 matplotlib；不需要数据/权重）
├── p_b/                          SEALED 协议 + 120 项门禁测试（**不要改**）
├── _release/                     机器可读交付：ENV / MODEL_INDEX / DATA_SPLITS
│                                 / ASSET_MANIFEST.json（交付面 184 条 / 183 唯一）
│                                 / REPO_MANIFEST.json / FIGDATA72 / R75_FIXED / PAPER_TABLE77 / RUNBOOK.sh
├── _evidence/
│   ├── r55_data.py … r72_pack.py 全部脚本（含已退役方法，按轮次命名）
│   ├── r77_*.py                 **R77 修复模块**：semantics / prep / measure / contract / stats / models / bench / c3
│   ├── R*_RESULTS_*.md           27 份轮次报告（含失败轮）
│   └── r62_out/                  85 个产物（51 交付面 + 34 历史证据）+ 30 个冻结权重
└── _data_staging/
    ├── README.md                 数据放置点（**目录内无数据**）
    └── tools/r32_slp_cache.py    **SLP 预处理脚本**（从原始数据重建缓存，D1 已关闭）
```

根目录其余 `A0_*` / `H8_REVIEW_*` / `G4_*` / `E7_*` 等是 R20 之前的**立项与门禁记录**，
不影响复现，按需查阅即可。

---

## 5. 阅读顺序

**人（合作作者，约 90 分钟）**

1. `PROJECT_OVERVIEW.md` — 15 min，知道在做什么
2. `VERIFIED_DATA_MASTER.md` §2–§7 — 20 min，知道哪些数可信
3. `ALGORITHM_MASTER.md` §2–§4 — 25 min，知道怎么做的
4. `LIMITATIONS_AND_FAILURES.md` §1–§4 — 20 min，知道哪里不可信
5. `REPRODUCIBILITY.md` §6 — 10 min，知道怎么验
6. **理论线**：`theory/THEORY_HANDOFF.md` → `theory/THEORY_CLAIMS.md` §3 — 25 min，知道理论主张的**成立条件**（不是"已证规律"）

**AI（按需检索，不要通读）**

1. `AGENTS.md` → 仓库协议、禁止事项、检索方法
2. 需要某个数字的出处 → `VERIFIED_DATA_MASTER.md` 的「证据路径」列
3. 需要某条结论的强度 → `KNOWLEDGE.md` 对应编号（109–116 是 R72 新增的纠错条目）

---

## 6. 证据怎么查

任何数字都能在三步内落到文件：

```
数字 → VERIFIED_DATA_MASTER.md 的证据路径列 → _evidence/r62_out/*.json 的具体键
```

例：

| 想查 | 打开 | 键 |
|---|---|---|
| k=4 的 14.92 px | `r62_out/FINAL67.json` | `table["4"]["plain"]["err_px"]` |
| 外部基线差多少 | `r62_out/XDECANA72.json` | `q4_external` |
| 某条结论显不显著 | `r62_out/RESTAT72.json` | `ALG71[...]["verdict"/"mdd_re"]` |
| 审计过没过 | `r62_out/AUDIT72.json` | `checks[]`（126 条） |
| 图怎么画 | `_release/FIGDATA72.json` | `F1_* … F9_*` |
| 次可加性/上下文的机器源 | `r62_out/CTXANA70.json` | `curve`（F8 的 `measured_D` 来源）、`single_stats`、`resid_*` |
| 机制/测量/可加性（R66–R70） | `r62_out/MECH66.json`、`MEAS67.json`、`ADD69.json`、`REP69.json`、`REG69_f*.json` | 见 `ASSET_MANIFEST.md` §4 末表 |
| 历史证据（R65–R70，34 个） | `r62_out/` 下 `ALG3`、`ALG70`、`MECH69`、`SPACE69`、`SEL69`、`CMP69`、`AUDIT69/70` 等 | `KNOWLEDGE.md` / `HANDOFF.md` 按名引用处；属仓库 history 层，不属交付面 |
| 理论命题的成立条件 | `theory/THEORY_MASTER.md` | 按 C1/C2/C3 分节，条件写在命题旁 |
| 理论包完整性 | `theory/SHA256SUMS.txt` | `cd theory && sha256sum -c SHA256SUMS.txt` |

`KNOWLEDGE.md` 的每条都带 `证据：...` 后缀，可直接照抄路径。

---

## 7. 未解决问题

| 编号 | 问题 | 影响 |
|---|---|---|
| **U1** | **没有同任务第二数据集**（SLP 102 人；R77-C 已加 BedPress 原生任务复验） | 所有"普适"宣称都受此限制；外部效度缺口 |
| **U2** | `dropm` 只改掩码、不改压力场 | "真实脱落"的信息结构与物理脱落不同 |
| **U3** | 没有**强**交叉解码器（岭比零信息好约 9%） | X1/X2 的最终裁决还差一步 |
| **U4** | 统计功效不足（nF=5，MDD≈0.2–0.5 px） | 小效应不可判定 |
| **U5** | 次可加性只有 4 个点 | 不能拟合，只能陈述 |
| ~~D1~~ | ~~数据缓存构建脚本不在本仓库~~ | **R74 已关闭**：`_data_staging/tools/r32_slp_cache.py` 已入仓，并实测重建后 7 个数组逐元素一致 |
| ~~D6~~ | ~~14 通道关节标签错标（自拟名序 ≠ 官方 LSP 名序）~~ | **R75 已更正**：映射表与重标/撤下清单见 `R75_ERRATA.md`；数组、权重、聚合数字不变；遗留 4 项需新实验（§6.4） |
| **T1** | C3.1 的 `J_loss` / `J_output` 占比未在真实 JAPI 上闭环 | 输出分解仍是代数恒等式，不能说"哪一项主导" |
| **T2** | C3.3 的有限测量锐界未在真实数据上验证形状约束 | 不能把它当"未知扰动风险保证" |
| **T3** | 参考文献只到摘要级，未做全文优先权核证 | 不能宣称数学首创 |
| **U6** | **「同信息」架构对照不成立**：JAPI 吃 896 像素，岭吃 4–12 标量 | R67–R72 的"JAPI vs 岭"只能读作"不同测量 + 不同解码器"；`r77_measure` 已给五种算子与三口径，公平对照待 R77-B |
| **U7** | 归一化 mu/sd 与填充值用全数据集 | 弱泄漏（\|Δmu\|/sd ≤ 0.013），已提供折内接口 `r77_prep`；冻结权重仍须配全局参数 |
| **U8** | R72 岭 α 在内层 OOF 场景可能含内层留出组 | 超参级污染；`nested_alpha(strict=True)` 已实现，**未运行** |
| **U9** | 正确骨链（`anatomical`）与无链（`independent`）无权重 | R77-B 重训才能回答"骨链是否有用" |

完整清单与优先级见 `LIMITATIONS_AND_FAILURES.md` §9 与 `HANDOFF.md` §11.5。

---

## 8. 后续研发入口

三条路，按性价比排序（理由见 `HANDOFF.md` §11.5）：

1. **补第二数据集** —— 唯一能救"普适性"的动作。
2. **训一个强交叉解码器**（≪1M 参数的小 Transformer，CPU 数小时）—— 裁决 X1/X2。
3. **投方法学短文** —— E9（修订评价后早期 −0.303 px 变为 −0.014 px，不能独立归因）+ X1/X2 的 15/15 反向 +
   E6 的 15/15 同向，三条均是本任务条件下的方法学证据，最可能被引用。

**不要**把"JAPI 鲁棒性"当主贡献投 —— 它已被本项目自己的验证打回。

---

## 9. 边界与许可

- **不重新分发数据。** SLP 仅授权非商业科研使用；仓库只含代码、权重（本项目训练）、结果与文档。
- **`p_b/` 是 SEALED。** `p_b/protocol.py` 的 sha256 `14678def…3c2` 是冻结标记，任何改动都会使历史数字失效。
- **权重是本项目产出**（30 个 `.pt`，共 113.6 MB），随仓库分发，MIT 许可（见 `LICENSE`）。
- **理论包 T05-C 由合作方提供**（zip 206,968 B，sha256 `5ce108e1…`），按原结构合入、**字节未改**；
  修订请新增文件并记录差异，不要原地编辑（否则 `SHA256SUMS.txt` 失效）。
- 代码许可 MIT；文档 CC BY 4.0；数据遵循原数据集条款。

---

**版本**：R72（主线）+ T05-C（理论）· R76 交付整合 · **R77-A 修复分支**（`r77-a-fix`，未合并、未打标签）
**标签**：`v1.0-r72-frozen`（主线冻结）、`v1.1-r74-final`（主副线合并交付）、`v1.2-r76-delivery`（R76 正式交付）
**提交**：见 `git log -1`
