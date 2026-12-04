> ⚠️ **本文件是第 1 轮只读报告，保留原样以存审计痕迹。两处已被 R2 更正，请以下列为准：**
>
> 1. **作者选择来源判断错误**：本文 §2 判为"H3/H4/H6 同属一条消息 → NOT_AUTHENTICATED"。作者已更正：三者来自 ChatGPT 对话中**三条独立用户回复**。现行状态为 `THREE_INDEPENDENT_REPLIES_REPORTED / HOST_AUTHENTICATION_PENDING`，**不要求重选**。
> 2. **数据模型错误**：本文 §4 沿用"361 维数组"。实际 `presRaw` 为 **N×725**（361 有效 sensel + 364 永久 -1 间隙），单位 **kPa**；且存在跨受试者对齐的 `presInterpSync` 构成泄漏源。另新增官方 18 区域与 `CGF` 区域握力占比。
>
> 现行文件：`STATE.md`、`RESEARCH_RECORD.md`、`PAPER_BLUEPRINT.md`、`TASKSPEC_v1.md`、`_DATA_STAGING/D1_ZENODO_4607289/_ACCEPTANCE_2026-11-23.md`。

# P0 只读准备报告｜Sparse Tactile Glove Recoverability（H6-A）

> 状态：**DESIGN_ONLY / NOT_RUN / DATA_NOT_ACQUIRED / PROJECT_ROOT_UNVERIFIED**。
> 本文件是暂存草案，不是 PD-RW 正式科研库，不构成注册、下载、DEV、SEALED、绘图或写稿授权。
> 生成日期：2026-11-23。规则来源：远端 `WORKFLOW.md`（header 确认 `PD-RW v1.14`）+ `pd-rw-research` Skill。

---

## 1. IDENTITY

| 项 | 结论 | 证据 |
|---|---|---|
| 真实 PROJECT_ID | **无** | `project-map.local.json` 仅注册 `example-project / 37 / 44 / 48 / 49 / H6A-SLEEVE` |
| 真实 PROJECT_ROOT | **无（`PROJECT_ROOT_UNVERIFIED`）** | `D:/workbuddy-work/56` 会话开始时为空目录，仅有 `.`/`..` |
| 机器 STATE | **未创建** | 依 WORKBUDDY_START 第 1 条，ROOT 不可信时不得创建机器状态或声称正式注册 |
| MCP | **`MCP_NOT_USED`** | 无本项目 `project_id`，无注册映射；不为凑数而用数字猜身份 |

**已排除的异项目资产（不得混入）**

1. `D:/workbuddy-work/51` = `H6A-SLEEVE`（Smart-Sleeve，14 人×10 轮×18 活动，200 通道）。同属 H6-A 但**数据集与问题不同**，未复用任何状态。
2. `D:/workbuddy-work/55` 的 2026-11-23 记录 = **跨床垫最小标定**线；其 BedPress / PMD-II / PoPu 证据与本项目无关。
3. 桌面 `PDRW_H6A_D1_OFFICIAL_MANIFEST_20261116.json` 与 `PDRW_H6A_D1_verify_readonly.py` 属于 **DaRUS-4318（TPU/PLA/PET 主曲线、9 个 RH 环境）**，是另一条 `material-sensor-identifiability` 研究线。文件名同样含 "H6A_D1"，极易误接；**本轮未使用**。

> 这正是用户提示"其他附件作为待核实的历史与状态记录"的实例：附件名与本研究线同构但不相同。

---

## 2. AUTHOR_CHOICE_PROVENANCE

| 决策 | 本轮收到的内容 | 可核性 |
|---|---|---|
| H3 | A — 稀疏触觉接触信息的可恢复边界 | 仅本会话用户文本 |
| H4 | A — 21 ADL 数据证据路径 | 仅本会话用户文本 |
| H5/H6 | A — 接触信息经验可恢复性；C11 主、C08 辅；R4/P3 | 仅本会话用户文本 |

**判定：`DECLARED_SINGLE_MESSAGE / NOT_AUTHENTICATED`。**

具体缺口，不做补造：

- 用户把 H3、H4、H6 三条选择**写在同一段落**里。PD-RW v1.14 要求"三次须有各自展示卡、独立原始回复与摘要链"，且"不能同一条作者消息补造三个回应"。
- `WORKBUDDY_START.md` 自述：原始消息 ID、卡片 SHA、H1/H2 启动来源**仍待可信宿主核验**。
- 因此本轮把选择当作**方向指示**用于只读准备；**不当作**已认证的战略冻结，也不据此冻结协议或启动 DEV。

这是当前最实质的合规阻碍，不是形式问题：若宿主核验失败，H4/H6 需要重新走独立回复。

---

## 3. AUTH

- 本轮实际效果：**只读**（读文件、公开 HTTP 元数据/文献、一次 MCP 只读检查）。
- 未做且无授权：数据下载、CPU/GPU 拟合或训练、SEALED、绘图、写稿、投稿、付费、外传。
- 规则版本需如实声明：本地 `D:/workbuddy-agent/Problem-Data-Research-Workflow` HEAD `68e29c3` 的 `WORKFLOW.md` 自称 **v1.13**；v1.14 是从 GitHub `main` **只读**读取的。记 `RULE_SOURCE_STALE`（本地副本落后），不声称"已在本地 v1.14 环境执行"。

**G2 检查点已执行一次**（协议冻结前，PD-RW 强制点）：

- 调用：`case_gate_check`，`h_stage=H6`，`milestone=PROTOCOL_FREEZE`，8 维 `task_profile` 完整声明。
- 结果：`CHECKPOINT_RETRIEVAL_VERIFIED`，库内 65 例中 **0 命中** → `NO_ADMISSIBLE_CASE`。
- 含义：**没有可迁移的历史案例经验**。这是 UNKNOWN，不是"历史无失败"的正面证据，也不阻塞本次合法只读工作。不重复调用。

---

## 4. DATA_TRUTH

### 4.1 官方元数据（已核实，来自 Zenodo API）

- DOI `10.5281/zenodo.4607289`，concept `10.5281/zenodo.4607288`，发布 2021-03-16，**CC BY 4.0**，open access，仅 1 个版本。
- **全库只有 3 个文件**：

| 文件 | 字节 | md5 |
|---|---|---|
| `Dataset description.pdf` | 63,608 | `548521ce0bdd3eb0cb247ae4651ce40c` |
| `dataset.mat` | 49,542,130 | `b1c5d467036bbc71cb9f900ad2588b89` |
| `sensor.png` | 84,779 | `4e92e178e9c9ee9827e577161156db55` |

- 描述仅声明：22 名受试者（12 女 / 10 男）、21 类 ADL、Tekscan Grip System 4256E、按 ICF 手功能章节选活动。

> **关键更正**：草案原写的"361 节点、50 Hz"**不在** Zenodo 元数据里；二者来自同行评议的数据描述论文（Sensors 2021, 21(7):2594, PMC8068022）。元数据与论文必须分开引用。

### 4.2 论文级事实（Sensors 2021 描述文，已核实）

- 361 个 sensel，**"grouped in different sensing regions"**，行/列间距 4 mm，单 sensel 面积 16 mm²。
- 量程 0–75 psi（0–517 kPa）；实验前已标定、均衡、调零。
- 50 Hz；单任务平均约 14 s。
- **每名受试者对每类活动只做 1 次**，全部在一次会话内、按固定顺序完成。
- 发布前已用 **中值滤波（窗口 3）** 处理。
- **饱和 sensel 被丢弃：占全部记录值的 2%，分布在 215 个不同 sensel 上。**
- sensel 力 = 压强 × 16 mm²；握力 GF = 全 sensel 求和。
- 跨受试者对齐用零相位 3 阶 Butterworth 10 Hz + 自定义三段 time warping（用于群体曲线，不必然施加于发布文件）。

### 4.3 由此产生的三个硬事实

**(F1) 每 (受试者 × 活动) 只有 1 条记录。** 全库 462 条。因此"试次"独立性在本数据上**不可定义**，唯一独立单位是受试者（n=22）。任何帧级/窗口级随机划分都是伪重复。

**(F2) 参考真值在量程顶端被右删失，且删失位置正是高接触压力处。** 215/361 = **59.6% 的 sensel** 至少发生过一次饱和剔除。这直接打击 C11 的核心对象——"关键接触区域"。若不处理，一个在删失处输出低值的预测器会在参考上"得分更好"却在物理上错误。

**(F3) 361 不是完整矩形栅格。** 论文用"不同感测区域"描述，`sensor.png` 是区域图。因此"空间均匀覆盖"基线在缺少真实 sensel 地图时**不可定义**；同时 k=8 时整个解剖区域会完全无观测。

### 4.4 体积预算的诚实判断（不做推断）

116.7M 个数值若 uint16 ≈ 233 MB、float32 ≈ 467 MB，而文件仅 49.5 MB（压缩 4.7×/9.4×）。**uint16 + MAT 压缩下"完整 50 Hz 时间张量"是可能的，但未被证明**；每试次只存峰值/汇总图也能得到这个体积。此点必须读文件解决，不得靠推理。

### 4.5 必须由真实文件回答的 UNKNOWN

`dataset.mat` 变量名/维度/dtype、是否存 50 Hz 时间轴、试次是否拼接、饱和剔除是 NaN 还是静默丢弃、是否已 time-warped、361 的真实 (row,col,region) 映射、存储单位（psi/kPa/ADC）、21 类标签与受试者映射、每次录制的起止索引、是否存在逐 sensel 可靠性权重。

---

## 5. SCIENTIFIC_GAPS

### G-1（最高优先级）参考真值的删失污染

见 F2。若"关键区域尾部风险"建立在被删失的参考上，主贡献 C11 会变成测量伪影。**这不是可选的稳健性检查，是效度前提。**

### G-2 统计功效可能不足以支撑"布局有影响"

n=22 的配对设计只能检出中等以上效应。若事先不声明最小有意义效应量，任何 p<0.05 都可能是宽 CI 下的偶然。必须在看评价数据前冻结"最小有意义效应"，并把 CI 跨零如实写成"该 n 下未确立"。

### G-3 科学对象可能被重新定义（影响论文定位）

由 F3：k∈{8,16,32,64} 时，低 k 端平均逐 sensel RMSE 主要由"哪个区域完全没有传感器"决定，而非插值质量。**可辩护的科学对象是"区域级不可观测性 / ADL 功能性接触充分性"，不是像素级超分辨。** 这既是真实发现，也是与近邻拉开差别的关键——但它是我的科学判断，不是作者决策，不改 H6 范围。

### G-4 具名近邻已占据相邻生态位

| 近邻 | 已占据 | 本项目仍可区分的差额 |
|---|---|---|
| Kong et al., *Sci. Adv.* 11(27):eadv2124 (2025)：23 物理 taxel → 2700 虚拟 taxel，SR 因子 ≈117，定位误差 0.73 mm，含 taxel 布局**拓扑优化** | "固定少量节点 + 布局优化 + 稀疏→稠密重建" | 它是平面柔性传感器、机器人/单物体压印、合成多点堆叠、**样本级**评价；无人体手部 ADL 分布、无受试者级泛化、无区域功能指标、无删失问题 |
| "Single-Pixel Tactile Skin via compressive sampling"（Commun. Eng.）：压缩采样 + 字典学习 + OMP 重建，M 次测量恢复整阵 | "用少量测量恢复触觉阵列"的信息论式可恢复性 | 它是为压缩采样专门设计的硬件投影，不是商用阵列的固定 sensel 子集；任务是物体分类，不是受试者独立的 ADL 可恢复性 |

**一次有界检索未在本数据集上找到"sensel 子集重建/选点"的直接先例**——这是弱正面信号，**不构成完成的文献综述**。

### G-5 无外部测力真值（沿用草案）

因此不能声称"真实接触力场的严格极限"，也不能声称"完整阵列即独立外部真值"。这一点草案已写对，此处确认。

---

## 6. MINIMUM_PROBE

目标：以最低成本获取**能改变科研判断**的证据，而非跑完整模型。

### P-A｜删失审计（零建模，信息/成本比最高）

只做计数，不训练：

1. 读 `dataset.mat`，确定张量形状、dtype、时间轴是否存在、时间步数；
2. 重建删失缺失掩码 `M[sensel, t]`，统计缺失率、缺失是否与压强幅值正相关；
3. 计算**参考自身**顶层十分位压强 sensel 被删失的帧占比。

**判定**：若该占比显著（预注册阈值例如 >5%），则"关键接触"必须重定义为"非删失接触"，论文框架随之调整；若接近 0，则 F2 威胁解除，直接进入 P-B。**这一步先于任何布局比较。**

### P-B｜判别性主探针（k=16，同等预算）

只回答一个问题：**等预算下，区域级尾部损失是否由布局造成、且不能由覆盖/压力质量解释？**

| 项 | 设定 |
|---|---|
| 预算 | 固定 k=16（一个预算，不做曲线扫描） |
| 布局 | `L_alloc`（各区域均摊，保证每区域至少 1 节点） vs `L_conc`（全 16 节点压进训练集接触频率最高的 2 个区域） vs `L_freq`（训练集接触频率 top-16） |
| 重建器 | `R_linear`（诚实下限）+ `R_pca_ridge`（唯一轻量法）；不引入 GNN/Transformer |
| 划分 | LOSO，22 折；布局、PCA、ridge、阈值**只在训练受试者内拟合** |
| 主统计量 | 区域积分误差的受试者级配对差 + 95% CI；**并对（观测到的区域数、覆盖接触质量、区域平均压强）做偏效应控制** |
| 决定性结果 | 控制上述共变量后，布局的偏效应 CI 仍排除 0 ⇒ 存在覆盖之外的机制空间；CI 跨零 ⇒ 记录为覆盖受限结果 |
| 负控 | 打乱布局（保 k 与边际分布）、帧子集去删失重跑、标签置换 |
| 成本 | 462 条 × ~700 帧 × 361 维；PCA+ridge 在 CPU 上分钟级，无需 GPU |

**为何这是最小而非最便宜**：它同时检验 H1 与最强对立解释 H0，且一次即可判定"是否值得做机制研究"。若跳过它的共变量控制，得到的任何布局差异都无法与"覆盖差异"分离。

### P-C｜机制探针（仅当 P-B 为正）

针对 P-B 残留的稳定残差，设计**一个**最有信息量的机制（C08），在相同预算、相同调参预算下比较；无剩余可解释差额则如实 NARROW/HOLD。

### 预注册要求（在看评价受试者前冻结）

区域定义、接触阈值、压强权重、指标方向、最小有意义效应量、随机种子表、去删失帧子集的构造规则。

---

## 7. FILES_CHANGED_OR_UNCHANGED

**新建（暂存草案，非正式科研库）**

| 路径 | 说明 |
|---|---|
| `D:/workbuddy-work/56/DRAFT_P0_PREP_20261123.md` | 本报告 |
| `D:/workbuddy-work/56/DRAFT_TASKSPEC_v0.json` | 可执行但不运行的 TaskSpec，含 UNKNOWN 清单与 preflight 门 |

**未改动（确认）**

- 未创建 `STATE.json` / `STATE.md` / `RESEARCH_RECORD.md` / `PAPER_BLUEPRINT.md`——ROOT 不可信且无写权限。
- 未改动桌面 `TASK_EVAL_PROTOCOL_DRAFT.md`、`WORKBUDDY_START.md`。
- 未触碰 `D:/workbuddy-work/51`、`/52`、`/55`、`D:/workbuddy-agent/*` 任何文件。

---

## 8. NEXT_LEGAL_ACTION

按三层分级，只给一项主行动。

**① 现在即可做（无需新授权，但价值已很低）**

无。本轮已把公开元数据、论文级事实、近邻边界、G2 闸门做尽。继续只读检索的边际信息已不足以改变判断——**建议停止**，不做第二轮文献扫。

**② 需要具名新授权（这是唯一推荐的主行动）**

> **授权 A（小、精确、可立即核验）**：允许下载并读取 `Dataset description.pdf`（63,608 B，md5 `548521ce…`）与 `sensor.png`（84,779 B，md5 `4e92e1…`），**不含** `dataset.mat`。
>
> 这两个文件能一次性消解 4.5 节中一半的 UNKNOWN：mat 变量结构、361 的真实区域几何、存储单位。它们合计 148 KB，是当前**单位成本信息量最高**的合法动作。没有几何地图，P-B 的 `L_alloc` 与"空间均匀覆盖"基线根本无法定义。

**③ 未来条件式（本轮不启动）**

1. 授权 B：30 MB 级 `dataset.mat` 获取 + md5 对三方校验 → 才可能有 `DATA_ACQUIRED_VERIFIED`。
2. 授权 C：本项目 ROOT 注册 + 指定写权限（用于建立正式 STATE/RESEARCH_RECORD）。
3. 授权 D：本地 CPU DEV 许可（覆盖 P-A 计数与 P-B 探针，无 GPU、无付费）。
4. 宿主侧：核验 H3/H4/H6 的原始消息认证——**这是当前最实质的合规缺口**，缺它则 H4/H6 不能视为冻结。

`SEALED`、绘图、写稿、投稿：本轮及上述授权均不包含。

---

## 附：本轮实际调用留痕

- 读取：`WORKBUDDY_START.md`、`TASK_EVAL_PROTOCOL_DRAFT.md`、`project-map.local.json`、`PDRW_H6A_D1_OFFICIAL_MANIFEST_20261116.json`、`PDRW_H6A_D1_verify_readonly.py`、`51/STATE.md` 片段、`55` 记忆。
- 网络只读：Zenodo API `records/4607289`；GitHub raw `WORKFLOW.md`（确认 v1.14）；两轮有界检索（数据集规格 / 稀疏触觉近邻）。
- MCP：`case_gate_check` 一次（`CHECKPOINT_RETRIEVAL_VERIFIED`，0/65 命中）。
- 未执行：任何下载、任何拟合、任何训练、任何 SEALED 访问、任何绘图、任何稿件文本。
