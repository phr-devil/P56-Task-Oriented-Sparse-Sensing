# AGENTS.md — 给 AI 协作者的仓库协议

## R75｜URL-only 接收与写作协议（现行）
收到本项目 URL 后，先读 README、manifest.json 和 AGENTS，记录实际 Git commit；按索引读 PAPER_GUIDE、FIGURE_GUIDE、核心数学/代码/结果。报告研究问题、理论及成立条件、算法、真实成果和可定位证据、阴性结果、失败与未完成事项、复现条件及后续建议；注明不可读内容。不需额外 Prompt 或 Skill。默认只读，用户要求绘图/写作时可在独立工作目录生成稿件和图表，不改冻结资产；要求研发时另开分支并确认资源及协议。PAPER_GUIDE 的引用边界覆盖下文旧措辞；FIGURE_GUIDE 指定各图源、单位、统计与冲突处理。MDD 不是显著性检验；同向不证明因果，弱对照不隔离机制。源数值冲突先检查实际 JSON、聚合口径与代码，不改写冻结证据。若新增交付文档，更新 ASSET_MANIFEST 对应条目，再更新 REPO_MANIFEST（先 git add，生成后再次 add），不得用旧 r72_pack.py 覆盖 R75 入口或 FIGDATA72。

> 你正在接手一个**已冻结**的科研项目（主线 R72，2026-12-03；理论副线 T05-C，2026-12-04）。
> 算法开发已停止，本仓库是交付面：**代码 + 权重 + 结果 + 文档 + 理论**。
> 你的任务通常是"理解 / 核验 / 复用"，而不是"改进指标"。
>
> 读完本文件（约 10 分钟）你应当能：在不问原作者的前提下，判断哪些结论可信、
> 找到任何数字的出处、跑通复现、并知道哪些事**绝对不能做**。

---

## 1. 事实卡（先记住这十个字段）

| 字段 | 值 |
|---|---|
| 任务 | 少量压力读出区 → 14 关节 2D 坐标 |
| 数据 | SLP 卧床压力，102 受试者 / 13,770 帧 / 192×84 / 14 关节 |
| 区域 | 12 行 × 6 列 = **72** 个读出区 |
| 主模型 | **JAPI-V3-I**（`ionly` + refine 0），**926,889** 参数 |
| 划分 | 5 折受试者隔离，`folds(k=5, seed=0)`，测试折 21/21/20/20/20 |
| 指标 | 14 关节平均欧氏误差 × 209.57 = px |
| 主结果 | k=4 **14.92 px**（每折最优布局）/ **15.36 px**（34 候选池平均） |
| 地板 | 常数均值姿态 **27.15 px**（同口径 5 折） |
| 上限 | k=72 读满 **9.58 px** |
| 状态 | 冻结；零训练可复现；全 CPU；无 GPU 依赖 |
| **关节名序** | 缓存 ch0–13 = **`R_Ankle, R_Knee, R_Hip, L_Hip, L_Knee, L_Ankle, R_Wrist, R_Elbow, R_Shoulder, L_Shoulder, L_Elbow, L_Wrist, Thorax, Head`**（官方 LSP）。旧文档的 `Head/Neck/…/?` 是**错的**，见 `R75_ERRATA.md` |
| **连接结构** | **固定索引（fixed-index）**：`ORDER/PARENT` 按数组下标写死，**不是**人体解剖拓扑/骨链；13 条边只有 7 条解剖相邻（证据：`ALGORITHM_MASTER.md` §1.5、`R75_ERRATA.md` §5） |
| 理论副线 | **T05-C**（`theory/`，28 文件，字节未改）；**`theory/THEORY_HANDOFF.md` 是最新实证口径** |

**当前版本**：**R76 交付整合**（科学基线 R72 + 理论 T05-C；R75 通道勘误已合入 `main`）。
任何与本文件冲突的旧文档，以本文件 + `VERIFIED_DATA_MASTER.md`（实验数字）+ `R75_ERRATA.md`（关节名）
+ `theory/THEORY_HANDOFF.md`（理论口径）为准。

---

## 2. 十条硬规则

违反其中任何一条，你产出的结论都不可引用。

1. **`p_b/` 是 SEALED。** `p_b/protocol.py` 的 sha256 前缀 `14678def…` 是冻结标记。
   不要修改、不要"顺手格式化"、不要绕过测试。改动即历史数字全部失效。
2. **不要重新训练 JAPI。** 架构在 R63 冻结，已有容量与监督尝试未建立进一步收益，不能证明不存在模型瓶颈。
3. **不要重启鲁棒重排。** ECR / plainrob / rob6 / rob12 / DiffRob 全部退役，
   代价与收益已算清（`ALGORITHM_MASTER.md` §7）。想验证就说"这是新假设"，别当改进。
4. **不要伪造或"补全"数字。** 每个数字必须有 `_evidence/r62_out/*.json` 里的键支撑。
   找不到出处就写"未记录"，不要插值、不要从图表估读。
5. **机制主张必须跨解码器。** 只有 JAPI 上的结果，写成"在 JAPI 上"；
   写成"数据表明"即为学术不实。本项目的 X1/X2 就是被这条打回的。
6. **区分四档状态**：有效 / 探索性 / 退役 / 撤回（见 §4）。不要把探索性写成有效。
7. **撤回的条目不得复活。** `failrob3|fail1` +0.232 已撤回（m 应为 12 而非 5）。
   若你算出它显著，先检查你的 m。
8. **不要重跑已完成的有效审计。** `AUDIT72.json`（126 项 0 失败）、`AUDIT_R66`、
   `AUDIT70`、`STRICT70`、`PROV67` 已通过，重复跑只烧算力。
9. **算力边界**：全 CPU，不下载模型、不调付费 API、不用 GPU。累计预算 120 CPU·h（已用 ≈90）。
10. **不要动数据许可。** 不复制、不镜像、不"临时上传" SLP 数据；见 `_data_staging/README.md` §1。

---

## 3. 仓库地图（按"我要做什么"索引）

| 我要… | 读这个 | 不要读 |
|---|---|---|
| 知道项目在做什么 | `PROJECT_OVERVIEW.md` §0–§2 | `STATE.md`（太长） |
| 知道某个数字可不可信 | `VERIFIED_DATA_MASTER.md` | 轮次报告 |
| 知道某个通道是哪个关节 | **`R75_ERRATA.md` §2**（映射表） | 任何轮次报告里的关节名 |
| 知道算法怎么实现的 | `ALGORITHM_MASTER.md` §2–§4 | `r63_japi3.py` 全文 |
| 知道哪里不行 | `LIMITATIONS_AND_FAILURES.md` §1–§4 | — |
| 复现 | `REPRODUCIBILITY.md` + `_release/RUNBOOK.sh` | — |
| 查某条硬事实 | `KNOWLEDGE.md`（126 条，带证据路径） | — |
| 接手开发 | `HANDOFF.md` §11（规则 31–33、未解决、三条路） | — |
| 查历史轮次 | `_evidence/R*_RESULTS_*.md`（27 份） | 根目录 `H8_REVIEW_*` |
| 知道理论主张能不能引用 | `theory/THEORY_HANDOFF.md` §3（成立条件 + 缺口列） | `theory/history/*` |
| 知道某条理论命题怎么证 | `theory/THEORY_MASTER.md` 对应节 | `theory/history/*` |
| 知道理论包有没有被改过 | `cd theory && sha256sum -c SHA256SUMS.txt` | — |
| 翻早期（R12–R20）档案 | `ARCHIVE_INDEX.md`（按用途索引，含"哪些已作废"） | 直接读 `G4_*`/`H8_*` |

**根目录的 `A0_*` / `A1A4_*` / `E7_*` / `G2_*` / `G4_*` / `G5_*` / `H8_*` / `PB_S0_*` /
`PROTOCOL_CONFIRMATION_*` / `R19/R20_RESULTS`** 是 R20 之前的立项、评审与门禁记录。
它们**不影响复现**，除非你要追溯"为什么选了这个任务"——索引见 `ARCHIVE_INDEX.md`（含"哪些已被取代/作废"）。

---

## 4. 四档状态（引用前必须确认档位）

| 档 | 判据 | 允许的写法 |
|---|---|---|
| **有效**（12 条） | 跨解码器或跨折同向，且审计过 | "在所测协议下观察到差值（+a ~ +b px，5 折）" |
| **探索性**（6 条） | 只在 JAPI 上成立，或 n<5 | "在 JAPI 上，X 比 Y 严重 4.6 倍" |
| **退役**（9 项） | 方法被否，代码保留 | "该方法已测试并否证（代价 +0.54 px，收益 ≤0）" |
| **撤回**（1 条） | 口径修正后不显著 | 不要引用；若要提，写"R71 报过，R72 撤回" |

具体条目见 `VERIFIED_DATA_MASTER.md` 的分档表与 `LIMITATIONS_AND_FAILURES.md` §3–§4。

**理论侧是另一套等级**（不可与上表互换）：**T** 条件性数学命题 / **N** 合成数值 / **R** 报告级真实证据 /
**S** 待核证转述 / **H** 假设。C1–C3 是 T+N，**不是**"已证规律"；引用必须带成立条件。

---

## 5. 证据检索：从数字到文件的三步法

```
① 在 VERIFIED_DATA_MASTER.md 找到该数字所在行 → 读「证据路径」列
② 打开 _evidence/r62_out/<文件>.json → 按 §5.1 的键路径取值
③ 若该 JSON 是逐折产物，先确认 5 折齐备（folds: [0,1,2,3,4]），再取均值
```

### 5.1 常用键路径

| 你要 | 文件 | 键 |
|---|---|---|
| 主表 k 的误差 | `FINAL67.json` | `table[str(k)]["plain"]["err_px"]` |
| 每折最优布局 | `FINAL67.json` | `table[str(k)]["plain"]["per_fold"]` |
| 9 方法 × 5 轴竞争 | `ALG71.json` | `method[<name>]` |
| 失效轴竞争 | `ALG71F.json` | `method[<name>]` |
| 显著性（已纠 m） | `RESTAT72.json` | `ALG71[...]` / `ALG71F[...]` 的 `mu` / `mdd_re` / `verdict` |
| 四类扰动幅度 | `PERTANA71.json` | `summary` |
| 逆向设计满足率 | `DESIGN71.json` | `rows[].sat<eps>` |
| 交叉解码器分析 | `XDECANA72.json` | `q1_magnitude` / `q2_transfer` / `q3_selection` / `q4_external` / `flags` |
| 零信息地板 | `XDECANA72.json` | `zero_info_baseline_px` |
| 审计 126 项 | `AUDIT72.json` | `checks[]`（`id` / `expect` / `got`） |
| 成本台账 | `AUDIT72.json` | `cost_recount` |
| 图数据 | `_release/FIGDATA72.json` | `F1_*` … `F9_*` |
| 理论命题与证明 | `theory/THEORY_MASTER.md` | 按 C1 / C2 / C3 分节 |
| 理论合成证据 | `theory/56_sub_T0*/T0*_EVIDENCE.json` | 键名见 `THEORY_MASTER.md` §6 |
| 理论包文件哈希 | `theory/SHA256SUMS.txt` | 27 条，`sha256sum -c` |
| **通道 → 关节名** | `_evidence/r62_out/R75MAP.json` | `cache.channels[]`（`channel` / `official_name` / `legacy_name` / 均值行列 / 可视野率） |
| **官方名序来源** | `R75MAP.json` | `official.joints_14` + `official.sha256`（官方代码文件哈希） |
| **逐关节误差（官方名）** | `R75MAP.json` | `per_joint.by_k.<k>.official` |
| **溯源与两种校验** | `R75MAP.json` | `cache.rebuild`（M-B）/ `verification.M_A_archive`（M-A） |
| **修订前后一致性** | `_release/R75_FIXED.json` | `frame_err_sha256`（判据）/ `metrics.err_px` |

### 5.2 一致性检查（引用前的 30 秒自检）

- 这个数是**每折最优**还是**候选池平均**？（14.92 vs 15.36，差约 0.44 px，不可混用）
- 这个数是**设计侧**还是**评估侧**？（选点只看设计侧，报告必须用评估侧）
- 这个数的 m 是多少？（`ALG71` m=40，`ALG71F` m=12，误用 m=5 会多报显著）
- 这个数是**实际前向**还是**条件数 ×2**？（6,174 vs 6,220）

---

## 6. 复现命令

```bash
# 0) 完整性（不需要数据，5 分钟）
python tools/verify_release.py            # 交付面 + 仓库面 + theory/SHA256SUMS
pytest p_b/tests -q                      # 期望 120 passed
python -m py_compile _evidence/r7*.py
cd theory && sha256sum -c SHA256SUMS.txt && cd ..   # 期望 27 条 OK

# 1) 数据（第三方，需自备；见 _data_staging/README.md）
python tools/verify_release.py --data    # sha256 必须匹配 DATA_SPLITS.json

# 2) 最短复现路径（零训练，复用 30 个冻结权重）
bash _release/RUNBOOK.sh

# 3) 只重画图（不需要数据）
python - <<'PY'
import json; F=json.load(open('_release/FIGDATA72.json',encoding='utf-8'))
print(list(F))   # F1_* … F9_*，每个都是可直接画的表
PY
```

**环境**：python 3.13.14 / numpy 2.5.4 / torch 2.15.0+cpu / pytest 9.2.0（`requirements.txt`）。
**线程**：`--threads 4~5`。线程数会改变浮点归约顺序，**同结论比较必须同线程数**。

---

## 7. 术语表

| 术语 | 含义 |
|---|---|
| **JAPI-V3-I** | 主模型。`ionly` 输入（只用压力通道）+ refine 0（无迭代精化），72 区注意力池化 → 14 关节 |
| **读出区（region）** | 12×6 网格中的一格，是"一个传感器通道"的抽象 |
| **k** | 选中的读出区个数 |
| **nomopt** | 数据优化的标称最优选点（本项目的核心算法产出） |
| **严格嵌套 OOF** | 外层 5 折受试者隔离；内层 4 组（`r69_lib.inner_groups`）选点，选点绝不看测试折 |
| **设计侧 / 评估侧** | 设计侧 = 内层模型（选点用）；评估侧 = `JAPI3_rep_m_f*.pt`（报告数字用） |
| **四类扰动** | `shift`（共模）/ `sshift`（子集同向）/ `mshift`（逐区独立、净零）/ `dropm`（子集脱落） |
| **partial / fail** | 部分移动 / 模拟缺测（读数缺失）的误差增量（%） |
| **se_re / MDD_re** | 折作随机效应的标准误 / 最小可检测差（含 m 重比较校正） |
| **零信息地板** | 常数均值姿态的误差（27.15 px），任何"鲁棒性"数字都要先跟它比 |
| **ECR / DiffRob / plainrob / rob6 / rob12** | 已退役的鲁棒重排方法族 |

---

## 8. 已知陷阱（踩过，别再踩）

1. **14.92 vs 15.36** —— 前者是每折最优布局，后者是 34 候选池平均。与交叉解码器比较只能用后者。
2. **`ALG71F` 的 m 是 12**（4 方法 × 3 轴），不是 5。R71 用错导致 1 条假显著，已撤回。
3. **成本 6,174 是实际前向**，6,220 是"条件数 ×2"的混合口径，未扣 204 次缓存命中。
4. **`dropm` 只改掩码不改压力场** —— 所以"脱落"的信息结构不是物理脱落（缺口 U2）。
5. **线性解码器只比零信息好 6%** —— 拿它做"机制否证"是有效的（方向性），
   但不要用它论证"JAPI 的精度可以被简单模型复现"。
6. **损伤排序不跨解码器迁移**（半移 ρ=−0.26~−0.37）—— 不要跨模型比较"哪个布局更脆"。
7. **目录大小写**：主线用小写 `_data_staging`，早期 `p_b/` 用大写 `_DATA_STAGING`。
   Linux 上需 `ln -s _data_staging _DATA_STAGING`。
8. **`XDEC72_*.json` 各 31 MB** —— 不要整文件 `cat`，用 `json.load` 取键。
9. **`_evidence/` 有 336 个脚本**，多数是历史探索。只跑 `RUNBOOK.sh` 里列的，别乱跑（会烧算力）。
10. **`_release/ASSET_MANIFEST.json` 的 sha256 会随文档编辑失效** —— 改了 `.md` 就要重跑
    现行交付清单对应条目及仓库清单（见 R75 入口），否则校验会失败。
11. **不要在 `theory/` 里直接跑包内脚本**：`t0*.py` / `r21_*.py` 会**覆盖同目录的 `*_EVIDENCE.json`**。
    要复现请整目录复制到独立工作副本。
12. **理论包内字节不可编辑**：改一个字节 `SHA256SUMS.txt` 就失效。修订请**新增文件**并在
    `theory/README.md` 记录差异。
13. **包里的 `file_id` 是 Library 定位符，不是路径**；仓库内一律用相对路径 + sha256。
14. **`ARCHIVE_INDEX.md` 里标"已作废"的文件不要引用**（尤其 `G4_PROTOCOL_REVIEW_v1.3/v1.4`、
    `PROTOCOL_CONFIRMATION_REQUEST_v1.4/v1.5`）。
15. **14 通道的旧名字全是错的，但数组是对的**。`r55_data.JOINT_NAMES` / `r61/r62/r63` 的 `JN`
    把 ch0 叫 `Head`、ch13 叫 `?`；官方是 ch0 `R_Ankle`、ch13 `Head`。
    **不要"顺手改代码里的名字"**——`ORDER`/`PARENT` 用它做索引，改名不重训只会制造第二处不一致；
    也不要因为名字错就否定逐关节数值。正确动作：引用时查 `R75_ERRATA.md` §2 换名。
16. **`ORDER`/`PARENT` 不是骨链**（13 条边只有 7 条解剖相邻）。看到"运动链先验提升远端"一类句子，
    一律按"带逐关节链式传递"改写；`nochain` 差异 −1.46% 在种子 sd 内。
17. **npz 哈希不同 ≠ 数据不同**（R74 实测 `21eb6963…` vs `f1d97088…`，数组逐元素一致）。
    反过来，哈希相同也**不能**证明内容对。两种机制（原归档 M-A / 重建 M-B）见 `R75_ERRATA.md` §7；
    **没有对照数组时就写"未验证"，不要降级成"通过"**。

---

## 9. 交付缺口（已知，不要假装不存在）

| 编号 | 缺口 | 后果 |
|---|---|---|
| ~~D1~~ | ~~缓存构建脚本不在仓库~~ | **R74 已关闭**：`_data_staging/tools/r32_slp_cache.py` 入仓；重建后 7 数组逐元素一致（npz 哈希会因压缩版本不同而不同，属正常） |
| **D2** | 只有 SLP 一个数据集 | 无外部效度 |
| **D3** | 无强交叉解码器（岭只比零信息好 6%） | X1/X2 的最终裁决未完成 |
| ~~D4~~ | ~~`theory/` 为空~~ | **R74 已关闭**：T05-C 已合入，27/27 哈希通过 |
| **D5** | 27 份轮次报告是中文、未统一格式 | 机器解析困难，需人工读 |
| **T1** | C3.1 的 `J_loss`/`J_output` 未在真实 JAPI 闭环 | 输出分解只是代数恒等式，不能说"哪项主导" |
| **T2** | C3.3 锐界未在真实数据验证形状约束 | 不能当"未知扰动风险保证" |
| **T3** | 参考文献只到摘要级 | 不能宣称数学首创 |
| **N1–N4** | R75 挂起的四项未做：正确骨链重训、真远端专项重训、R60 硬上限按官方分组重算、左右手性核证 | 逐关节机制与"远端瓶颈"仍属未验证；见 `R75_ERRATA.md` §6.4 |

---

## 10. 你可以 / 不可以做什么

**可以**

- 复核任何数字（按 §5 检索，指出不一致 —— 这是最有价值的贡献）
- 补第二数据集、训强交叉解码器（新分支，不改主线）
- 补 `theory/` 的 T1–T3 缺口（C3.1 输出缓存闭环、C3.3 形状约束实证、全文优先权核证）
- 用 `FIGDATA72.json` 重画图、改写论文骨架
- 修文档错误（更新现行两份清单，不覆盖原始数据）

**不可以**

- 改 `p_b/`、改 `_release/` 里的协议性文件、改已冻结权重
- 重训 JAPI、重启鲁棒重排、把退役方法包装成新贡献
- 上传数据、上传 `_gpu/`、`_runs*/`、`_vendor/`
- 在没有 `_evidence` 支撑的情况下写"我们发现…"

---

## 11. 出问题找哪里

| 症状 | 先看 |
|---|---|
| 校验失败 | `ASSET_MANIFEST.md` §8「已知不完整处」 |
| 数字对不上 | `VERIFIED_DATA_MASTER.md` 的口径注脚（每张表下面都有） |
| 不知道该不该信 | `LIMITATIONS_AND_FAILURES.md` §2 的分档判据 |
| 想改代码 | `HANDOFF.md` §11.4 的规则 31–33 |
| 历史决策 | `p_b/DECISIONS.json` 的 `r72` 段；`STATE.md` 的 R72/R74 段 |
| 理论口径冲突 | `theory/THEORY_HANDOFF.md`（后出，覆盖 `THEORY_CLAIMS.md` 早期的保守表述） |

---

**最后一条**：这个项目最有价值的东西不是 14.92 px，而是**它自己推翻了自己的两条机制主张**，
并且把推翻过程完整留在了仓库里（`XDEC72_*.json` → `XDECANA72.json` → `LIMITATIONS_AND_FAILURES.md` §2）。
引用时请保留这条链路。
