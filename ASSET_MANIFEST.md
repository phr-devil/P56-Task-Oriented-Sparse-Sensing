# ASSET MANIFEST

**版本**：R77-A（研发分支 `r77-a-fix`，基于 `v1.2-r76-delivery` = `2c7d99f6`）· 主副线合并交付（主线 R72 + 理论 T05-C）+ R75 标签勘误 + R76 入口/证据补齐 + R77-A 修复与统一接口
**机器可读版**：`_release/ASSET_MANIFEST.json`（逐文件 sha256）。**本文是人读版，冲突时以 JSON 为准。**
**校验命令**：见 §7；三段校验（清单完整性 / 划分可重建 / 结论可重算）全部可离线跑。

---

## 0. 交付面总览

| 类别 | 数量 | 体积 | 位置 |
|---|---|---|---|
| 代码 | **41** 个 `.py`（30 主线 + 2 勘误校验 + 6 依赖 + 1 校验工具 + 1 数据预处理 + 1 打包） | 0.42 MB | `_evidence/r*.py`、`tools/`、`_data_staging/tools/` |
| 门禁测试 | **7** 个 `.py`（**155** 项：120 原有 + 13 语义 + 22 方法） | 0.06 MB | `p_b/tests/` |
| 冻结协议 | 1 个（SEALED） | 21.9 KB | `p_b/protocol.py` |
| 数据产物 | **60** 个 `.json` | **174.8 MB** | `_evidence/r62_out/` |
| 理论包（T05-C） | **29** 个（27 包内 + 1 包清单 + 1 仓库入口） | 0.51 MB | `theory/` |
| 模型权重 | **30** 个 `.pt` | **113.6 MB** | `_evidence/r62_out/`（另见 `MODEL_INDEX.json`） |
| 交付文档 | **10** 份（含 `PAPER_GUIDE` / `FIGURE_GUIDE` / `R77_FIXES`） | 191 KB | `<ROOT>/*.md` |
| 仓库入口文档 | **4** 份 + 3 个目录说明 | 67 KB | `README.md`、`AGENTS.md`、`ARCHIVE_INDEX.md`、`COAUTHOR_GUIDE.md`、`theory/README.md`、`_data_staging/{README,tools/README}.md` |
| 台账 | 3 份 | 389 KB | `HANDOFF.md`/`KNOWLEDGE.md`/`STATE.md` |
| 轮次报告 | **27** 份（R21–R72） | 0.61 MB | `_evidence/R*_RESULTS_*.md` |
| 机器可读交付 | **9** 个（新增 `PAPER_TABLE77.json`） | 0.25 MB | `_release/` |
| **合计（清单内）** | **184** 条（183 个唯一文件） | **177.0 MB**（+30 权重 113.6 ⇒ 交付全量 **290.6 MB**） | 41 + 7 + 89 + 20 + 27 |

> **不复制大文件**：只登记路径 + sha256。任何拿到本仓库的人可以验证"我手里的文件就是当初产生这些数字的文件"。

---

## 1. `_release/` 九个文件

| 文件 | 大小 | sha256（前 24 位） | 内容 |
|---|---|---|---|
| `ENV.json` | 687 B | 每次变\* | python 3.13.14 / numpy 2.5.4 / torch 2.15.0+cpu / 线程纪律 / 平台 |
| `MODEL_INDEX.json` | 9.0 KB | 稳定 `44966b1279c4e020…` | **30 个权重**的路径、角色、折号、参数、sha256 |
| `DATA_SPLITS.json` | 5.9 KB | 稳定 `7079bf7b0afbc22c…` | 受试者→折完整划分、各折帧数、数据 sha256 |
| `FIGDATA72.json` | 61.3 KB | 稳定 `196c002fe27cddda…` | **F1–F9 十张图**的数据（可直接画） |
| `ASSET_MANIFEST.json` | 21.1 KB | 每次变\* | 逐文件 sha256 总清单（**权威**） |
| `RUNBOOK.sh` | 1.5 KB | 稳定 `20790f8153c4c59d…` | 最短复现路径（bash） |
| `R75_FIXED.json` | 7.4 KB | 稳定 `e732b5d7f006cff5…` | **R75 修订前后一致性**：30 权重哈希 + 固定样本逐帧误差哈希 |
| `REPO_MANIFEST.json` | 115.8 KB | 每次变\* | 仓库面逐文件清单（`tools/build_manifest.py` 生成） |
| `PAPER_TABLE77.json` | 7.0 KB | 稳定 | **R77-A：论文数字唯一源**（14 条，带统计总体/样本范围/配置/CI/边界）；与旧 JSON 冲突时以此为准 |

\* `ENV.json` 与 `ASSET_MANIFEST.json` 内含 `generated` 时间戳，**每跑一次 `r72_pack.py` 就变**。
校验它们请用**文件内的 `generated` 时间戳**，不要去比对上一版的哈希。其余五个文件是确定性的（`R75_FIXED.json` 与 `REPO_MANIFEST.json` 亦为确定性或仅含时间戳）。

---

## 2. 模型权重（30 个）

| 类别 | 文件名模式 | 数量 | 帧数 | 用途 |
|---|---|---|---|---|
| 主线 | `JAPI3_m_f{F}s0.pt` | 5 | 全折训练帧 | 主表（FINAL67 / KSTAR66） |
| 评估侧 | `JAPI3_rep_m_f{F}.pt` | 5 | 2,000 | R70–R72 全部评估读数 |
| 内层严格嵌套 | `JAPI3_sn_f{F}i{j}.pt` | 20 | 400/组 | 设计侧选点（5 折 × 4 组） |

- 参数 **926,889**（JAPI-V3-I，`ionly` + refine 0）
- 合计 **113,621,630 B**（约 3.79 MB/个）
- 首个文件示例：`_evidence/r62_out/JAPI3_m_f0s0.pt` sha256 前缀 `92a415f114400fb7`
- **R71/R72 零训练**：本轮未新增任何权重

**不属于交付集**：`_evidence/r62_out/` 下另有 **93 个消融权重**（`ablate` ≠ none），只在复现消融时用，不登记进 `MODEL_INDEX.json`。

---

## 3. 代码（41 个）

| 组 | 文件 | 用途 |
|---|---|---|
| 主线训练/评估 | `r63_japi3.py`、`r63_audit.py`、`r63_flip.py`、`r63_layout.py` | JAPI-V3-I 定义、消融、链门控、布局 |
| OOF 与选点 | `r65_oof.py`、`r66_oof2.py`、`r67_sel.py`、`r67_final.py` | 嵌套 OOF、贪心选点、权威数字 |
| 可靠性/扰动（R68–R71） | `r68_lib.py`、`r68_pool.py`、`r68_valid.py`、`r69_eval.py`、`r70_lib.py`、`r70_sig.py`、`r71_lib.py`、`r71_final.py`、`r71_pert.py`、`r71_fail.py`、`r71_alg.py`、`r71_alg4.py`、`r71_stat.py`、`r71_pert_ana.py`、`r71_design.py`、`r71_ledger.py` | 四类原语、真实失效、同成本竞争、统计判定、设计工具、成本台账 |
| **R72 新增** | `r72_xdec.py`、`r72_xdec_ana.py`、`r72_audit.py`、`r72_restat.py`、`r72_pack.py` | 交叉解码器、针对性终审、m 口径纠正、资产打包 |
| **R77-A 新增** | `r77_semantics.py`（**语义唯一源**）、`r77_topo_check.py`、`r77_prep.py`、`r77_measure.py`、`r77_contract.py`、`r77_stats.py`、`r77_recheck.py`、`r77_c3.py`、`r77_models.py`、`r77_bench.py` | 14 官方名 + 三模式拓扑、Legacy 逐位等价、折内预处理、5 算子 3 口径、9 条件扰动契约、统一统计、R60 复算 + 论文总表、C3 分解、多解码器接口、小规模真实前向 |

**依赖闭包（6 个，R73 补齐）**：`r55_data.py`、`r55_models.py`、`r55_sparse.py`、`r56_lib.py`、`r65_layout.py`、`r69_lib.py`。
R72 定稿时只登记 30 个脚本，缺这 6 个就无法 `import`。现由 `r72_pack.py::_py_deps()` 按 import 图**自动**补齐（不再靠手工名单）。
复核方式：`python tools/verify_release.py`（会打印清单覆盖数），或见 `AGENTS.md` §9 的闭包检查片段。期望结果 `missing deps: none`。

---

## 4. 数据产物（60 个）

| 文件 | 内容 | 生成脚本 |
|---|---|---|
| `E69_f{0..4}.json` ×5 | 候选池 + 两端标称/共模 | `r69_eval.py` |
| `FIN71_f{0..4}.json` ×5 | DiffRob 终验 13 条件 | `r71_final.py` |
| `PERT71_f{0..4}.json` ×5 | 四类扰动 16 布局 | `r71_pert.py` |
| `FAIL71_f{0..4}.json` ×5 | 真实失效 3 条件 | `r71_fail.py` |
| `ALG71.json` | 9 方法 × 5 轴同成本竞争 | `r71_alg.py` |
| `ALG71F.json` | 失效轴竞争 | `r71_alg4.py` |
| `STAT71.json` | 平行性/敏感性/MDD-TOST/迁移/可改善空间 | `r71_stat.py` |
| `PERTANA71.json` | 四类扰动分解与排序一致性 | `r71_pert_ana.py` |
| `DESIGN71.json` | 逆向设计工具定稿表 | `r71_design.py` |
| `RESTAT72.json` | m 口径纠正后的显著性 | `r72_restat.py` |
| `AUDIT72.json` | **126 项**针对性终审 | `r72_audit.py` |
| `XDEC72_mean.json` | 交叉解码器（区均值） | `r72_xdec.py` |
| `XDEC72_rich.json` | 交叉解码器（均值/最大/标准差） | 同上 |
| `XDEC72_mean_aug2.json` | + 训练期随机丢槽增广 | 同上 |
| `XDEC72_mean_aug2_mask.json` | + 每槽读数指示位 | 同上 |
| `XDEC72_pool.json` | 区内 4×2 分块池化 | 同上 |
| `XDECANA72.json` | 交叉解码器分析（§A–§F，**冻结**，pp 分母为旧口径） | `r72_xdec_ana.py` |
| `XDECANA77.json` | 交叉解码器分析（**R77-A**：pp 分母修正，`pair_*_pp` + `pair_*_relpct` 分名） | 同上（`R77_XDEC_OUT` 指向它） |
| `THEORY68.json` | MDD/TOST/δ 恒等式 | `r68_*.py` |
| `KSTAR66.json` | k\*(ε) 经验表 | `r66_*` |
| `FINAL67.json` | R67 唯一权威数字源 | `r67_final.py` |

**R76 恢复的 10 个原始证据**（此前本地存在但被 `.gitignore` 挡住，R74/R75 的清单因此把它们登记为"缺失"）：

| 文件 | 内容 | 生成脚本 |
|---|---|---|
| `MECH66.json` | 机制诊断：方差 / epoch / 饱和 / 交互 / 跨估计器相关 | `r66_mech.py` |
| `MEAS67.json` | 测量噪声强度扫描（σ / 位移 / 逐折） | `r67_meas.py` |
| `ADD69.json` | 可加性 A/B/C 分解与 up/dn 方向 | `r69_add.py` |
| `REG69_f{0..4}.json` ×5 | 逐折区域→关节亲和与参考集 | `r69_regions.py` |
| `REP69.json` | 重复性：τ / λ / k 与噪声地板 | `r69_rep.py` |
| `CTXANA70.json` | 上下文分析：次可加曲线、单区统计、残差（**F8 的机器源**） | `r70_ctx.py` |

**R77-A 新增的 9 个产物**（合计 ~**450 KB**，全部零训练、可由 `REPRODUCIBILITY.md` §6.1 重跑）：

| 文件 | 内容 | 生成脚本 |
|---|---|---|
| `R77SEM.json` | 14 官方名 + 13 边解剖树 + 三模式 + 边分类（5/2/1/5） | `r77_semantics.py` |
| `R77TOPO.json` | Legacy 前向逐位等价（max\|Δ\|=0.0）+ 独立模式不变性 | `r77_topo_check.py` |
| `R77PREP.json` | 折内预处理 + P1–P8 泄漏审计 | `r77_prep.py` |
| `R77MEAS.json` | 5 算子 × 3 口径成本表 + 不可回读测试 | `r77_measure.py` |
| `R77CONTRACT.json` | 9 扰动条件 + 状态分离 + 信息隔离 | `r77_contract.py` |
| `R77RECHECK.json` | R60 硬上限复算、逐关节份额、A1–A9 影响面 | `r77_recheck.py` |
| `R77C3.json` | C3 代数分解 + 单调/次模/离散凹诊断 | `r77_c3.py` |
| `R77BENCH.json` | 多粒度 × 多解码器小规模真实前向（8 组） | `r77_bench.py` |
| `R77C3_PRED.json/.npz` | C3 用真实预测输出（名义/单区/联合/布局标识） | `r77_c3.py` |

**最大三个**：`XDEC72_pool.json` / `XDEC72_rich.json` / `XDEC72_mean_aug2_mask.json`，各 **31.8 MB**。
若要减体积，删掉三个 `XDEC72_*` 大文件不影响任何**已发布数字**（它们只被 `r72_xdec_ana.py` 读）。

---

## 5. 数据与权重的关系图

```
slp_cache.npz (30,194,068 B, sha256 f1d9708870ee…)
   │  folds(5, seed=0)  ← 受试者置换后 perm[F::5]
   ├─ 测试折（21/21/20/20/20 人，2,835 帧） ── 前 2000 帧 ──> JAPI3_rep_m_f{F}.pt ──> 评估侧全部读数
   └─ 训练折（81/81/82/82/82 人） ── inner_groups(4 组) ──> JAPI3_sn_f{F}i{j}.pt ──> 设计侧选点
                                        └─ 全训练折 ──> JAPI3_m_f{F}s0.pt ──> 主表 FINAL67/KSTAR66
```

**关键约束**：设计侧与评估侧的受试者**不交叠**（内层留出 ⊆ 训练折）；帧索引亦不交叠。`AUDIT72.json` F 组逐折验证。

---

## 6. 版本与时间线

| 版本 | 日期 | 净增量 | 报告 |
|---|---|---|---|
| R63 | 2026-11-30 | JAPI-V3-I 定稿，架构冻结 | `R63_RESULTS` |
| R66 | 2026-12-01 | k\*(ε)、1/k 律、内层嵌套代价 | `R66_RESULTS` |
| R67 | 2026-12-01 | **唯一权威数字源** `FINAL67.json` | `R67_RESULTS` |
| R68 | 2026-12-01 | MDD/TOST 口径、ECR 尝试 | `R68_RESULTS` |
| R69 | 2026-12-02 | 候选池 + 两端标称 | `R69_RESULTS` |
| R70 | 2026-12-02 | 四类扰动、两轴假设 | `R70_RESULTS` |
| R71 | 2026-12-02 | **否证 DiffRob**、四类原语、同成本竞争 | `R71_RESULTS` |
| **R72** | **2026-12-03** | **交叉解码器否证 X1/X2、126 项终审、m 口径撤销 1 条、六份交付文档、`_release/`** | `R72_RESULTS_2026-12-03.md` |
| R75 | 2026-12-05 | 14 通道官方名序勘误（`R75_ERRATA`、`R75MAP`、`R75_FIXED`）；不改任何预测 | `R75_ERRATA.md` |
| R76 | 2026-12-06 | 勘误合并、10 个既有证据入仓、`PAPER_GUIDE`/`FIGURE_GUIDE`/`manifest` 成为接收入口 | `STATE.md` §R76 |
| **R77-A** | 研发分支 | **科学正确性修复**：语义单一源 + 三模式拓扑、折内预处理、5 算子 3 口径测量、9 条件扰动契约、pp 分母修正、C3 分解、统一统计、`PAPER_TABLE77`。**不改任何冻结数字，不训练** | `R77_FIXES.md`、`STATE.md` §R77-A |

**冻结标记**：
- `p_b/protocol.py` sha256 = `14678defeb9290586495c8b997f14a580ff235250de347860a9c046d99deb3c2`（**SEALED，不得修改**）
- `p_b/tests` **155 passed**（120 冻结 + 13 语义 + 22 方法；R77-A 只**新增**测试文件，未改原有 120 项）
- `p_b/CODE_VERSION.json[revision]` = `R72`（**R77-A 不改该字段**——科学版本仍是 R72）

---

## 7. 校验（三段）

### 段 1｜清单完整性

```bash
cd <ROOT>
python - <<'PY'
import json, hashlib
m = json.load(open('_release/ASSET_MANIFEST.json', encoding='utf-8'))
bad = n = 0
for g in ('code','tests','artifacts','docs','reports'):
    for f in m[g]:
        n += 1
        h = hashlib.sha256(open(f['path'],'rb').read()).hexdigest()
        if h != f['sha256']:
            print('MISMATCH', f['path']); bad += 1
print('checked', n, 'bad', bad)
PY
```

期望：`checked 171 bad 0`（**40** + 5 + **80** + **19** + **27**），另外 `theory 27/27`。

### 段 2｜划分可重建

```bash
python - <<'PY'
import json
d = json.load(open('_release/DATA_SPLITS.json', encoding='utf-8'))
allsub = [s for f in d['folds'].values() for s in f['test_subjects']]
print('slots', len(allsub), 'unique', len(set(allsub)))
PY
```

期望：`slots 102 unique 102`。

### 段 3｜结论可重算

```bash
cd _evidence && python -u r72_audit.py     # 126 项逐条重算
```

期望：`126 / 0 失败`。

---

## 8. 已知不完整处（如实登记）

| # | 项 | 影响 | 处置 |
|---|---|---|---|
| 1 | ~~只登记 30 个主代码，缺 6 个依赖模块~~ | ~~裸机复现无法 import~~ | **R73 已修**：`r72_pack.py` 按 import 图自动补闭包，现 37 个，`missing deps: none` |
| 2 | 93 个消融权重未登记 | 只能复现主结论，不能复现消融表 | 有意为之（体积） |
| 3 | 原始 SLP 数据不在仓库 | 需自行按许可获取 | 见 `REPRODUCIBILITY` §3 |
| 4 | `R72_RESULTS_2026-12-03.md` 与本文的生成/打包有先后依赖 | `reports`/`docs` 段会短暂过期 | 已解决：最后一次打包在两者写完之后运行（`reports`=27、`docs`=20） |
| 5 | 六份 `.md` 与 `README`/`AGENTS` 在打包时刚写完 | `docs` 段的 sha256 会随最后一次编辑变化 | 最终交付前必须**重跑 pack** |
| 6 | `_release/REPO_MANIFEST.json` 不登记自己 | 无法用清单校验清单自身 | 有意为之（自引用会让 sha256 永远对不上）；用 `git ls-files` 与文件内 `generated` 交叉验证 |
| 7 | R77-A 的 9 个产物**没有历史对照数组**可全量核验 | "产物是这次跑出来的"不等于"数值全对" | 每个脚本都在 `REPRODUCIBILITY.md` §6.1 可零训练重跑，且 `R77TOPO.json` 的 max\|Δ\|=0.0 是**逐位**可比项；其余为单次运行值，如实标注未做多次重复 |
| 8 | `anatomical` / `independent` 无权重、`r77-prep-v1` 无重训模型 | 相关接口只有结构测试，没有性能数字 | 明确挂到 R77-B；本清单不登记任何假设性产物 |

> **交付前最后一步永远是**：`cd _evidence && python -u r72_pack.py && cd .. && python tools/build_manifest.py`，
> 然后跑 §7 段 1 校验（或直接 `python tools/verify_release.py`）。

---

## 9. 仓库面（R73 · GitHub 交付）

前面 §0–§8 描述的是**交付面**（人工核定的有效资产，**R77-A 为 184 条 / 183 个唯一文件**，其中含理论包 29 个）。
本节描述**仓库面**——`git ls-files` 实际收录的每一个文件，由 `tools/build_manifest.py` 机器生成，
逐项 sha256 写在 `_release/REPO_MANIFEST.json`。

| 项 | 值 |
|---|---|
| 受版本控制文件 | **597** 个（清单 596 + 清单自身） |
| 总体积 | **303.5 MB** |
| 分层 | **frozen 170**（交付面唯一文件）/ **history 422**（历史证据）/ **support 4**（LICENSE、requirements、.gitignore、.gitattributes） |
| 最大单文件 | 31.8 MB（`XDEC72_{mean,rich,pool,mean_aug2,mean_aug2_mask}.json`） |
| 单文件上限 | 远低于 GitHub 100 MB 硬限，**不需要 Git LFS** |

### 9.1 仓库 = 交付面 + 历史证据

| 组成 | 文件数 | 说明 |
|---|---|---|
| 交付面（§0 的 184 条） | 183 唯一 | 与 `ASSET_MANIFEST.json` 完全一致（`theory/README.md` 在 docs/artifacts 各登记一次） |
| 历史证据（history 层） | **422** | 其余 `_evidence/*.py`、R65–R70 命名证据、根目录早期文档；**保留作阴性证据**，不升级为交付面 |
| 仓库支撑（support 层） | **4** | `LICENSE`（MIT）、`requirements.txt`、`.gitignore`、`.gitattributes` |
| **合计** | **596** | 与 `git ls-files` 和 `REPO_MANIFEST.json` 一致 |

**为什么把 336 个脚本全传**：退役方法与失败轮次是**可引用的证据**（`LIMITATIONS_AND_FAILURES.md` §4）。
删掉它们，读者无法核验"这条真的试过并且失败了"。代价只有 3.5 MB。

### 9.2 明确**没有**进仓库的东西

| 路径 | 体积 | 原因 |
|---|---|---|
| `_data_staging/` | 1.3 GB | 第三方数据，许可只覆盖非商业科研；只留 `README.md` |
| `_gpu/` | 4.8 GB | 本地 venv（含 CUDA DLL），与复现无关；项目本身不需要 GPU |
| `_evidence/r55_out/`、`r56_out/`、`r61_out/` | 3.2 GB | 早期训练仓库 |
| `_evidence/r62_out/` 的其余 93 个 `.pt` + 404 个 `.json` | ≈ 1.4 GB | 消融权重与中间件，只保留 30 权重 + 36 产物 |
| `_runs/`、`_runs_R60/`、`_vendor/` | 383 MB | 训练临时目录与第三方源码镜像 |
| `_evidence/*.log`、`*.txt` | 6.1 MB | 运行日志（含本机路径），信息已在轮次报告中 |
| `.workbuddy/` | — | 本地工具状态 |

### 9.3 与 R73 清单的差异（R74 改动）

| 项 | R73 | R74 | 原因 |
|---|---|---|---|
| `artifacts` | 36 | **65** | 理论包 T05-C 的 29 个文件入清单 |
| `code` | 37 | **38** | 新增 `_data_staging/tools/r32_slp_cache.py`（恢复的数据预处理脚本） |
| `docs` | 13 | **16** | 新增 `ARCHIVE_INDEX.md`、`COAUTHOR_GUIDE.md`、`_data_staging/tools/README.md` |
| 清单总数 | 118 | **151** | — |
| 仓库面 | 506 | **539** | 同上 + CI 工作流 |
| `_data_staging/README.md` §3.1 | dtype 写 int32 | `sid` int16，`cov`/`frm`/`site`/`V` uint8（实测） | 与重建产物一致 |

除上述各项，**没有改动任何数字、协议、权重、产物或理论包字节**。

### 9.4 与 R74 清单的差异（R75 勘误）

| 项 | R74 | R75 | 原因 |
|---|---|---|---|
| `code` | 38 | **40** | 新增 `r75_errata.py`（溯源/映射）与 `r75_fixed.py`（修订前后一致性） |
| `artifacts` | 65 | **70** | 新增 `R75MAP.json` + 被它引用的 4 个逐关节/逐区域产物（`JOINT67` / `VALUE65_f0` / `REGION67` / `THEORY_V3`），合计 185 KB |
| `docs` | 16 | **17** | 新增 `R75_ERRATA.md` |
| 清单总数 | 151 | **159** | — |
| 仓库面 | 539 | **548** | 同上 9 个新文件 |
| `_release/` | 7 | **8** | 新增 `R75_FIXED.json` |

**R75 只增不改数**：新增的 4 个产物是**既有**本地 JSON 的原样入仓（未重算），
`R75MAP.json` / `R75_FIXED.json` 是本轮新跑的两个只读脚本的输出。
**没有改动任何权重、协议、冻结产物、理论包字节或缓存。**

### 9.5 与 R75 清单的差异（R76 交付整合）

| 项 | R75 | R76 | 原因 |
|---|---|---|---|
| `artifacts` | 70 | **80** | 恢复 10 个**既有**本地原始证据（`MECH66` / `MEAS67` / `ADD69` / `REG69_f0..f4` / `REP69` / `CTXANA70`，共 282 KB）。它们一直被 `.gitignore` 的 `_evidence/r62_out/*` 挡住，因此 R74/R75 的 `known_gaps` 把它们误登记为"缺失"；本轮只加白名单 + 登记，**未重算任何数值** |
| `docs` / `code` | 17 / 40 | 17 / 40 | 未变；`r72_pack.py` 只新增了 `ART` 条目 |
| 清单总数 | 159 | **171** | R76 补入 10 个既有证据（169），再登记 `PAPER_GUIDE` / `FIGURE_GUIDE`（171 条 / 170 唯一） |
| 仓库面 | 548 | **596** | 上述 10 个交付面证据 + 34 个 history 层证据 + R75 勘误合并文件 + 本轮文档修订 |
| 图表面板 | 15 面板 / 45 文件 | **17 面板 / 51 文件** | 新增 `TC1_equal_nominal`、`TC2_context_reversal` 两个**合成构造**示意图（C1/C2 反例），数据取自已在仓的 `theory/56_sub_T02/T02_EVIDENCE.json` 与 `theory/56_sub_T03_increment/T03_INCREMENT_EVIDENCE.json` |

**R76 仍然只增不改数**：新增的 10 个 JSON 是既有本地原件（R66–R70 生成，未重算未编辑）；
`F8` 的 `measured_D`（2.22/3.14/5.07/6.41）与 `CTXANA70.json[curve]`（2.217/3.143/5.067/6.409）逐值一致，
可据此把 F8 从"报告级转述"上溯到机器源。
**没有改动任何权重、协议、冻结产物、理论包字节或缓存；`p_b/protocol.py` sha256 未变。**

**另有 34 个 R65–R70 历史证据**（`ALG3` / `ALG70` / `ANA68` / `AUDIT69` / `AUDIT70` / `CALIB_f0` /
`CMP69` / `CTRL66` / `DENSANA70` / `DESIGN67..69` / `FUSE65` / `IDENT67` / `LAYBOOT66` / `LAYOUT3` /
`MECH69` / `MODEL70` / `OFFICIAL67` / `OOFORD_f{0,2}` / `PROJ_f0` / `PROV67` / `RES67` / `SEL69` /
`SELDIAG67` / `SIG70` / `SNRA70` / `SPACE69` / `STABM67` / `STRICT70` / `THEORY67` / `UNSEEN69` /
`VALID68`，合计约 920 KB）同样在 R76 入仓，用来满足 `KNOWLEDGE.md` / `HANDOFF.md` /
`VERIFIED_DATA_MASTER.md` 里按名引用却取不到文件的条目。它们属于**仓库 history 层**
（`_release/REPO_MANIFEST.json` 的 `history` 层），**不列入交付面**（本文 §0–§8 与 `ASSET_MANIFEST.json`
仍为 171）；引用时按原报告的探索性/历史口径，不当成交付资产。
注意 `OOFORD` 只有 f0/f2 两份，f1/f3/f4 本地不存在——需要时按 `r67_oof2.py` 重跑。

---

**本文件最后更新**：2026-12-06（R76 交付整合）· 数字以 `_release/ASSET_MANIFEST.json` 与 `_release/REPO_MANIFEST.json` 为准

### 9.6 与 R76 清单的差异（R77-A 修复分支）

| 项 | R76 | R77-A | 原因 |
|---|---|---|---|
| `artifacts` | 80 | **89** | 新增 9 个 R77 产物（`XDECANA77` / `R77SEM` / `R77TOPO` / `R77PREP` / `R77MEAS` / `R77CONTRACT` / `R77RECHECK` / `R77C3` / `R77BENCH`），合计约 450 KB，全部零训练可重跑 |
| `code` | 40 | **41** | 10 个新脚本在 `_evidence/`（`_evidence/*.py` 已在白名单内），另 `r72_pack.py` 自身计入 |
| `tests` | 5（120 项） | **7（155 项）** | 新增 `test_r77_semantics.py`（13 项）与 `test_r77_methods.py`（22 项）；原 120 项**一字未改** |
| `docs` | 19 | **20** | 新增 `R77_FIXES.md` |
| 清单总数 | 171 | **184** | 89 + 41 + 7 + 20 + 27 |
| `_release/` | 8 个 | **9 个** | 新增 `PAPER_TABLE77.json`（论文数字唯一源，14 条） |
| 图表面板 | 17 面板 / 51 文件 | 17 面板 / 51 文件 | 面板数不变。`FIGDATA72.json` **内容**变了：F7 段改读 `XDECANA77.json`，15 个格子里 `pair_*_pp` 换成真百分点，并新增 `pair_*_relpct` 保存旧口径。逐项核对：新的 `pair_*_relpct` 与旧的 `pair_*_pp` **逐位相同**（如 −12.835838587720836），直接证明旧字段是相对变化。其余面板数据未变 |

**R77-A 只增不改数**：9 个新产物全部由新脚本生成，**没有重算并覆盖**任何冻结 JSON；
`XDECANA72.json` 保持原样（新口径写到 `XDECANA77.json`）。权重、`p_b/protocol.py`、理论包字节、
原缓存均未改动。

---

## R77-C/D 资产增补（R77-D 修正后，`main` 已合并，标签 `v1.3-r77-delivery`）

本节由 R77-D 重写，**取代 R77-C 同名小节**。**权威结果总表 `PAPER_RESULTS_MASTER.md`。**

### 新增证据（`_evidence/r62_out/`）

| 文件 | 内容 | 备注 |
|---|---|---|
| `R77C_JOINT.json` | 七方法 × B=12/24 联合优化 | 未变 |
| `R77C_TRANSFER.json` | 单区价值 / 贪心 / 联合搜索三口径 + 迁移矩阵 | 未变 |
| `R77C_STATS_V2.json` | 双族 Holm + 四象限判定 + 配对差方差分解 | **新增**（取代 `R77C_STATS.json` 的口径） |
| `R77C_IACS_V2.json` | 约束真正进入搜索后的鲁棒优化（6 方法） | **新增**（`R77C_IACS.json` 保留为历史证据，其 57–63%/90% 作废） |
| `R77C_BEDPRESS_V2.json` | 尺度只由设计训练主体拟合的外部验证 + 主体级配对 | **新增**（`R77C_BEDPRESS.json` 保留） |
| `R77C_MLP_POS.json` | 位置通道三变体诊断 | **新增** |
| `R77C_SHARED_POS.json` / `R77C_SHARED_CONV.json` | SetDecoder vs specialist / 收敛诊断 | 未变 |

### 新增代码（`_evidence/`）

`r77c_common.py`、`r77c_fast.py`、`r77c_pert.py`、`r77c_shared.py`、`r77c_shared_run.py`、
`r77c_joint.py`、`r77c_iacs.py`（R77-D 重写）、`r77c_transfer.py`、`r77c_stats.py`（R77-D 重写）、
`r77c_bedpress.py`（R77-D 重写）、`r77c_mlp_pos.py`（新增）、`r77c_fig.py`（R77-D 重写）。

### 新增发布资产（`_release/`）

| 资产 | 内容 |
|---|---|
| `FIGDATA77C.json` | v2，7 个面板 + 每个面板的 `meta`（目的/来源/字段/单位/误差棒/样本/主张边界） |
| `fig77c/C1–C7.png` | 7 个面板 |
| `fig77c/tables/T1–T9.{csv,tsv}` | 9 组 Origin 可读表格（同内容、两种分隔符） |
| `fig77c/tables/README_TABLES.md` | 表格说明与单位纪律 |

### 新增文档

`PAPER_RESULTS_MASTER.md`（最终权威结果总表）、`ERRATA_INDEX.md`（**36 条**勘误索引，
含 E-35/E-36 两条对 R72 时代总括性表述的收窄）、`R77D_RESULTS.md`（本轮修复记录）。

**文档层优先级（R77-D 起）**：`PAPER_RESULTS_MASTER.md` + `ERRATA_INDEX.md`
> `_release/FIGDATA77C.json`（v2）> `_release/PAPER_TABLE77.json` > `VERIFIED_DATA_MASTER.md`
> > 各轮 `_evidence/R*_RESULTS_*.md`（历史，字节未改）> 其他行文表述。

### 测试

`p_b/tests/test_r77c_methods.py` 从 12 项扩到 **21 项**（新增约束执行、四象限判定、
配对差方差分解、BedPress 审计、岭的尺度不变性等不变量）；全套 **180 passed**。

### 引用陷阱（必须遵守）

1. `R77C_IACS.json`（旧）的 57–63% / 90% **作废**，引用鲁棒削减一律用 `R77C_IACS_V2.json`。
2. `R77C_IACS_V2.json` 的 `robust_ls_uncon` 是**无约束对照**（0/5 可行），不可当作候选算法。
3. `R77C_SHARED_POS.json` 的 SetDecoder 是 generalist，**不得**用于"非线性优于线性"的主张。
4. `R77C_TRANSFER.json` 取代 `R77B_GRAN_TRANSFER.json`；后者**作废**。
5. `R77C_BEDPRESS_V2.json` 的误差是**原生质心单位**，不得与 SLP 的 px 相比或相减。
6. `R77C_MLP_POS.json` 的 20 epoch 爆炸值（5.99×10⁴ px）是**短训练数值陷阱**，不是模型能力。
7. **E-35/E-36**：R72 的"鲁棒重排整线已关闭""`nomopt` 全部 Pareto 最优"**只在其 34 候选、固定 12 区协议内成立**，
   不得作为领域级结论；R77-D 的约束内联合搜索在同一指标上给出 41.4%–46.0% 削减。
