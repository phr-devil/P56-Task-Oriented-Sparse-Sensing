# ARCHIVE_INDEX｜历史档案导航

`_archive/history/` 存放**已退出正式交付**的文档：早期路线的协议演进、轮次报告、被取代的规划。
它们**不在现行证据链上**，只用于科研溯源（"当时为什么这么判"）。

**规则**：`_archive/` 只读；不得从那里取数字或引用其结论。
现行结论见 [`VERIFIED_DATA_MASTER.md`](VERIFIED_DATA_MASTER.md)，撤回台账见 [`ERRATA_INDEX.md`](ERRATA_INDEX.md)。

---

## 1. 为什么会有这个目录

项目历史上每个研发轮次都写了自己的报告（R12…R77），导致同一指标出现多个数值、多个"最新入口"。
正式交付要求**一个版本、一套数字**，因此把轮次文档整体下移，根目录只留一套现行文档。
`git log` 与历史标签（`v1.0`–`v1.4`）是第二重溯源，**不依赖这些文件**。

---

## 2. 早期路线（H6A-GLOVE，725 sensel 触觉阵列）

| 文件组 | 内容 |
|---|---|
| `H8_CANDIDATE_R12` … `H8_REVIEW_R20`（9 份） | 可行性评审与每轮的否证记录 |
| `A0_PROTOCOL_R18`、`A1A4_DESIGN_R17`、`AATS_SPEC_R17` | 协议与设计规格 |
| `E7_DESIGN_R15/R16` | 采样设计 |
| `G2_*`、`G4_*`、`G5_*`、`PB_S0_*`、`PROTOCOL_CONFIRMATION_REQUEST_*` | 门禁、签署包、扩展 |
| `DATASET_SCAN_R16`、`CORRECTION_R18_INDEXING`、`R19/R20_RESULTS` | 数据扫描与轮次结果 |
| `DRAFT_P0_PREP_20261123`、`DRAFT_TASKSPEC_v0.json` | 立项草稿（v0 的 `x_t ∈ R^361` 表示有误，已被 v1 取代） |
| `PAPER_BLUEPRINT.md` | 早期论文规划（与现行 SLP 主线无关） |
| `RESEARCH_RECORD.md` | 早期 append-only 研究日志 |

> 主线在 R55 切换到"卧床压力 → 14 关节"。上述文件与现行数字**没有关系**。
> 唯一仍生效的是根目录的 `TASKSPEC_v1.md`——它是 `p_b/` **SEALED 协议**的任务规格，
> 哈希被 `p_b/preflight.py` 与 `p_b/tests/test_gates.py` 校验，**因此留在根目录**。

---

## 3. 交付期轮次报告（R75–R77）

| 文件 | 内容 | 现状 |
|---|---|---|
| `_archive/history/R75_ERRATA.md` | 14 通道关节标签错标（语义勘误，数值未变） | 结论已并入 `ALGORITHM_MASTER.md §1.5` |
| `_archive/history/R77_FIXES.md` | R77-A 的代码/统计/协议修复清单 | 已并入 `LIMITATIONS_AND_FAILURES.md §6` 与 `KNOWLEDGE.md` |
| `_archive/history/R77B_RESULTS.md` | 拓扑/粒度/解码器/扰动 | 结论被 `R77C_STATS_V2.json` 取代（见 `ERRATA_INDEX` E-04/E-16） |
| `_archive/history/R77C_RESULTS.md` | 联合优化与外部验证 | 含 57–63%/90% 等**已撤回**数字（E-08/E-09） |
| `_archive/history/R77D_RESULTS.md` | 六个缺陷的修复记录 | 结论已并入现行文档；旧日期（2026-12-20）作废 |

> 这五份是撤回台账（`ERRATA_INDEX.md`）里"原文出处"一列的指向对象。
> 保留它们是为了让"某句话曾经怎么写、为什么被撤回"可核查，**不是为了给出现行数字**。

---

## 4. 不要做的事

1. 不从 `_archive/` 复制任何数字到论文或新文档。
2. 不修改 `_archive/` 里的文件（要更正就写进 `ERRATA_INDEX.md`）。
3. 不因为某个文件在 `_archive/` 里就以为它"不重要"——撤回理由本身是科研成果的一部分。
4. 不把 `_archive/` 的路径当作证据路径引用；证据路径一律是 `_evidence/r62_out/*.json`。

---

## 5. 想找某个历史文件

```bash
git log --diff-filter=D --name-only -- '*H8_REVIEW_R15*'   # 何时被移动
git show v1.3-r77-delivery:_archive/history/R77C_RESULTS.md | head -20   # 取归档文件（标签中已在归档路径）
ls _archive/history | grep R77                              # 归档现状
```
