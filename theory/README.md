# theory/ — 理论副线（T05-C 冻结包，已合入）

**状态**：T05-C 冻结理论交付包已于 2026-12-04 合入，**原始目录结构与文件字节未改**。
包内 27 个文件全部通过 `SHA256SUMS.txt` 校验（`27/27 OK`），包自带 `ASSET_MANIFEST.json` 与 `FILE_LIST.md` 保持原样。

理论副线**不改变**任何已冻结的算法、数字或主线结论；它解释并限定它们。主线见 `../ALGORITHM_MASTER.md` 与 `../VERIFIED_DATA_MASTER.md`。

---

## 1. 先读哪个

| 顺序 | 文件 | 读它做什么 | 体量 |
|---|---|---|---|
| 1 | `THEORY_HANDOFF.md` | **唯一的最新实证口径**。它核证了 R72 并覆盖 T05-A 时期的临时保守表述 | 18 KB |
| 2 | `THEORY_CLAIMS.md` | 主张筛选表：哪些保留为核心、哪些降为补充、哪些必须删除 | 16 KB |
| 3 | `THEORY_MASTER.md` | 数学正文与附录（C1/C2/C3 的命题、条件、证明） | 43 KB |
| 4 | `56_sub_T01…T04/*_THEORY.md` | 各子任务的原始推导与反例（T01 条件价值 → T02 可靠性 → T03 交互 → T04 子集风险） | 90 KB |
| 5 | `REFERENCES_INDEX.md` | 历史文献索引（**未做全文级优先权核证**，引用前须自查书目） | 13 KB |
| 6 | `ASSET_MANIFEST.json`、`SHA256SUMS.txt`、`FILE_LIST.md` | 机器可读清单与哈希 | — |
| 7 | `history/` | R21 时期的交接与知识库，**只供追溯，不是当前指令或授权** | 96 KB |

**AI 协作者注意**：不要从 `history/` 或 `THEORY_CLAIMS.md` 的早期段落直接引用结论——`THEORY_HANDOFF.md` 是后出的，冲突时以它为准（版本关系见 §2）。

---

## 2. 版本关系：T05-A 与 T05-C

包内同时存在两代文本，**字节都保留原样**，只声明优先级：

| 文件 | 代次 | 冻结日 | 地位 |
|---|---|---|---|
| `THEORY_CLAIMS.md` | T05-A | 2026-12-04 | 主张筛选（保留/删除/降级）。**其第 1、2 节写于 R71/R72 正式报告未取得时**，措辞偏保守 |
| `THEORY_HANDOFF.md` | T05-C | 2026-12-04 | **最新实证口径**。已核证 R72 的跨解码器反证，并明确"覆盖该历史状态" |
| `THEORY_MASTER.md` | 数学正文 | 2026-12-04 | 命题与证明，不随实证口径变化 |

三者**不矛盾的地方**：C1–C3 与 A01–A09 的数学筛选没有变。
**有变化的地方**：X1（丢失 4.6 倍于移动）、X2（净零比同向更糟 +2.90 pp）从"数据规律"降为"**仅 JAPI 条件**"，跨解码器 15/15 反向。

---

## 3. 证据等级（不可互换）

| 级 | 含义 | 能不能写进论文的"实验"栏 |
|---|---|---|
| **T** | 已审查的条件性数学命题 / 构造 | 能，但必须带成立条件 |
| **N** | 既有独立合成数值证据 | 能，标注"合成" |
| **R** | 报告级真实数据证据（含**数字模拟**扰动） | 能，标注"报告级、非原始复算" |
| **S** | 摘要/历史对话转述，待原件核证 | **不能** |
| **H** | 待验证假设 | **不能** |

---

## 4. 包内声明的"外部源"，在本仓库里的位置

`THEORY_HANDOFF.md` §2 与 `ASSET_MANIFEST.json[external_sources]` 明确写着：主线报告**不在 ZIP 内**，只给了 Library 的 file_id。合入本仓库后，这些外部源**全部可在仓库内直接取到**——这是本次合并带来的最大便利，也补上了包内 §8 的第一条缺口。

| 包内名称 | 仓库内路径 | 说明 |
|---|---|---|
| VDM | `../VERIFIED_DATA_MASTER.md` | 345 行，主线数值首要来源 |
| R72 | `../_evidence/R72_RESULTS_2026-12-03.md` | 跨解码器 / 审计 / 撤回 |
| R71 | `../_evidence/R71_RESULTS_2026-12-02.md` | 包内曾"未直读"，现可直接读（§3.3 为 E8 次可加） |
| R69 | `../_evidence/R69_RESULTS_2026-12-02.md` | 五折报告，ADD69 非加性 |
| `FINAL67.json`、`KSTAR66.json`、`MECH66.json`、`MEAS67.json` | `../_evidence/r62_out/` | 主表、k\*(ε)、机制量 |
| `E69*`、`ADD69.json`、`REG69_f*.json`、`REP69.json` | `../_evidence/r62_out/` | 候选池与重复性 |
| `PERTANA71.json`、`STAT71.json`、`ALG71.json`、`ALG71F.json`、`DESIGN71.json` | `../_evidence/r62_out/` | 四类扰动、统计判定、选点竞争、逆设计 |
| `XDECANA72.json`、`RESTAT72.json`、`AUDIT72.json` | `../_evidence/r62_out/` | 交叉解码器、m 口径纠正、126 项审计 |
| `DATA_SPLITS.json`、`MODEL_INDEX.json`、`FIGDATA72.json`、`ASSET_MANIFEST.json`、`RUNBOOK.sh` | `../_release/` | 划分、权重、图表数据、资产清单、复现入口 |

> 包内的 `file_id`（如 `file_00000000004c820b…`）是 **Library 定位符，不是路径**。在本仓库内一律以**相对路径 + sha256** 为准，哈希见 `../_release/ASSET_MANIFEST.json` 与 `../_release/REPO_MANIFEST.json`。

---

## 5. 校验

```bash
cd theory && sha256sum -c SHA256SUMS.txt      # 期望：27 条全 OK
cd .. && python tools/verify_release.py       # 期望：交付面 + 理论面全绿
```

`tools/verify_release.py` 会把 `theory/SHA256SUMS.txt` 作为独立一段校验；`tools/build_manifest.py` 会把 `theory/**` 计入仓库面清单。

---

## 6. 三条纪律

1. **不要在 `theory/` 里直接跑包内脚本**。`t01_…py` / `t02_…py` / `t03_…py` / `t04_…py` / `r21_…py` 会**覆盖同目录的 `*_EVIDENCE.json`**。要复现请整目录复制到独立工作副本再跑。
2. **不要改包内字节**。若确需修订（例如补一条实证核证），**新增文件**并在本 README 记录差异与理由，不要原地编辑——否则 `SHA256SUMS.txt` 失效，冻结即破。
3. **引用前先看 `THEORY_HANDOFF.md` §3 的"成立条件 / 明确缺口"列**。C1–C3 是**条件性**命题，不是"已证普适规律"。

---

## 7. 不许说的话（理论侧）

- 不能说"名义风险决定了扰动可靠性"——C1 只证**不可辨识**，且限线性高斯、平方风险、已知状态独立缺测。
- 不能说"局部损伤可以预测整体"——C2 给的是**方向反例**（存在同局部、不同整体），不是趋势律。
- 不能说"损失几何是唯一机制"——C3.1 的 `J_loss` / `J_output` 是**代数分解**，不是因果归因。
- 不能把"次可加"当成"次模"——C3.2/C3.3 需要形状约束，JAPI 的经验次可加**不构成**该约束的验证。
- 不能把包内 `file_id` 当引用凭证，也不能把 `history/` 里的早期方案当现行指令。

---

**冻结来源**：`56_THEORY_FINAL_T05C.zip`，206,968 B，sha256 `5ce108e1404938d2727cb67430141b1c3cf186d59a5d1e550432f1b333eed86c`（2026-12-04 23:44 由合作方提供）。
**合入方式**：解压后按原结构复制，未编辑任何包内文件；`SHA256SUMS.txt` 27/27 通过。
