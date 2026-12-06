# COAUTHOR_GUIDE — 合作作者访问与接续研发说明

**R75 写作入口**：先读 [PAPER_GUIDE.md](PAPER_GUIDE.md)、[FIGURE_GUIDE.md](FIGURE_GUIDE.md)、[manifest.json](manifest.json)。仅凭本仓库即可准备图表和论文草稿；默认使用冻结汇总结果，不需另收 MD 或原始 SLP。引用边界及数字冲突处理以 PAPER_GUIDE/FIGURE_GUIDE 为准。可运行 `python tools/plot_paper.py --out paper_figures`。校验计数以当前两份机器清单为准，下面的 R74 数量是历史快照。

> 面向**人**。给 AI 的协议在 `AGENTS.md`。
> 读完这份你应当能：拿到仓库、在 15 分钟内判断"这个项目可信到什么程度"、
> 在 90 分钟内读完主线、知道从哪里接着做、以及哪些事别做。

---

## 1. 访问

仓库：`https://github.com/phr-devil/P56-Task-Oriented-Sparse-Sensing`（**private**）

| 步骤 | 操作 |
|---|---|
| 1 | 把你的 GitHub 账号发给维护者，被加入 **Collaborators（Read 权限即可）** |
| 2 | `git clone https://github.com/phr-devil/P56-Task-Oriented-Sparse-Sensing.git` |
| 3 | `cd P56-Task-Oriented-Sparse-Sensing && git log -1 --format='%H %ci'` —— **把 SHA 记进你的复现日志** |
| 4 | `python tools/verify_release.py` —— 期望 `169/169` + `562/562` + `theory 27/27` |

**两个标签**：

- `v1.0-r72-frozen` —— 主线算法冻结（R72）
- `v1.1-r74-final` —— 主副线合并交付（当前）

要长期跟随时请基于 `v1.1-r74-final` 开分支，不要直接改 `main`。

> **R75 勘误在分支 `r75-errata` 上**（基线 `v1.1-r74-final`），**未合并、未打标签**。
> 它只改文档与新增校验脚本，不改权重/协议/数据。要不要并进 `main` 由维护者决定；
> 在你读任何逐关节结论前，先读 `R75_ERRATA.md`。

---

## 2. 15 分钟：判断可信度

```bash
python tools/verify_release.py       # 交付面哈希
pytest p_b/tests -q                  # 120 项协议测试，期望全绿
cd theory && sha256sum -c SHA256SUMS.txt && cd ..   # 理论包 27 条
```

三条都过 ⇒ 你手上的字节和冻结时一致。**但这只证明"没被改动"，不证明"结论正确"** ——
结论的正确性看 `LIMITATIONS_AND_FAILURES.md` 与 `theory/THEORY_HANDOFF.md` §3 的成立条件。

然后读 `README.md` §1（三条结论）与 §2（四档状态）。**不要**从这里开始读 `STATE.md`。

---

## 3. 90 分钟：主线读完

| 分钟 | 文件 | 你会得到 |
|---|---|---|
| 0–15 | `PROJECT_OVERVIEW.md` §0–§2 | 任务、数据、为什么做稀疏读出 |
| 15–35 | `VERIFIED_DATA_MASTER.md` §2–§7 | 12 条可引用结论 + 每条的证据路径 |
| 35–60 | `ALGORITHM_MASTER.md` §2–§4 | JAPI-V3-I 结构、严格嵌套 OOF、扰动原语 |
| 60–80 | `LIMITATIONS_AND_FAILURES.md` §1–§4 | 6 条探索性、9 项退役、1 条撤回、5 个研究缺口 |
| 80–90 | `REPRODUCIBILITY.md` §6 | 8 个关键数字怎么重算 |

---

## 4. 理论线（另一条，不要混读）

| 顺序 | 文件 | 说明 |
|---|---|---|
| 1 | `theory/README.md` | 合入说明 + **外部源映射表**（包内说"未包含"的主线报告，仓库里都有） |
| 2 | `theory/THEORY_HANDOFF.md` | **最新实证口径**（覆盖 `THEORY_CLAIMS.md` 早期的保守表述） |
| 3 | `theory/THEORY_CLAIMS.md` §3、§6 | 保留哪三条、删哪些主张 |
| 4 | `theory/THEORY_MASTER.md` | C1/C2/C3 的命题、条件、证明 |

理论侧等级是 **T / N / R / S / H**，与主线的"有效/探索/退役/撤回"**不可互换**。
`THEORY_HANDOFF.md` §3 的表格里，每行都有"成立条件"和"明确缺口"两列 —— 引用前必须读这两列。

---

## 5. 跑起来

**没有数据**（5 分钟，验证交付完整性）：

```bash
pip install -r requirements.txt
python tools/verify_release.py
pytest p_b/tests -q
python -m py_compile _evidence/r7*.py
```

**有数据**（30 分钟，复现 8 个关键数字）：

```bash
# 1) 从原始 SLP v2022 重建缓存（脚本已入仓，R74 补齐）
mkdir -p /tmp/slp_rebuild/analysis
cp _data_staging/tools/r32_slp_cache.py /tmp/slp_rebuild/analysis/
#    改脚本第 22 行的 SLP 路径，然后
cd /tmp/slp_rebuild && python -u analysis/r32_slp_cache.py
#    产物 runs/r32/slp_cache.npz → 放到 _data_staging/R55/

# 2) 校验并复现
cd <REPO> && python tools/verify_release.py --data
bash _release/RUNBOOK.sh
```

> **哈希会不一样是正常的**：`np.savez_compressed` 的字节依赖 NumPy/zlib 版本。
> 判断"是不是同一份数据"要**逐数组比对**，不要只看 npz 的 sha256（详见 `_data_staging/tools/README.md` §4）。

---

## 6. 接续研发：四条路

| 优先级 | 方向 | 起点 | 为什么值得做 |
|---|---|---|---|
| 1 | **第二数据集**（D2） | `LIMITATIONS_AND_FAILURES.md` §9 U1 | 唯一能救"外部效度"的动作；主线与理论都受益 |
| 2 | **强交叉解码器**（D3） | `_evidence/r72_xdec.py`（岭的五个特征口径） | 现有岭只比零信息好 6%，X1/X2 的最终裁决差这一步 |
| 3 | **C3.1 输出分解闭环**（T1） | `theory/THEORY_MASTER.md` §4.1 + 现有冻结权重 | 理论侧唯一"差一步能落地"的缺口 |
| 4 | **方法学短文** | `VERIFIED_DATA_MASTER.md` §11 E9 + `theory/` C1/C2 | E9 的修订前后差值（不可唯一归因） + X1/X2 的 15/15 反向，与任务无关，最可能被引用 |

**开新分支的约定**：`git switch -c <topic>`，改完跑一遍 §2 的三条校验再提 PR。
若改动了交付 `.md`，更新当前 ASSET_MANIFEST 对应条目，先 git add，再运行 `python tools/build_manifest.py`，最后重新 git add 清单，
否则哈希校验会红。

---

## 7. 不要做

- 不要改 `p_b/`（SEALED，`protocol.py` sha256 `14678def…` 一改，历史数字全部失效）。
- 不要重训 JAPI、不要重启鲁棒重排（ECR / plainrob / rob6 / rob12 / DiffRob 已退役）。
- 不要在 `theory/` 里直接跑包内脚本（会覆盖 `*_EVIDENCE.json`）；要跑先整目录复制出去。
- 不要编辑 `theory/` 里包的原始字节（`SHA256SUMS.txt` 会失效）；修订请新增文件并在 `theory/README.md` 记差异。
- 不要上传 SLP 原始数据或缓存（第三方非商业科研许可，不能再分发）。
- 不要引用 `ARCHIVE_INDEX.md` 里标"已作废"的早期协议。

---

## 8. 引用边界（写论文前必看）

| 能写 | 怎么写 | 不能写 |
|---|---|---|
| 12 条有效结论 | "在所测协议下观察到差值（+a ~ +b px，5 折，受试者隔离）" | 去掉折数/受试者隔离，说成"普适" |
| 6 条探索性 | "**在 JAPI 上**，X 比 Y 严重 4.6 倍" | "数据表明 X 比 Y 严重" |
| 1 条撤回 | 不要引用；要提就写"R71 报过 +0.232，R72 按 m=12 撤回" | 直接引用 +0.232 |
| 理论 C1–C3 | "在……条件下，名义风险不能唯一确定扰动风险（T+N）" | "我们证明了鲁棒性不可预测" |
| E6（外部基线） | "在已测协议与候选池内，nomopt 优于 6 个启发式（+0.11~+2.53 px，15/15）" | "nomopt 全局最优" |
| 逐关节结论 | 先查 `R75_ERRATA.md` §2 映射表，用官方名（`R_Wrist`/`L_Ankle`/`Head`…） | 直接抄 R55–R74 轮次报告里的 `LShin`/`LHand`/`?` 等旧名 |
| 远端瓶颈 | "**双踝+双腕** 4 关节在 k=12 占 48.1% 总误差" | "踝+腕占 49%"（那是 R60 的口径，且索引集是肘/肘/腕/胸） |
| 运动链 | "带**逐关节链式传递**（自拟树，7/13 边解剖相邻）；`nochain` −1.46% 在噪声内" | "用了人体运动链先验并因此获益" |

---

## 9. 还缺什么（交接时请一并知道）

| 编号 | 缺口 | 影响 |
|---|---|---|
| D2 | 只有 SLP 一个数据集 | 无外部效度 |
| D3 | 无强交叉解码器 | X1/X2 裁决未完成 |
| T1–T3 | 理论侧三处未闭环（输出分解、锐界形状约束、全文优先权） | 理论只能作为"条件性命题"引用 |
| — | 27 份轮次报告是中文、未统一格式 | 机器解析困难 |
| E1–E4 | R75 挂起的 4 项（正确骨链重训、远端专项重训、R60 硬上限重算、左右手性核证） | 逐关节"机制"类主张暂时只能写成"带链式传递" |

完整清单：`LIMITATIONS_AND_FAILURES.md` §9、`AGENTS.md` §9、`HANDOFF.md` §12。
