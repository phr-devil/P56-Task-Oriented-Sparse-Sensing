# ASSET MANIFEST｜交付资产清单

> 本文件由 `_evidence/r72_pack.py` **自动生成**，请勿手改（改了会被下一次生成覆盖）。
> 机器可读版：`_release/ASSET_MANIFEST.json`（逐文件 sha256）。冲突时以 JSON 为准。
> 仓库面（每个入仓文件，含历史档案）：`_release/REPO_MANIFEST.json`，由 `tools/build_manifest.py` 生成。

**生成日期**：2026-12-24　**版本**：`main`（唯一正式版本）

| 分组 | 数量 | 含义 |
|---|---|---|
| code | 76 | 结果脚本与工具（`_evidence/`、`p_b/`、`tools/`） |
| tests | 10 | 协议测试（`p_b/tests/`） |
| artifacts | 202 | 交付产物（`_release/`：图数据、面板、表格、权重索引、划分） |
| docs | 21 | 交付文档（根目录 + 数据/理论 README） |
| reports | 见 REPO_MANIFEST | 轮次证据报告（`_evidence/R*_RESULTS_*.md`） |

## 校验

```bash
python tools/verify_release.py          # 交付面 + 仓库面 + 未登记文件
python tools/verify_release.py --data   # 追加数据缓存 sha256
```

## 交付文档

| 文件 | 字节 | sha256（前 16） |
|---|---|---|
| `AGENTS.md` | 7851 | `5730d4685d923785` |
| `ALGORITHM_MASTER.md` | 22638 | `7a376045a6ae33a8` |
| `ARCHIVE_INDEX.md` | 3782 | `38724a2af96df9de` |
| `COAUTHOR_GUIDE.md` | 6235 | `84c2d46ed9f09bb4` |
| `ERRATA_INDEX.md` | 27187 | `da4a2bfc82529b2e` |
| `FIGURE_GUIDE.md` | 12427 | `1f051f521edc232d` |
| `HANDOFF.md` | 5923 | `1076f3c85c1c5486` |
| `KNOWLEDGE.md` | 11932 | `5220a24aa7c9b090` |
| `LIMITATIONS_AND_FAILURES.md` | 21274 | `2c926776732bafe2` |
| `PAPER_GUIDE.md` | 10681 | `a1ab37f062bbd783` |
| `PROJECT_OVERVIEW.md` | 10591 | `ac5f04816aeae817` |
| `README.md` | 12845 | `8bb08c302b4add74` |
| `REPRODUCIBILITY.md` | 13826 | `5deb294508e599e7` |
| `STATE.md` | 6264 | `27cf488bf8da240d` |
| `TASKSPEC_v1.md` | 42486 | `f7e2b131fcd56a9d` |
| `VERIFIED_DATA_MASTER.md` | 44862 | `406d09c39d484cc1` |
| `_data_staging/README.md` | 5743 | `9970a79fafbae4cb` |
| `_data_staging/tools/README.md` | 3461 | `379dc2f42ccf37fb` |
| `manifest.json` | 14756 | `2340683406c15bb9` |
| `theory/README.md` | 6668 | `ebd18bf29b2ef05e` |

## 代码

| 组 | 文件 |
|---|---|
| 协议/模型 | `protocol.py` |
| 证据脚本 | `r32_slp_cache.py`, `r55_data.py`, `r55_models.py`, `r55_sparse.py`, `r56_lib.py`, `r63_audit.py`, `r63_flip.py`, `r63_japi3.py`, `r63_layout.py`, `r65_layout.py`, `r65_oof.py`, `r66_oof2.py`, `r67_final.py`, `r67_sel.py`, `r67_subjeq.py`, `r68_lib.py`, `r68_pool.py`, `r68_valid.py`, `r69_eval.py`, `r69_lib.py`, `r70_lib.py`, `r70_sig.py`, `r71_alg.py`, `r71_alg4.py`, `r71_design.py`, `r71_fail.py`, `r71_final.py`, `r71_ledger.py`, `r71_lib.py`, `r71_pert.py`, `r71_pert_ana.py`, `r71_stat.py`, `r72_audit.py`, `r72_pack.py`, `r72_restat.py`, `r72_xdec.py`, `r72_xdec_ana.py`, `r75_errata.py`, `r75_fixed.py`, `r77_bench.py`, `r77_c3.py`, `r77_contract.py`, `r77_fig.py`, `r77_measure.py`, `r77_models.py`, `r77_prep.py`, `r77_semantics.py`, `r77_stats.py`, `r77_train.py`, `r77b_dec.py`, `r77b_eval.py`, `r77b_gran_transfer.py`, `r77b_pert.py`, `r77b_stats.py`, `r77b_theory.py`, `r77b_train.py`, `r77c_bedpress.py`, `r77c_common.py`, `r77c_confirm.py`, `r77c_coverage.py`, `r77c_derive.py`, `r77c_fast.py`, `r77c_fig.py`, `r77c_iacs.py`, `r77c_joint.py`, `r77c_mlp_pos.py`, `r77c_pert.py`, `r77c_shared.py`, `r77c_shared_run.py`, `r77c_stats.py`, `r77c_transfer.py` |
| 工具 | `build_figdata.py`, `build_manifest.py`, `plot_paper.py`, `verify_release.py` |

## 测试

| 文件 | 字节 | sha256（前 16） |
|---|---|---|
| `p_b/tests/test_aats_core.py` | 2922 | `3d5432a44f351c86` |
| `p_b/tests/test_aggregate.py` | 11015 | `423bc88b6f146b31` |
| `p_b/tests/test_e7_split.py` | 3121 | `38dc15433cbb2831` |
| `p_b/tests/test_gates.py` | 14611 | `4ad1c5cd4e77da33` |
| `p_b/tests/test_protocol.py` | 20538 | `ff7fdddf48f36a6a` |
| `p_b/tests/test_r77_methods.py` | 12699 | `d1f91450730276a3` |
| `p_b/tests/test_r77_semantics.py` | 6588 | `bec9364907e1252b` |
| `p_b/tests/test_r77c_confirm.py` | 6006 | `20bb2c834f334566` |
| `p_b/tests/test_r77c_derive.py` | 5862 | `77a6e7d8adc915a0` |
| `p_b/tests/test_r77c_methods.py` | 11874 | `4879cb64fb258520` |

## 交付产物

| 文件 | 角色 | 字节 | sha256（前 16） |
|---|---|---|---|
| `_evidence/r62_out/ADD69.json` | R69 可加性分解：A/B/C 分量与 up/dn 方向 | 3166 | `366d129a9c1c3f00` |
| `_evidence/r62_out/ALG71.json` | 9 方法 × 5 轴同成本竞争 | 38699 | `7feb4c39a9fbfd77` |
| `_evidence/r62_out/ALG71F.json` | 失效轴竞争 | 8656 | `efb8bfc712e69382` |
| `_evidence/r62_out/AUDIT72.json` | 126 项针对性终审（R72） | 23106 | `fa42a2a2c6c3a86f` |
| `_evidence/r62_out/CTXANA70.json` | R70 上下文分析：次可加曲线、单区统计、残差（F8 机器源） | 2028 | `59bb712e5b7631bd` |
| `_evidence/r62_out/DESIGN71.json` | 逆向设计工具定稿表 | 9426 | `068768b8b843d55d` |
| `_evidence/r62_out/E69_f0.json` | 候选池 + 两端标称/共模（R69，5 折） | 2461525 | `f867bacf4dbc58dc` |
| `_evidence/r62_out/E69_f1.json` | 候选池 + 两端标称/共模（R69，5 折） | 2453653 | `b5bd91544177fbe7` |
| `_evidence/r62_out/E69_f2.json` | 候选池 + 两端标称/共模（R69，5 折） | 2461389 | `bc11e33a5c7cac95` |
| `_evidence/r62_out/E69_f3.json` | 候选池 + 两端标称/共模（R69，5 折） | 2456896 | `f8b537f4111c0d67` |
| `_evidence/r62_out/E69_f4.json` | 候选池 + 两端标称/共模（R69，5 折） | 2463294 | `043b5bc376511b2c` |
| `_evidence/r62_out/FAIL71_f0.json` | 真实失效 3 条件（R71，5 折） | 344022 | `b37a1654ce218c49` |
| `_evidence/r62_out/FAIL71_f1.json` | 真实失效 3 条件（R71，5 折） | 344444 | `0e68a092c9f3b275` |
| `_evidence/r62_out/FAIL71_f2.json` | 真实失效 3 条件（R71，5 折） | 344252 | `466a2b05d5169e8c` |
| `_evidence/r62_out/FAIL71_f3.json` | 真实失效 3 条件（R71，5 折） | 344358 | `c1b1893811b90983` |
| `_evidence/r62_out/FAIL71_f4.json` | 真实失效 3 条件（R71，5 折） | 344065 | `5cc41c8c8fd60555` |
| `_evidence/r62_out/FIN71_f0.json` | DiffRob 终验 13 条件（R71，5 折） | 1393507 | `a94df0922d4a8c96` |
| `_evidence/r62_out/FIN71_f1.json` | DiffRob 终验 13 条件（R71，5 折） | 1395240 | `4b3ebbaab4245946` |
| `_evidence/r62_out/FIN71_f2.json` | DiffRob 终验 13 条件（R71，5 折） | 1397694 | `9885bfa776df9aae` |
| `_evidence/r62_out/FIN71_f3.json` | DiffRob 终验 13 条件（R71，5 折） | 1397954 | `479613ad42cd5baa` |
| `_evidence/r62_out/FIN71_f4.json` | DiffRob 终验 13 条件（R71，5 折） | 1396824 | `67cd47d347bba428` |
| `_evidence/r62_out/FINAL67.json` | R67 唯一权威数字源 | 21405 | `687d3be2b10158fe` |
| `_evidence/r62_out/JOINT67.json` | R75 引用的逐关节误差（旧名序，映射见 R75MAP） | 8411 | `f4cc975439b7264b` |
| `_evidence/r62_out/KSTAR66.json` | k*(ε) 经验表 | 11415 | `ba3a1bc5b09efdae` |
| `_evidence/r62_out/MEAS67.json` | R67 测量噪声强度扫描（σ/位移/逐折） | 78671 | `627a2a64bad8c341` |
| `_evidence/r62_out/MECH66.json` | R66 机制诊断：方差/epoch/饱和/交互/跨估计器相关 | 6600 | `9ecdf75ee8ce8ef9` |
| `_evidence/r62_out/PERT71_f0.json` | 四类扰动 16 布局（R71，5 折） | 445478 | `9e29e4474f0d51e2` |
| `_evidence/r62_out/PERT71_f1.json` | 四类扰动 16 布局（R71，5 折） | 445507 | `14e06927b259d893` |
| `_evidence/r62_out/PERT71_f2.json` | 四类扰动 16 布局（R71，5 折） | 445680 | `4e80de4772e7f9e1` |
| `_evidence/r62_out/PERT71_f3.json` | 四类扰动 16 布局（R71，5 折） | 445837 | `506778232d6c4dc7` |
| `_evidence/r62_out/PERT71_f4.json` | 四类扰动 16 布局（R71，5 折） | 445574 | `a65a2217c18752ec` |
| `_evidence/r62_out/PERTANA71.json` | 四类扰动分解与排序一致性 | 9883 | `b01ea11e09edb56e` |
| `_evidence/r62_out/R67_SUBJEQ.json` | 预算曲线主体等权统一口径（Fig3b/3d；与 FINAL67 delta/CI 一致） | 7123 | `0b2911b1e7839d86` |
| `_evidence/r62_out/R75MAP.json` | R75 14 通道映射 + 溯源 + 两种校验机制 | 19554 | `96c26c4340a90b30` |
| `_evidence/r62_out/R77BENCH.json` | 多粒度 × 多解码器小规模真实前向 | 5142 | `267dffd506c95dba` |
| `_evidence/r62_out/R77B_C3.json` | C3 欧氏/平方双口径 + 形状诊断（真实模型） | 278979 | `d4017d7a43ae0301` |
| `_evidence/r62_out/R77B_DECODERS.json` | 多粒度 × 多解码器（C-R/C-S 双口径 + 主体配对） | 60905 | `25100678c2ae852e` |
| `_evidence/r62_out/R77B_DEC_POINT_K12_F1.json` | Point k=12 折 1 补算机读记录（缓存副本，入库） | 2402 | `cc064dbb67e92341` |
| `_evidence/r62_out/R77B_GRAN_TRANSFER.json` | 布局迁移：单区价值排序跨粒度一致性 | 88669 | `445834eeb54c81d2` |
| `_evidence/r62_out/R77B_PERT.json` | 12 扰动条件（契约合法观测 + 两解码器同读数） | 288999 | `66891634149663ba` |
| `_evidence/r62_out/R77B_STATS.json` | 统一统计：预定义族 + Holm + 预设容差判等效 | 69899 | `1eadbbec15ebe555` |
| `_evidence/r62_out/R77B_TOPO.json` | 拓扑 × 归一化受控训练矩阵（L0/L1/A1/I1） | 509034 | `4f8597627a79edb4` |
| `_evidence/r62_out/R77B_TOPO_SMOKE.json` | 拓扑评估单折冒烟（口径自检用，不用于结论） | 57612 | `9137276031173271` |
| `_evidence/r62_out/R77C3.json` | C3 代数分解 + 形状条件诊断 | 5366 | `d1203b6db2004e35` |
| `_evidence/r62_out/R77CONTRACT.json` | 九扰动条件 + 状态分离 + 信息隔离 | 6384 | `c25be0c591abda11` |
| `_evidence/r62_out/R77C_BEDPRESS.json` | 外部验证（历史，尺度泄漏已修正） | 19995 | `af903a97f27c2594` |
| `_evidence/r62_out/R77C_BEDPRESS_V2.json` | 尺度只由设计训练主体拟合的外部验证（权威） | 29824 | `44a6606e4af72c19` |
| `_evidence/r62_out/R77C_CONFIRM.json` | 固定布局复算、逐折名义 slack、主体级条件 CI、有限扰动敏感性（投稿前定向审核） | 361515 | `cdc16061e3ab7bc5` |
| `_evidence/r62_out/R77C_COVERAGE.json` | 数据覆盖与主体隔离核查（外层完整折 / 设计侧 / 历史 R69–R75 链 / BedPress） | 16141 | `8c34684c6b498ab0` |
| `_evidence/r62_out/R77C_IACS.json` | 鲁棒优化（历史；其 57–63%/90% 已撤回，不得引用） | 39895 | `54b2869b1d2cdf9b` |
| `_evidence/r62_out/R77C_IACS_V2.json` | 约束真正进入搜索后的鲁棒优化（6 方法，权威） | 97157 | `3d53cd636b4ef43f` |
| `_evidence/r62_out/R77C_JOINT.json` | 七方法 × B=12/24 联合优化（历史） | 141031 | `c3fb6259999e46ca` |
| `_evidence/r62_out/R77C_MLP_POS.json` | 位置通道三变体诊断（权威） | 13499 | `2cd0a8963d0fa2b3` |
| `_evidence/r62_out/R77C_SHARED_CONV.json` | 共享解码器收敛诊断（历史） | 10289 | `3118c315943002f3` |
| `_evidence/r62_out/R77C_SHARED_POS.json` | SetDecoder 位置通道（历史） | 56864 | `c9a8da76c68caed0` |
| `_evidence/r62_out/R77C_STATS.json` | 统计（历史；口径已被 STATS_V2 取代） | 42011 | `2f0eb3b07608424b` |
| `_evidence/r62_out/R77C_STATS_V2.json` | 双族 Holm + 四象限判定 + 配对差方差（权威） | 61492 | `6f322d696e983cb3` |
| `_evidence/r62_out/R77C_TRANSFER.json` | 单区价值/贪心/联合搜索 + 迁移矩阵（历史） | 140601 | `942a7f358cb3cac8` |
| `_evidence/r62_out/R77MEAS.json` | 五测量算子 + 三比较口径成本表 | 14509 | `256c586c762c9dc4` |
| `_evidence/r62_out/R77PREP.json` | 折内预处理与 P1–P8 泄漏审计 | 3639 | `bc7d9f64b56364e8` |
| `_evidence/r62_out/R77RECHECK.json` | 已有数据复算：R60 硬上限、逐关节份额、A1–A9 | 21194 | `1ced325031902bbd` |
| `_evidence/r62_out/R77SEM.json` | 语义源自检：14 官方名 + 三模式拓扑 + 边分类 | 9270 | `d303ee8b2dbcaf26` |
| `_evidence/r62_out/R77TOPO.json` | Legacy 前向逐位等价 + 独立模式不变性 | 2802 | `efc89ba34b9a8f8b` |
| `_evidence/r62_out/REG69_f0.json` | R69 逐折区域→关节亲和与参考集 | 34220 | `d820746a8a51fb51` |
| `_evidence/r62_out/REG69_f1.json` | R69 逐折区域→关节亲和与参考集 | 34014 | `c67c16a91c15793d` |
| `_evidence/r62_out/REG69_f2.json` | R69 逐折区域→关节亲和与参考集 | 34301 | `a4b81087f1b56315` |
| `_evidence/r62_out/REG69_f3.json` | R69 逐折区域→关节亲和与参考集 | 30390 | `3f15827b1ce9ae7b` |
| `_evidence/r62_out/REG69_f4.json` | R69 逐折区域→关节亲和与参考集 | 30287 | `0628eab45d6e5641` |
| `_evidence/r62_out/REGION67.json` | R75 引用的区域→关节亲和（含旧 caveat 原文） | 36252 | `8ca43e2768075170` |
| `_evidence/r62_out/REP69.json` | R69 重复性：τ/λ/k 与噪声地板 | 35455 | `2417b0c3ece59b92` |
| `_evidence/r62_out/RESTAT72.json` | m 口径纠正后的显著性（R72） | 14380 | `3074ef6ea8cb9e54` |
| `_evidence/r62_out/STAT71.json` | 平行性/敏感性/MDD-TOST/迁移/可改善空间 | 15188 | `c90ea5d760f6b4ec` |
| `_evidence/r62_out/THEORY68.json` | MDD/TOST/δ 恒等式 | 7892 | `8431bd4153292573` |
| `_evidence/r62_out/THEORY_V3.json` | R75 引用的 T4 骨向分解（旧名序） | 50249 | `05dc947b6c825450` |
| `_evidence/r62_out/VALUE65_f0.json` | R75 引用的逐关节价值集中度 | 71155 | `ff9a13ba7258ab17` |
| `_evidence/r62_out/XDEC72_mean.json` | 交叉解码器（线性，区均值）全部读数 | 31774623 | `280b92516e87cdbd` |
| `_evidence/r62_out/XDEC72_mean_aug2.json` | 交叉解码器（区均值 + 训练期随机丢槽增广） | 31773948 | `badadedf0ec85c9e` |
| `_evidence/r62_out/XDEC72_mean_aug2_mask.json` | 交叉解码器（增广 + 每槽读数指示位） | 31774758 | `0430c8d4a4b537fb` |
| `_evidence/r62_out/XDEC72_pool.json` | 交叉解码器（区内 4×2 分块池化，8 维/区） | 31779217 | `dc17e29e6a9fdc16` |
| `_evidence/r62_out/XDEC72_rich.json` | 交叉解码器（线性，均值/最大/标准差）全部读数 | 31775572 | `e0abb41e92de22c1` |
| `_evidence/r62_out/XDECANA72.json` | 交叉解码器分析（R72） | 251778 | `6e126a4efd1b88cf` |
| `_evidence/r62_out/XDECANA77.json` | 交叉解码器分析（R77-A 修正 pp 分母；不覆盖 XDECANA72） | 254641 | `7600b50548aea271` |
| `_release/FIGDATA.json` | 唯一图数据入口（paper 17 面板 + r77 7 面板，由 build_figdata.py 生成） | 177493 | `19f75735f24a11ab` |
| `_release/FIGDATA77C.json` | R77 面板图数据派生快照（与 FIGDATA.json.r77 同源；不是入口） | 72666 | `3d0e59ef4e58dd41` |
| `_release/P56_Paper_Figure_Data.xlsx` | 论文绘图数据 Excel（21 个分图 Sheet，Origin 可直接复制） | 31905 | `8770f0426e4b9de4` |
| `_release/figures/C1_joint.png` | 交付图快照 C1_joint.png（.png） | 52107 | `9931339d3e99ab69` |
| `_release/figures/C1_joint.svg` | 交付图快照 C1_joint.svg（.svg） | 27149 | `8127cf0ebb811a0a` |
| `_release/figures/C2_transfer.png` | 交付图快照 C2_transfer.png（.png） | 66633 | `650f251ebaf8014f` |
| `_release/figures/C2_transfer.svg` | 交付图快照 C2_transfer.svg（.svg） | 17881 | `51b5098671861eed` |
| `_release/figures/C3_equivalence.png` | 交付图快照 C3_equivalence.png（.png） | 48030 | `95af51ff02a22697` |
| `_release/figures/C3_equivalence.svg` | 交付图快照 C3_equivalence.svg（.svg） | 15505 | `438a9173c42bd2fc` |
| `_release/figures/C4_robust.png` | 交付图快照 C4_robust.png（.png） | 54209 | `949395ce9b9d2089` |
| `_release/figures/C4_robust.svg` | 交付图快照 C4_robust.svg（.svg） | 18694 | `c9cd1c4c7a15b9d9` |
| `_release/figures/C5_bedpress.png` | 交付图快照 C5_bedpress.png（.png） | 34097 | `87c8cb2bed862bb1` |
| `_release/figures/C5_bedpress.svg` | 交付图快照 C5_bedpress.svg（.svg） | 11971 | `1442221f883c65a2` |
| `_release/figures/C6_joint_equiv.png` | 交付图快照 C6_joint_equiv.png（.png） | 57266 | `7e585d00cc6d915f` |
| `_release/figures/C6_joint_equiv.svg` | 交付图快照 C6_joint_equiv.svg（.svg） | 16399 | `40fc94c17c15fe18` |
| `_release/figures/C7_mlp_position.png` | 交付图快照 C7_mlp_position.png（.png） | 30095 | `77f473d9fffd28f8` |
| `_release/figures/C7_mlp_position.svg` | 交付图快照 C7_mlp_position.svg（.svg） | 10249 | `fe04ebe844f66b4d` |
| `_release/figures/F1_magnitude.csv` | 交付图快照 F1_magnitude.csv（.csv） | 231 | `84c96edc4443de05` |
| `_release/figures/F1_magnitude.png` | 交付图快照 F1_magnitude.png（.png） | 64801 | `6cb23d44124d74ae` |
| `_release/figures/F1_magnitude.svg` | 交付图快照 F1_magnitude.svg（.svg） | 10942 | `8ecdc1df9788f191` |
| `_release/figures/F2_scatter.csv` | 交付图快照 F2_scatter.csv（.csv） | 1162 | `b85de3475875db8d` |
| `_release/figures/F2_scatter.png` | 交付图快照 F2_scatter.png（.png） | 86244 | `4c7e7e1b41db6563` |
| `_release/figures/F2_scatter.svg` | 交付图快照 F2_scatter.svg（.svg） | 14675 | `6ab2c1b060c8363d` |
| `_release/figures/F3_methods.csv` | 交付图快照 F3_methods.csv（.csv） | 957 | `442a4d8590f8e1af` |
| `_release/figures/F3_methods.png` | 交付图快照 F3_methods.png（.png） | 90474 | `f3ad3ddf3d76eced` |
| `_release/figures/F3_methods.svg` | 交付图快照 F3_methods.svg（.svg） | 18541 | `9e9ec1a2b6293e2a` |
| `_release/figures/F4_rule_comparison.csv` | 交付图快照 F4_rule_comparison.csv（.csv） | 439 | `218239330031d5d5` |
| `_release/figures/F4_rule_comparison.png` | 交付图快照 F4_rule_comparison.png（.png） | 73326 | `9532c743530e5397` |
| `_release/figures/F4_rule_comparison.svg` | 交付图快照 F4_rule_comparison.svg（.svg） | 17278 | `e82554ddbdb74a26` |
| `_release/figures/F5_satisfaction.csv` | 交付图快照 F5_satisfaction.csv（.csv） | 443 | `37940b0defc31d3c` |
| `_release/figures/F5_satisfaction.png` | 交付图快照 F5_satisfaction.png（.png） | 67838 | `6d02a251157c750c` |
| `_release/figures/F5_satisfaction.svg` | 交付图快照 F5_satisfaction.svg（.svg） | 16687 | `7158ee28c8cb94f8` |
| `_release/figures/F6_forest.csv` | 交付图快照 F6_forest.csv（.csv） | 4620 | `85fe40c3df9a0254` |
| `_release/figures/F6_forest.png` | 交付图快照 F6_forest.png（.png） | 256665 | `8845254f1ec5d196` |
| `_release/figures/F6_forest.svg` | 交付图快照 F6_forest.svg（.svg） | 45460 | `4a144ee0e21000ff` |
| `_release/figures/F6b_failure.csv` | 交付图快照 F6b_failure.csv（.csv） | 905 | `8df90f341ed91e9d` |
| `_release/figures/F6b_failure.png` | 交付图快照 F6b_failure.png（.png） | 100612 | `b7fe007cf1cce844` |
| `_release/figures/F6b_failure.svg` | 交付图快照 F6b_failure.svg（.svg） | 21131 | `70a110bba203f772` |
| `_release/figures/F7a_missing_ratio.csv` | 交付图快照 F7a_missing_ratio.csv（.csv） | 763 | `5b794bff5407035c` |
| `_release/figures/F7a_missing_ratio.png` | 交付图快照 F7a_missing_ratio.png（.png） | 121602 | `8be8355e609759da` |
| `_release/figures/F7a_missing_ratio.svg` | 交付图快照 F7a_missing_ratio.svg（.svg） | 17628 | `9918b8c255441915` |
| `_release/figures/F7b_balanced_delta.csv` | 交付图快照 F7b_balanced_delta.csv（.csv） | 803 | `1b9656131ac9d0cf` |
| `_release/figures/F7b_balanced_delta.png` | 交付图快照 F7b_balanced_delta.png（.png） | 139362 | `5d27b1c4ce3ffdfd` |
| `_release/figures/F7b_balanced_delta.svg` | 交付图快照 F7b_balanced_delta.svg（.svg） | 17601 | `27c27cf20408fd36` |
| `_release/figures/F7c_transfer.csv` | 交付图快照 F7c_transfer.csv（.csv） | 480 | `43853e7fe2aee35d` |
| `_release/figures/F7c_transfer.png` | 交付图快照 F7c_transfer.png（.png） | 60872 | `7b38530a615e5194` |
| `_release/figures/F7c_transfer.svg` | 交付图快照 F7c_transfer.svg（.svg） | 15140 | `43e6c3be5d20f12a` |
| `_release/figures/F8_subadditive.csv` | 交付图快照 F8_subadditive.csv（.csv） | 124 | `2bf20fc8cfea0834` |
| `_release/figures/F8_subadditive.png` | 交付图快照 F8_subadditive.png（.png） | 94820 | `571c1ce3fc9b3b5b` |
| `_release/figures/F8_subadditive.svg` | 交付图快照 F8_subadditive.svg（.svg） | 13983 | `afe89096d69586c3` |
| `_release/figures/F9_kstar.csv` | 交付图快照 F9_kstar.csv（.csv） | 863 | `c64ded1a280e529b` |
| `_release/figures/F9_kstar.png` | 交付图快照 F9_kstar.png（.png） | 83832 | `aaa788bc1138e45c` |
| `_release/figures/F9_kstar.svg` | 交付图快照 F9_kstar.svg（.svg） | 21143 | `3692f5da100007ee` |
| `_release/figures/G0a_budget.csv` | 交付图快照 G0a_budget.csv（.csv） | 209 | `a3a240e3de0ba130` |
| `_release/figures/G0a_budget.png` | 交付图快照 G0a_budget.png（.png） | 84394 | `262f5f88201d8a15` |
| `_release/figures/G0a_budget.svg` | 交付图快照 G0a_budget.svg（.svg） | 11239 | `5de53be6cc17adb8` |
| `_release/figures/G0b_paired_delta.csv` | 交付图快照 G0b_paired_delta.csv（.csv） | 585 | `4219a833dc8963e3` |
| `_release/figures/G0b_paired_delta.png` | 交付图快照 G0b_paired_delta.png（.png） | 57099 | `45ad09d0372b6fd4` |
| `_release/figures/G0b_paired_delta.svg` | 交付图快照 G0b_paired_delta.svg（.svg） | 13478 | `ceac73567ad00429` |
| `_release/figures/G1_external.csv` | 交付图快照 G1_external.csv（.csv） | 1908 | `9981b7dcc554eab3` |
| `_release/figures/G1_external.png` | 交付图快照 G1_external.png（.png） | 117069 | `fa82ba8f7ef1316f` |
| `_release/figures/G1_external.svg` | 交付图快照 G1_external.svg（.svg） | 22255 | `d8a4e5e1bf0efe81` |
| `_release/figures/TC1_equal_nominal.csv` | 交付图快照 TC1_equal_nominal.csv（.csv） | 2476 | `94e5b8608a39d553` |
| `_release/figures/TC1_equal_nominal.png` | 交付图快照 TC1_equal_nominal.png（.png） | 147470 | `b328a29efa7433f3` |
| `_release/figures/TC1_equal_nominal.svg` | 交付图快照 TC1_equal_nominal.svg（.svg） | 36511 | `c88bec34f9c604c2` |
| `_release/figures/TC2_context_reversal.csv` | 交付图快照 TC2_context_reversal.csv（.csv） | 96 | `a5bc024c6e685369` |
| `_release/figures/TC2_context_reversal.png` | 交付图快照 TC2_context_reversal.png（.png） | 79871 | `296cdf8944d4192e` |
| `_release/figures/TC2_context_reversal.svg` | 交付图快照 TC2_context_reversal.svg（.svg） | 12453 | `576f49916b255f56` |
| `_release/figures/tables/README_TABLES.md` | Origin 可读表格（CSV/TSV） | 1545 | `2205e7e5ad498e97` |
| `_release/figures/tables/T10_robust_sensitivity.csv` | Origin 可读表格（CSV/TSV） | 6445 | `fa1d2533683b1b19` |
| `_release/figures/tables/T10_robust_sensitivity.tsv` | Origin 可读表格（CSV/TSV） | 6445 | `406de025aed635bd` |
| `_release/figures/tables/T11_robust_confirm_ci.csv` | Origin 可读表格（CSV/TSV） | 1190 | `c24a22bec8d4ca3e` |
| `_release/figures/tables/T11_robust_confirm_ci.tsv` | Origin 可读表格（CSV/TSV） | 1190 | `cd0369c160d3d688` |
| `_release/figures/tables/T1_joint_layout.csv` | Origin 可读表格（CSV/TSV） | 877 | `8b7a12e485c6dd97` |
| `_release/figures/tables/T1_joint_layout.tsv` | Origin 可读表格（CSV/TSV） | 877 | `33432751c1e6db44` |
| `_release/figures/tables/T2_transfer_grid.csv` | Origin 可读表格（CSV/TSV） | 1442 | `3490913592a2d6fa` |
| `_release/figures/tables/T2_transfer_grid.tsv` | Origin 可读表格（CSV/TSV） | 1442 | `a6abb7993879ba9c` |
| `_release/figures/tables/T3_topology_equivalence.csv` | Origin 可读表格（CSV/TSV） | 5465 | `2d85b726b230dd3e` |
| `_release/figures/tables/T3_topology_equivalence.tsv` | Origin 可读表格（CSV/TSV） | 5465 | `9dcaf8452349aeb5` |
| `_release/figures/tables/T4_joint_equivalence.csv` | Origin 可读表格（CSV/TSV） | 1482 | `2c5df79a97c85cd7` |
| `_release/figures/tables/T4_joint_equivalence.tsv` | Origin 可读表格（CSV/TSV） | 1482 | `7df02c5d2044f26f` |
| `_release/figures/tables/T5_robust_design.csv` | Origin 可读表格（CSV/TSV） | 1693 | `80e05f473181c928` |
| `_release/figures/tables/T5_robust_design.tsv` | Origin 可读表格（CSV/TSV） | 1693 | `ec0bc67f3d0ffb13` |
| `_release/figures/tables/T6_bedpress.csv` | Origin 可读表格（CSV/TSV） | 338 | `2d991ba5440b45f2` |
| `_release/figures/tables/T6_bedpress.tsv` | Origin 可读表格（CSV/TSV） | 338 | `93387ab600e316f8` |
| `_release/figures/tables/T7_bedpress_paired.csv` | Origin 可读表格（CSV/TSV） | 438 | `76f750c0d5a76040` |
| `_release/figures/tables/T7_bedpress_paired.tsv` | Origin 可读表格（CSV/TSV） | 438 | `d249f94f648a40b0` |
| `_release/figures/tables/T8_mlp_position.csv` | Origin 可读表格（CSV/TSV） | 155 | `d0938ffea383765b` |
| `_release/figures/tables/T8_mlp_position.tsv` | Origin 可读表格（CSV/TSV） | 155 | `90a09cbc460567be` |
| `_release/figures/tables/T9_decoders.csv` | Origin 可读表格（CSV/TSV） | 1449 | `de4892b03423d995` |
| `_release/figures/tables/T9_decoders.tsv` | Origin 可读表格（CSV/TSV） | 1449 | `d6da6f0903d05836` |
| `theory/56C_R21/R21_RISK_MECHANISM.json` | 理论包 T05-C（原始包，SHA256SUMS 内） | 1945 | `365d043ac21838e7` |
| `theory/56C_R21/r21_risk_mechanism.py` | 理论包 T05-C（原始包，SHA256SUMS 内） | 6303 | `1ff5d79fd277377a` |
| `theory/56_sub_T01/T01_EVIDENCE.json` | 理论包 T05-C（原始包，SHA256SUMS 内） | 7619 | `5a253a29ddfb6adb` |
| `theory/56_sub_T01/T01_THEORY.md` | 理论包 T05-C（原始包，SHA256SUMS 内） | 16366 | `5259bba0717db2c6` |
| `theory/56_sub_T01/t01_conditional_value.py` | 理论包 T05-C（原始包，SHA256SUMS 内） | 7448 | `63726d696839cf2d` |
| `theory/56_sub_T02/T02_EVIDENCE.json` | 理论包 T05-C（原始包，SHA256SUMS 内） | 36875 | `85d7aa8c1f9cc047` |
| `theory/56_sub_T02/T02_THEORY.md` | 理论包 T05-C（原始包，SHA256SUMS 内） | 20355 | `05811b68622f7e87` |
| `theory/56_sub_T02/t02_reliability.py` | 理论包 T05-C（原始包，SHA256SUMS 内） | 7382 | `e8d6161cc5e26873` |
| `theory/56_sub_T03/T03_EVIDENCE.json` | 理论包 T05-C（原始包，SHA256SUMS 内） | 11209 | `0785bcc5e2a16e03` |
| `theory/56_sub_T03/T03_THEORY.md` | 理论包 T05-C（原始包，SHA256SUMS 内） | 18024 | `e1c0d08fa57295ea` |
| `theory/56_sub_T03/t03_nonlinear_reliability.py` | 理论包 T05-C（原始包，SHA256SUMS 内） | 10999 | `7fac1f6bcd3ab36d` |
| `theory/56_sub_T03_increment/T03_INCREMENT_EVIDENCE.json` | 理论包 T05-C（原始包，SHA256SUMS 内） | 87955 | `e9dcf434fc940208` |
| `theory/56_sub_T03_increment/T03_INCREMENT_THEORY.md` | 理论包 T05-C（原始包，SHA256SUMS 内） | 17856 | `3d41c1b2f2efd577` |
| `theory/56_sub_T03_increment/t03_interactions.py` | 理论包 T05-C（原始包，SHA256SUMS 内） | 9546 | `8484e367993ec981` |
| `theory/56_sub_T04/T04_EVIDENCE.json` | 理论包 T05-C（原始包，SHA256SUMS 内） | 47511 | `16fe97450842b0fc` |
| `theory/56_sub_T04/T04_THEORY.md` | 理论包 T05-C（原始包，SHA256SUMS 内） | 18609 | `97ec4de30539dcfe` |
| `theory/56_sub_T04/t04_subset_risk.py` | 理论包 T05-C（原始包，SHA256SUMS 内） | 6527 | `568db852bf4abf34` |
| `theory/ASSET_MANIFEST.json` | 理论包 T05-C（原始包，SHA256SUMS 内） | 6870 | `b9dcb30bbb66e093` |
| `theory/FILE_LIST.md` | 理论包 T05-C（原始包，SHA256SUMS 内） | 1024 | `582ed5fad7ba9f24` |
| `theory/README.md` | 理论包入口（本仓库撰写） | 6668 | `ebd18bf29b2ef05e` |
| `theory/REFERENCES_INDEX.md` | 理论包 T05-C（原始包，SHA256SUMS 内） | 12864 | `dcd5d7444a001def` |
| `theory/SHA256SUMS.txt` | 理论包 T05-C（原始包，SHA256SUMS 内） | 2528 | `ebe06f4b38df8250` |
| `theory/THEORY_CLAIMS.md` | 理论包 T05-C（原始包，SHA256SUMS 内） | 16144 | `c5f547c46b67e8d8` |
| `theory/THEORY_HANDOFF.md` | 理论包 T05-C（原始包，SHA256SUMS 内） | 18383 | `1e03ba9b26f49e0e` |
| `theory/THEORY_MASTER.md` | 理论包 T05-C（原始包，SHA256SUMS 内） | 42646 | `3ad551e68ed70564` |
| `theory/history/HANDOFF.md` | 理论包 T05-C（原始包，SHA256SUMS 内） | 20856 | `52df9d12c5c95777` |
| `theory/history/KNOWLEDGE.md` | 理论包 T05-C（原始包，SHA256SUMS 内） | 42179 | `812c0574b7e57cfc` |
| `theory/history/R21_KNOWLEDGE.md` | 理论包 T05-C（原始包，SHA256SUMS 内） | 28266 | `008f78269ad1e7b3` |
| `theory/history/SUPPORT_HANDOFF.md` | 理论包 T05-C（原始包，SHA256SUMS 内） | 3401 | `c923e4d1e8067776` |

## 不在此清单里的东西

- **历史档案** `_archive/history/`：只在 `REPO_MANIFEST.json` 里，`class=history`，不参与现行交付。
- **原始数据** `_data_staging/**/*.npz`：许可限制，不入库。
- **消融权重**（93 个）：只用于复现消融，不属于冻结交付集。
