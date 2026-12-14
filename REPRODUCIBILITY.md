# REPRODUCIBILITY

**版本**：R77-A（修复分支，基于 R72 冻结科学基线 `v1.2-r76-delivery` = `2c7d99f6`）
**目标**：任何拿到本仓库 + SLP 数据的人，能在 **同一台 CPU 机器上、零训练、30 分钟内**复现本文档 §6 的 8 个关键数字，并在 3 小时内复现全部主表。
**R77-A 增量**：新增 8 个零训练自检脚本（§6.1，全部 CPU、<2 min），测试数 120 → **155**；冻结数字一个未改。
**原则**：**只记录路径与 sha256**。交付面 **184 条 / 183 个唯一文件 / 290.6 MB** 全量（清单内 177.0 MB + 30 个权重 113.6 MB）；`_evidence/r62_out/` 整目录 1.7 GB，其中大部分是消融权重与非交付中间件。校验信息在 `_release/ASSET_MANIFEST.json`。

---

## 1. 你能得到什么 / 不能得到什么

| 能 | 不能 |
|---|---|
| 用 sha256 验证"我手里的文件就是当初产生这些数字的文件" | 直接拿到 SLP 原始数据（许可只覆盖非商业科研，本仓库不转发） |
| 用冻结权重零训练复现全部主表 | 复现"训练过程"的逐轮曲线（训练脚本在，但训练有随机性） |
| 用 `DATA_SPLITS.json` 精确重建 5 折（受试者级） | 保证跨机器的浮点逐位一致（线程数会改归约顺序，见 §9.1） |
| 用 `FIGDATA72.json` 直接重画 F1–F9 | 得到与论文排版完全一致的图形（只有数据，不含样式） |

---

## 1.1 获取仓库

```bash
git clone https://github.com/phr-devil/P56-Task-Oriented-Sparse-Sensing.git   # 私有库，需受邀
cd P56-Task-Oriented-Sparse-Sensing
git log -1 --format='%H %ci'        # 记录提交 SHA，写进你的复现日志
python tools/verify_release.py      # 先确认 151 个交付文件 + 27 个理论文件没坏
```

仓库 **302 MB / 540 文件**，其中 151 个是交付面（`_release/ASSET_MANIFEST.json`，含理论包 29 个），
其余 384 个是历史证据（探索/退役/失败脚本与早期文档），**不影响复现**。
克隆后若只要交付面：

```bash
git sparse-checkout set --no-cone '/*.md' '/_release' '/_evidence/r62_out' '/p_b' '/tools'
```

> 数据不在仓库里 —— `_data_staging/` 只有一个 README。见 §3。

---

## 2. 环境

实测环境（`_release/ENV.json` 由 `r72_pack.py` 现场生成）：

| 项 | 值 |
|---|---|
| OS | Windows 11（10.0.26300），POSIX 层用 **Git Bash** |
| Python | **3.13.14** |
| numpy | **2.5.4** |
| torch | **2.15.0+cpu**（**无 CUDA、无 GPU 依赖**） |
| scipy | 1.18.1 |
| pandas | 3.1.0 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| pytest | 9.2.0 |
| CPU | 全 CPU 推理；线程数 `--threads 4~5`，并发峰值 **3 进程 × 5 线程 = 14**（纪律上限） |

**最小依赖**：`numpy` + `torch(cpu)` + `pytest`。`scipy`/`pandas`/`sklearn`/`matplotlib` 只用于分析与作图，**不参与**任何被引用的数字。

```bash
python -m pip install "numpy==2.5.4" "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu
```

> **不要升级 numpy 的 major 版本**：`np.argsort(kind="stable")` 与 `np.array_split` 的行为在 2.x 内稳定，跨 major 未验证。

---

## 3. 数据

### 3.1 获取

SLP 卧床压力数据集（102 受试者 / 13,770 帧）。**本仓库不含原始数据**，需自行按数据集许可获取（仅限非商业科研使用）。

### 3.2 放置

```
<ROOT>/_data_staging/R55/slp_cache.npz       ← 预处理的缓存（本项目所有脚本读这一个文件）
```

`slp_cache.npz` 的 sha256 与字节数写在 `_release/DATA_SPLITS.json` 的 `data_sha256` / `data_size`（实测 **30,194,068 B**，sha256 前缀 `f1d9708870ee…`）。

### 3.3 缓存内容契约

`_evidence/r55_data.py` 的 `SLP.__init__` 实际读取这 7 个键（**不是** `Y`，关节在 `J` 里）：

| 键 | 形状 | 类型 | 含义 |
|---|---|---|---|
| `P` | (13770, 192, 84) | uint8 | 压力图原始计数（kPa 类标度，非归一化） |
| `J` | (13770, 14, 2) | float16 | 14 关节在栅格上的 `(col, row)`，单位＝像素 |
| `V` | (13770, 14) | uint8 | 该关节是否在视野内（1/0） |
| `sid` | (13770,) | int32 | 受试者号 1–102（**折划分的唯一依据**） |
| `cov` | (13770,) | int32 | 覆盖条件编号 |
| `frm` | (13770,) | int32 | 帧号 |
| `site` | (13770,) | int32 | 采集站点（本数据集实测全为 0） |

输入标度**由代码现算，不要预先归一化**：

```python
x = np.log1p(P.astype(np.float32)) / np.log1p(64.0)   # 尖峰压缩，常规接触区落在 O(1)
mu, sd = float(x.mean()), float(x.std())
```

误差单位 `DIAG = 209.57`（192×84 栅格对角线像素数）。

> 如果你的缓存键名不同，改 `r55_data.SLP.__init__` 那 7 行即可；**不要**改归一化常数或 `DIAG`。

### 3.4 划分（必须逐字照抄，否则数字不可比）

```python
# r56_lib.Data.folds(k=5, seed=0)
subs  = np.unique(sid)
perm  = np.random.RandomState(0).permutation(len(subs))
test  = subs[perm[F::5]]          # F = 0..4
```

完整映射（受试者号 → 折）见 `_release/DATA_SPLITS.json[folds]`，可直接比对而不必重算。

| 折 | 测试受试者数 | 测试帧数 | 训练帧数 |
|---|---|---|---|
| 0 | 21 | 2,835 | 10,935 |
| 1 | 21 | — | — |
| 2 | 20 | — | — |
| 3 | 20 | — | — |
| 4 | 20 | — | — |
| 合计 | **102**（无重复） | | |

---

## 4. 权重

30 个权威权重，索引与 sha256 在 `_release/MODEL_INDEX.json`：

| 类别 | 文件名模式 | 数量 | 用途 |
|---|---|---|---|
| 主线 | `JAPI3_m_f{F}s0.pt` | 5 | 主表（FINAL67 / KSTAR66） |
| 评估侧 | `JAPI3_rep_m_f{F}.pt` | 5 | 全部 R70–R72 的**评估**读数（2,000 帧） |
| 内层严格嵌套 | `JAPI3_sn_f{F}i{j}.pt` | 20 | **设计侧**选点（5 折 × 4 组，400 帧/组） |

参数规模 **926,889**（JAPI-V3-I，`ionly` + refine 0）。
`_evidence/r62_out/` 下另有 93 个消融权重（`ablate` 不同），**不属于**冻结交付集，只在复现消融时用。

---

## 5. 目录结构

```
<ROOT>/
├── PROJECT_OVERVIEW.md            ← 六份交付文档
├── ALGORITHM_MASTER.md
├── VERIFIED_DATA_MASTER.md
├── REPRODUCIBILITY.md（本文）
├── LIMITATIONS_AND_FAILURES.md
├── ASSET_MANIFEST.md
├── _release/                      ← 机器可读交付（ENV/MODEL_INDEX/DATA_SPLITS/ASSET_MANIFEST/FIGDATA72/RUNBOOK.sh）
├── _evidence/
│   ├── r5x_*.py … r7x_*.py        ← 全部代码（R55–R72）
│   ├── r62_out/                   ← 全部产物（权重 + JSON）
│   └── R7*_RESULTS_*.md           ← 逐轮报告
├── _data_staging/R55/slp_cache.npz
└── p_b/                           ← 冻结协议（protocol.py + 120 项门禁测试，SEALED）
```

**不要**把新产物写到 `p_b/`；**不要**改 `p_b/protocol.py`（sha256 `14678def…3c2` 是冻结标记）。

---

## 6. 最小验证路径（~30 分钟，8 个数字）

```bash
cd _evidence

# (0) 门禁 —— 必须先过
python -m py_compile r7*.py r77_*.py
(cd .. && pytest p_b/tests -q)                     # 期望 155 passed（120 原有 + 13 语义 + 22 方法）
python -c "import hashlib;print(hashlib.sha256(open('../p_b/protocol.py','rb').read()).hexdigest())"
# 期望 14678defeb9290586495c8b997f14a580ff235250de347860a9c046d99deb3c2

# (1) 零前向：从已有产物重建全部汇总（1 分钟）
python -u r71_alg.py        # → ALG71.json
python -u r71_alg4.py       # → ALG71F.json
python -u r71_pert_ana.py   # → PERTANA71.json
python -u r71_design.py     # → DESIGN71.json
python -u r72_restat.py     # → RESTAT72.json（m 口径纠正）
python -u r72_audit.py      # → AUDIT72.json（126 项，期望 0 失败）
```

**8 个必须对上的数字**：

| # | 数字 | 期望 | 来源 |
|---|---|---|---|
| 1 | k=1 误差 | **17.79 px** | `FINAL67.json[table][1][plain][err_px]` |
| 2 | k=4 误差 | **14.92 px** | `FINAL67.json[table][4][plain][err_px]` |
| 3 | k=72 误差 | **9.58 px** | `KSTAR66.json[folds][f0][g/energy][curve][72]` |
| 4 | k\*(ε=12) | **20 区** | `KSTAR66.json[folds][f0][g/energy][kstar][12]` |
| 5 | 移动 vs 丢失 | +5.37% vs **+23.90%** | `PERTANA71.json[summary]` |
| 6 | `plainrob` 失效 | **+0.686**（显著变差） | `ALG71F.json` / `RESTAT72.json` |
| 7 | `nomopt` 名义代价 | **0.000**（参照行） | `ALG71.json[method][nomopt]` |
| 8 | 审计 | **126 项 / 0 失败** | `AUDIT72.json` |

> 第 5 条在 R72 后被降级为 **JAPI 特定**（见 `LIMITATIONS` §2）。它能复现，但**不能外推**。

### 6.1 R77-A 新增自检（8 个脚本，全部零训练）

```bash
cd _evidence
python -u r77_semantics.py     # 14 官方名 + 三模式结构自检（打印 5/2/1/5 边分类）
python -u r77_topo_check.py    # Legacy 前向逐位等价 → R77TOPO.json（期望 max|Δ| = 0.0）
python -u r77_prep.py          # 折内预处理 + P1–P8 泄漏审计 → R77PREP.json
python -u r77_measure.py       # 5 算子 + 三口径成本表 → R77MEAS.json（期望 5/5 ok）
python -u r77_contract.py      # 9 条件 + 信息隔离 + 解码器对齐 → R77CONTRACT.json
python -u r77_recheck.py       # R60 复算 + 论文总表 → R77RECHECK.json / PAPER_TABLE77.json
python -u r77_c3.py            # C3 分解 + 形状条件诊断 → R77C3.json（残差 <1e-15）
python -u r77_bench.py --full  # 8 组小规模真实前向 → R77BENCH.json（full+JAPI 应 ≈15.6 px）
```

**三个能一眼判断"环境对不对"的数字**：`R77TOPO.json[legacy_equivalence][max_abs_delta] = 0.0`；
`R77MEAS.json` 的 5 个算子 `ok=True`；`R77BENCH.json` 的 `full+JAPI` 名义误差 **15.62 px**
（与 R72 主表 15.57/15.62 同量级）。任一不符先查 §9 的线程数与环境条目。

---

## 7. 完整复现（~3 CPU·h）

```bash
cd _evidence
# (1) 候选池与两端标称（R69，若已有 E69_f*.json 可跳过）
for f in 0 1 2 3 4; do python -u r69_eval.py --folds $f --ks 4,8,12,16 --threads 5; done

# (2) DiffRob 终验 / 四类扰动 / 真实失效（R71；每折 408 / 112 / 102 次前向）
for f in 0 1 2 3 4; do python -u r71_final.py --fold $f --k 4 --threads 5; done
for f in 0 1 2 3 4; do python -u r71_pert.py  --fold $f --threads 4; done
for f in 0 1 2 3 4; do python -u r71_fail.py  --fold $f --threads 4; done

# (3) 汇总（零前向）
python -u r71_alg.py && python -u r71_alg4.py && python -u r71_stat.py
python -u r71_pert_ana.py && python -u r71_design.py

# (4) 交叉解码器（零 JAPI 前向，纯线性代数；每口径约 5–8 分钟）
python -u r72_xdec.py --folds 0,1,2,3,4 --ks 4,8,12 --feats mean
python -u r72_xdec.py --folds 0,1,2,3,4 --ks 4,8,12 --feats rich
python -u r72_xdec.py --folds 0,1,2,3,4 --ks 4,8,12 --feats mean --aug 2 --mask
python -u r72_xdec.py --folds 0,1,2,3,4 --ks 4,8,12 --feats pool
python -u r72_xdec_ana.py          # → XDECANA72.json

# (5) 终审与口径纠正
python -u r72_restat.py && python -u r72_audit.py

# (6) 重建交付清单（重新计算 sha256）
python -u r72_pack.py
```

一键版：`bash _release/RUNBOOK.sh`。

**成本口径**：R71 实际前向 **6,174** 次（条件 6,378，缓存命中 204），台账 3,087 + 3,087 = 6,174 一致。R72 的交叉解码器**零 JAPI 前向**（纯 numpy/torch 线性代数）。累计 **≈90 CPU·h / 120 上限**。

---

## 8. 校验（三段，从粗到细）

```bash
# 段 1：清单完整性（每个文件的 sha256 是否与记录一致）
python - <<'PY'
import json, hashlib
m = json.load(open('_release/ASSET_MANIFEST.json', encoding='utf-8'))
bad = 0
for g in ('code','tests','artifacts','docs','reports'):
    for f in m[g]:
        h = hashlib.sha256(open(f['path'],'rb').read()).hexdigest()
        if h != f['sha256']:
            print('MISMATCH', f['path']); bad += 1
print('files', sum(len(m[g]) for g in ('code','tests','artifacts','docs','reports')), 'bad', bad)
PY

# 段 2：划分可重建（受试者 → 折）
python - <<'PY'
import json
d = json.load(open('_release/DATA_SPLITS.json', encoding='utf-8'))
allsub = [s for f in d['folds'].values() for s in f['test_subjects']]
print('slots', len(allsub), 'unique', len(set(allsub)), 'expect 102/102')
PY

# 段 3：结论可重算（随机抽 3 条主结论，重跑其断言）
python -u r72_audit.py     # 内含 126 项逐条重算
```

---

## 9. 口径陷阱（数字对不上时，先查这 8 条）

1. **线程数会改浮点归约顺序**。`--threads` 不同 ⇒ 末位不同 ⇒ 极小的 Δ 会翻符号。**同结论比较必须同线程数**。
2. **折集必须齐 5 折**。曾因某个辅助产物只跑 2 折 → 整表静默退化为 2 折（`se_re` 的 `F` 变小，MDD 变大，判定翻转）。`r72_xdec_ana.py` 现在**只接受 5 折齐备的产物**。
3. **m（比较族大小）必须如实取**。`ALG71` m=40（8 方法 × 5 轴）、`ALG71F` m=12（4 方法 × 3 轴）。R71 曾误用 m=5 ⇒ 多报了一条显著（已撤回）。
4. **`nom` 有两个口径**：每折**选出的最优布局** k=4 = **14.92 px**；**34 候选池平均** = **15.36 px**。与交叉解码器比较必须用后者。
5. **评估侧 2,000 帧 ≠ 测试折全部 2,835 帧**。混用会得到 ±0.3 px 的系统差。
6. **内层模型只训练 60 人**（外层 81 人）。内层读数系统性偏高 0.6–0.7 px，这是嵌套的代价，不是错误。
7. **`energy` 在 k=4 与 `nomopt` 选中同一候选** ⇒ μ 恒为 0，是"退化自比较"，不是"等效"。
8. **打印 0 值不能用 `x or nan`**（0.0 是 falsy）。所有"0 变成 NaN"的怪现象都先查这一条。
9. **百分点差 ≠ 相对变化**：`100(a−b)/R_nominal` vs `100(a−b)/b`。R72 的两个 `pair_*_pp` 实际是后者，
   R77 改到 `XDECANA77.json`（新名 `pair_*_pp` + 旧口径保留为 `pair_*_relpct`）。两套数不可互换。
10. **R77 预处理参数带版本号**（`r77-prep-v1`）。**不得**用新 `mu/sd` 加载旧权重，
    也不得把由此产生的精度变化当成"泄漏的影响"——权重与归一化是一对。
11. **改了 `DISTAL`/`DIRJ` 但主表没变是正常的**：`refine=0` 下这两段不参与主前向
    （`ALGORITHM_MASTER.md` §1.5.2）。

---

## 10. 故障排查

| 症状 | 原因 | 处理 |
|---|---|---|
| `KeyError: '1'`（某折缺失） | 产物只跑了一部分折 | 给全 `--folds 0,1,2,3,4` |
| `len() of unsized object` | 把折均值标量当成数组传给 `re_stats` | 用 `var_within` + `np.var(per_fold)` 自算 `se_re` |
| 长任务"跑完"但没文件 | `(cmd &)` 起的后台进程会静默死亡 | 用受管后台，并查日志尾行是否 `saved` |
| 脚本提前退出、产物半截 | `| head` 截断管道 → SIGPIPE | 不要用 `| head` 截长输出 |
| `alpha=0.001` 全部顶到边界 | 网格最小值太大 | 网格加入 `0.0` |
| `pick_qr` 返回 ≥72 的索引 | QR 主元返回**列号**，p>1 时列号 > 区号 | `col // n_feat` 映射回区号并去重 |
| sklearn 交叉验证报形状错 | `reshape` 顺序错（先 reshape 再 norm） | 见 `cv_alpha` 修正 |

---

## 11. 许可与引用

- **代码**：随仓库提供，用于科研复现。
- **数据**：SLP 原始数据按原许可（非商业科研），**本仓库不转发**。
- **权重**：由上述数据训练，随仓库提供用于复现；再分发请同时遵守数据许可。
- 引用时请指明 **R72 冻结版本**与 `_release/ASSET_MANIFEST.json` 的 `generated` 时间戳。
  引用 R77-A 的修复/接口时，另注明分支 `r77-a-fix` 与相应 commit。

---

## 12. R77-D 复现入口（2026-12-20，标签 `v1.3-r77-delivery`）

R77-A/B/C/D 的修复与复算**全部可离线重跑**，只复用 Gram 内核、逐主体结果与已训练权重，
**不需要重训 JAPI、不需要 GPU、不下载新数据**。总耗时约 **1.5 CPU·h**（IACS 592 s + MLP 位置 239 s + 其余 <200 s）。

### 12.1 一键顺序（每条都可单独跑）

```bash
cd /d/workbuddy-work/56

# (0) 门禁：先确认测试全绿（约 40 s）
python -m pytest p_b/tests -q
# 期望 180 passed

# (1) §2.1 鲁棒约束修复：字典序约束进入搜索 + 参考同集合重算（592 s）
python _evidence/r77c_iacs.py --folds 0,1,2,3,4 --budget 12 --max-calls 300 \
  --out _evidence/r62_out/R77C_IACS_V2.json

# (2) §2.2 BedPress 标准化泄漏修复 + 尺度对照（约 60 s）
python _evidence/r77c_bedpress.py --folds 5 --budget 12 --max-calls 6000 \
  --compare-scale --out _evidence/r62_out/R77C_BEDPRESS_V2.json

# (3) §2.3 统计口径：双族 Holm + 四象限判定 + 配对差方差（约 20 s，零训练）
python _evidence/r77c_stats.py --out _evidence/r62_out/R77C_STATS_V2.json

# (4) §2.3 位置通道专项诊断：三变体 × 5 折 × k=4/8（239 s）
python _evidence/r77c_mlp_pos.py --folds 0,1,2,3,4 --ks 4,8 --epochs 150 \
  --out _evidence/r62_out/R77C_MLP_POS.json

# (5) §4 图表与 Origin 数据（约 10 s；写 _release/FIGDATA77C.json + fig77c/C1–C7.png + fig77c/tables/T1–T9.{csv,tsv}）
python _evidence/r77c_fig.py --render _release/fig77c
```

### 12.2 关键校验点（数字对不上时按序查）

| 检查 | 期望值 | 查什么 |
|---|---|---|
| 约束是否真的进了搜索 | `robust_ls` 与 `robust_ls_uncon` 的 `design_feasible` 必须不同（5/5 vs 0/5） | 若两者相同 ⇒ 约束未生效 |
| 参考是否同集合重算 | `R0_d_nominal` ∈ [14.34,15.37]、`R0_o_nominal` ∈ [15.17,16.22] | 若外层用到设计侧值 ⇒ 跨集合比较 |
| 调用预算 | 每方法 `calls.used ≤ calls.cap`，且 `iacs` 的 `probe_calls` 单列 | 若 `used` 超出 ⇒ 记账错位 |
| 等效与差异可否并存 | `R77C_STATS_V2.json` 中必须存在 `equiv_single=True` 且 `diff_sig=True` 的格子（`L0−L1` 8/12 格） | 若没有 ⇒ 判定逻辑退回旧版 |
| 配对差方差 | `sd_fold_of_paired_diff` ≠ 两模型误差折均值的 SD；`A1−I1` 的 `sd_seed` 必须为 `null` | 若为数值 ⇒ 用了非配对口径 |
| BedPress 尺度 | `layout_identical=True`、最大绝对偏差 ≈3e-9 | 若偏差大 ⇒ 标准化仍泄漏 |
| 位置通道 | 三变体位置效应全 `0.000`；`train_sd_min=0.0`、`n_const_cols>0` | 若非 0 ⇒ 坐标列有方差，机制不同 |

### 12.3 冻结资产不变性（R77-D 未触碰）

`_evidence/r62_out/` 下 R72/R77-B/R77-C 的**历史 JSON 全部保留原样**，R77-D 只新增 `*_V2.json` 与 `R77C_MLP_POS.json`。
`theory/` 字节未改。`p_b/` 除 `tests/test_r77c_methods.py` 追加 9 项外未改。
`_release/FIGDATA72.json`、`FIGDATA77.json` 未改；`FIGDATA77C.json` 升级到 `version="figdata77c-v2"`。

### 12.4 依赖（含"哪些能省"）

| 依赖 | 是否必需 | 说明 |
|---|---|---|
| numpy | **必需** | 全部复算 |
| torch | 仅 (4) MLP 位置诊断需要 | `r77c_iacs.py` / `r77c_joint.py` 已把 `import r77_train` 下沉到函数内，导入与搜索路径不拉 torch |
| scipy | 可选 | `r77c_stats.tost` 优先用 t 分布（权威口径，`dist="t"`）；缺失时退回正态近似并标注 `dist="normal"` |
| matplotlib | 仅 (5) 绘图需要 | 与 R72 的 `tools/plot_paper.py` 一致 |
| SLP 缓存 `_data_staging/R55/slp_cache.npz` | (1)(3)(4) 需要 | 按许可**不入库**；缺失时相关测试 `pytest.skip` |
| BedPress 配置 `_data_staging/R55/bedpress_cfg.npz` | (2) 需要 | 同上 |

**GitHub Actions 的实际环境**：只装 numpy / pytest / h5py / matplotlib ⇒ 测试为
**175 passed / 5 skipped**（3 项 torch 断言 + 2 项数据断言跳过），无失败。
**本地全量环境**：**180 passed**。
