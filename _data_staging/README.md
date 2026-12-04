# `_data_staging/` — 数据放置点（**本目录不含数据**）

> 纳入版本控制的**只有**本文件与 `tools/`（重建脚本 + 其说明）。同目录下所有
> `.npz` / `.mat` / `.tar.gz` / `.npy` 都被 `.gitignore` 排除（规则见仓库根 `.gitignore`）。
> 目录名统一为**小写** `_data_staging` —— 这是 R55 之后主线代码的写法，见 §6。

---

## 1. 为什么不上传

| 原因 | 说明 |
|---|---|
| 许可是**第三方非商业科研**授权 | 再分发需单独许可，本项目未取得 |
| 体积 | 本地 staging 约 **1.3 GB**，交付面只应有代码与结果 |
| 非本项目产出 | 数据不是本项目的资产，无权转授 |

同一条原则写在 `REPRODUCIBILITY.md` §1 与 `LIMITATIONS_AND_FAILURES.md` §8。

## 2. 三类数据，只有一类是主线

| 目录 | 用途 | 主线？ |
|---|---|---|
| `R55/slp_cache.npz` | **压力 → 14 关节**主任务（JAPI 的全部数字来自这里） | ✅ **是** |
| `D1_ZENODO_4607289/` | 触觉阵列（725 sensel）早期路线，AATS / `p_b/` 协议用 | ❌ 早期路线 |
| `R55/BedPress/`、`R55/SLP3D/`、`R58/` | 外部对照与 3D 拟合派生（R55–R58 探索） | ❌ 已归档 |

## 3. 主线唯一入口

```
<ROOT>/_data_staging/R55/slp_cache.npz
```

- 字节数：**30,194,068**
- sha256：`_release/DATA_SPLITS.json` 的 `data_sha256`（前缀 `f1d9708870ee…`）
- 校验：`python tools/verify_release.py --data`

**R55 之后没有任何脚本读原始视频或 tar 包**，只读这一个 npz。

### 3.1 缓存契约（与 `_evidence/r55_data.py` 一致）

| 键 | 形状 | 类型 | 含义 |
|---|---|---|---|
| `P` | (13770, 192, 84) | uint8 | 压力图原始计数 |
| `J` | (13770, 14, 2) | float16 | 14 关节在栅格上的 `(col, row)` |
| `V` | (13770, 14) | uint8 | 该关节是否在视野内（1/0） |
| `sid` | (13770,) | int16 | 受试者号 1–102（**折划分的唯一依据**） |
| `cov` | (13770,) | uint8 | 覆盖条件编号（0=uncover 1=cover1 2=cover2） |
| `frm` | (13770,) | uint8 | 帧号 0–44 |
| `site` | (13770,) | uint8 | 采集站点（0=danaLab；simLab 无 PMarray，不入选） |

输入标度由代码现算，**不要预先归一化**：

```python
x = np.log1p(P.astype(np.float32)) / np.log1p(64.0)   # r55_data.SLP.__init__
mu, sd = float(x.mean()), float(x.std())
```

误差单位 `DIAG = 209.57`（栅格对角线像素数）。

> 键名不同就改 `_evidence/r55_data.py` 的 `SLP.__init__` 那 7 行。
> **不要**改归一化常数或 `DIAG` —— 全部已发布数字都建立在这两个数上。

## 4. 获取与重建

1. **SLP v2022 压力子集**（102 人 × 45 帧 × 3 档 = 13,770 帧；有效唯一 4,590）：按数据集官方渠道
   申请，遵守**非商业科研**条款。本项目不提供镜像，也不提供转换后的副本。
2. 用 `_data_staging/tools/r32_slp_cache.py` 转成 §3.1 契约，存为 `_data_staging/R55/slp_cache.npz`。
   该脚本原属**项目 55 的 `analysis/r32_slp_cache.py`**，本项目只读复制了它产出的 npz；
   R74 已把脚本**逐字节**搬入本仓库（sha256 `18cb0a5a…`），跑法见 `tools/README.md`。
   交付缺口 **D1 已关闭**。
3. 校验：`python tools/verify_release.py --data`

> **重建已验证**（2026-12-04）：按上述命令重建后，7 个数组与仓库现值**逐元素一致**。
> 但 npz 的 sha256 会不同（`21eb6963…` vs 记录的 `f1d97088…`）——`np.savez_compressed`
> 的字节输出依赖 NumPy / zlib 版本。**判断数据是否同一份请看数组，不要只看哈希**；
> 哈希只用于确认"你手上这个文件是不是主线当年那一个"。详见 `tools/README.md` §4。

若 sha256 不符但键与形状正确，可照 `_release/DATA_SPLITS.json` 对齐折划分，
但**不要**声称复现了本文档的数字——数据版本不同，数字不可比。

### 4.1 早期路线与对照数据（非必需）

| 数据 | 来源 | 许可 | 本地字节 | 备注 |
|---|---|---|---|---|
| 触觉阵列 `dataset.mat` | Zenodo `10.5281/zenodo.4607289` | CC BY 4.0 | 49,542,130（md5 `b1c5d467036bbc71cb9f900ad2588b89`） | 725 sensel，361 有效。**仅早期 AATS 路线使用** |
| BedPress 13 分片 | Zenodo `10.5281/zenodo.21714898` | CC BY 4.0 | 合计 ≈ 687 MB | 13 人 × 5 床垫 × 2,015 帧；`r55_bedpress.py` 转 `bedpress_cache.npz` |
| SLP-3Dfits | 随 SLP 提供 | 同 SLP | ≈ 462 MB | 深度 102×45×128×54、重建压力 102×45×64×27 |

这三项**不参与任何被引用的主线数字**，缺失不影响 `RUNBOOK.sh` 的主路径。

## 5. 没有数据时能做什么

| 能做 | 不能做 |
|---|---|
| `python tools/verify_release.py`（校验全部交付文件 sha256） | 跑任何评估脚本 |
| `pytest p_b/tests -q`（120 项协议测试，不读数据） | 复现任何精度数字 |
| 读 `_release/FIGDATA72.json` 直接重画 F1–F9 | 生成新的图表数据 |
| `python -m py_compile _evidence/r7*.py` | — |

## 6. 大小写陷阱（Linux 用户必读）

历史上两类数据用了不同大小写的目录名：

| 代码里的写法 | 出现在 |
|---|---|
| `_data_staging`（小写） | `r55_data.py`、`r55_bedpress.py`、R55 之后全部主线脚本 |
| `_DATA_STAGING`（大写） | `p_b/exp_core.py`、`p_b/preflight.py`、`p_b/run_pb.py`、`audit_mat*.py`（早期触觉路线） |

Windows / macOS 默认文件系统不区分大小写，所以本地一直没暴露问题；**Linux 会分裂成两个目录**。

交付时已统一为**小写** `_data_staging/`。Linux 上若要跑早期 `p_b/` 路线，请建软链：

```bash
ln -s _data_staging _DATA_STAGING
```

`p_b/` 是 SEALED 协议，**不要为了改路径去动它**。
