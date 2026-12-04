# G4 签署包｜TASKSPEC v1.5（完整待签件说明）

- 日期：2026-11-23（R11）
- 状态：**`NOT_FROZEN`** — 本文件是待签材料，不是冻结件；`DECISIONS.frozen_protocol_sha256` 仍为 `null`
- 签署标的：`TASKSPEC_v1.md`（v1.5，**合同全文即为待签文件本身**，无需另附副本）
- 本文件不改变合同内容，只做"签什么、怎么验、签了不等于什么"的说明

---

## 一、签署标的（唯一权威值）

```
file      TASKSPEC_v1.md
version   v1.5
sha256    f7e2b131fcd56a9d9540b1d536c13cea9afdd78b14721fc450f5b3e8d3e0db43
bytes     42,486
lines     429
```

自验命令（Windows Git Bash / PowerShell 均可，任选其一）：

```bash
sha256sum TASKSPEC_v1.md
```

```powershell
(Get-FileHash TASKSPEC_v1.md -Algorithm SHA256).Hash.ToLower()
```

期望输出必须**逐字**等于上面的 64 位串。若不等，说明文件被改动，**不要签**，先回来核对。

---

## 二、五处哈希一致性（本轮已核，全部相同）

| # | 位置 | 值 | 一致 |
|---|---|---|---|
| 1 | 磁盘文件 `TASKSPEC_v1.md` | `f7e2b131…db43` | ✅ |
| 2 | `p_b/DECISIONS.json` → `frozen_protocol_candidate.sha256` | 同上 | ✅ |
| 3 | `p_b/CODE_VERSION.json` → `protocol_snapshot.sha256` | 同上 | ✅ |
| 4 | `PROTOCOL_CONFIRMATION_REQUEST_v1.6.md`（内嵌） | 同上 | ✅ |
| 5 | `G4_PROTOCOL_REVIEW_v1.5.md`（内嵌） | 同上 | ✅ |

合同文件最后修改时间：**2026-11-23 21:33:28**。R9/R10/R11 三轮**均未改动合同**（改的是执行代码）。
证据：`_evidence/R11_ADMISSION_2026-11-23.json`。

---

## 三、签下去冻结的是什么（预注册清单）

以下各项在**看到任何 P-B 评价受试者结果之前**固定，签署后不得因结果好看与否而改：

| 项 | 值 | 位置 |
|---|---|---|
| 区域定义 | `iColRegion` 18 区，大小 `[16,12,16,12,12,16,12,12,16,12,12,16,12,12,16,60,45,52]` = 361 | §3 |
| 关键区域阈值 | `THR = 0.10`（区内份额） | §5 |
| 归一化 | 训练侧 `P95` | §6 |
| 截断帧判定 | `max(x_t) ≥ 517.11 kPa` | §5 |
| `>517` 处置 | S0 封顶 / S1 不封顶（双版暴露，不解决） | §5 |
| CVaR 尾部 | 严格序位 `k = ceil(N/10)`，整数运算 `(N+9)//10`；`N<100` → `NaN` | §5 |
| **CVaR 统计总体** | 主 `ACTIVITY_EQUAL`；敏感性 `FRAME_POOLED`（`M4a_pool`） | §5 |
| **零质量约定** | 预测零质量 → `ĈS ≡ 0`（**禁止均匀填充**），`ZFR` 单列 | §5 |
| **节点热度口径** | 主 `ACTIVITY_EQUAL`（记录等权 `h_i`）；帧加权仅敏感性 | §4 |
| 热度归一化 | `h/mean(h)`，仅表示、不改布局；禁止逐区归一化；禁用测试受试者 | §4 |
| 预算 | `k = 18` 节点 | §4 |
| 三臂 | `L_region1`(A) / `L_freq`(B) / `L_freq_matched`(C) | §4 |
| 折数 | LOSO 22 折 | §6 |
| 随机种子 | 20 个预声明 `[11,23,…,211]`；bootstrap 10,000 / seed 20261123 | §6 |
| 判读顺序 | 先 A-vs-B，**须通过**再 B-vs-C；两步皆过才谈 C11 | §9 |
| 降级规则 | 任一步失败 → 诚实降级为 `COVERAGE_BOUND` | §9 |

---

## 四、签署**不**等于什么（避免误读）

1. **不等于放行 P-B**。G2 仍 `PENDING`、G5 仍 `NOT_GRANTED`；三者独立承重，已由合成测试锁定。
2. **不等于认可 G2 的来源**。G4 只冻结协议文本，不涉及三条回复的出处。
3. **不等于授权任何拟合**。真实数据拟合须单独的范围化授权（`tasks/versions/arms` 逐项覆盖）。
4. **不等于接受结论**。签署是对"方法在见结果前已定"的承诺，不是对结果的预背书。
5. **不等于永久有效**。若日后发现原则性错误，须走新版本 + 新哈希，旧哈希作废并留痕。

---

## 五、回签方式

回复一句即可：

```
确认 f7e2b131fcd56a9d9540b1d536c13cea9afdd78b14721fc450f5b3e8d3e0db43
```

收到后执行方会：
1. 把该串写入 `DECISIONS.frozen_protocol_sha256`；
2. 记录 `signature.signature_quote`（原话）、`signed_at`；
3. 重跑 `preflight`——此时 **G4 应转为通过**，但整机仍应 `REFUSED`（只剩 G2/G5）。

第 3 步是一个可验证的断言：**若签署后 preflight 直接放行，说明门禁坏了**。

---

## 六、若您不签

合规的替代只有两条：

- **改协议再签**：指出具体条款，出新版本与新哈希（但按 R8 指令，普通优化已停止，只接受原则性错误）；
- **维持 `NOT_FROZEN`**：则 P-B 永不执行，项目停在准备阶段，已有审计与代码成为可复用的负结果基础。

不存在"先跑再补签"的路径：`run_pb.py` 在解析出 `version/arms` 后立即调用 `preflight.check()`，
`frozen_protocol_sha256` 为空即返回退出码 2，且**在任何文件写入之前**退出。
