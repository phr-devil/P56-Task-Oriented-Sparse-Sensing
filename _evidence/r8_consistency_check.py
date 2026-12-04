"""R8 静态一致性核查（TASKSPEC v1.5 ↔ 执行代码）

只做文本与常量比对：不读 dataset.mat、不拟合、不写任何实验产物。
用途：G4 冻结前证明"写进合同的数"与"代码里的数"是同一批数，且被撤回的断言
不再以肯定形式出现（只允许出现在撤回/删除线上下文里）。
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p_b"))

import protocol as P  # noqa: E402

SPEC = (ROOT / "TASKSPEC_v1.md").read_text(encoding="utf-8")
PROTO_SRC = (ROOT / "p_b" / "protocol.py").read_text(encoding="utf-8")
RUN_SRC = (ROOT / "p_b" / "run_pb.py").read_text(encoding="utf-8")
TESTS = {p.name: p.read_text(encoding="utf-8")
         for p in sorted((ROOT / "p_b" / "tests").glob("test_*.py"))}
ALL_TESTS = "\n".join(TESTS.values())

results: list[dict] = []


def check(name: str, ok: bool, detail: str) -> None:
    results.append({"check": name, "ok": bool(ok), "detail": detail})


# ---------------- 1. 预注册常量 ----------------
check("预算 K=18", "**k=18**" in SPEC, f"protocol K_BUDGET={P.K_BUDGET}")
check("关键阈值 0.10", "CS_r(t) ≥ 0.10" in SPEC and P.THR_KEY == 0.10, f"THR_KEY={P.THR_KEY}")
check("截断上限 517.11 kPa",
      f"{P.CAP_KPA}" in SPEC and abs(P.CAP_KPA - 517.11) < 1e-9, f"CAP_KPA={P.CAP_KPA}")
check("CVaR alpha 0.90", P.CVAR_ALPHA == 0.90 and "0.90" in SPEC, f"CVAR_ALPHA={P.CVAR_ALPHA}")
check("尾部整数算术 (n+9)//10",
      "(n + 9)//10" in SPEC.replace(" ", "") or "`(n + 9)//10`" in SPEC,
      f"tail_size(100)={P.tail_size(100)}, tail_size(2561)={P.tail_size(2561)}")
check("bootstrap 10,000 / 种子 20261123",
      "10,000" in SPEC and str(P.BOOTSTRAP_SEED) in SPEC
      and P.BOOTSTRAP_N == 10000 and P.BOOTSTRAP_SEED == 20261123,
      f"{P.BOOTSTRAP_N} / {P.BOOTSTRAP_SEED}")
check("20 个预声明种子", len(P.SEEDS_RAND) == 20 and "20 个预声明种子" in SPEC,
      f"len(SEEDS_RAND)={len(P.SEEDS_RAND)}")

# ---------------- 2. 区域几何 ----------------
m = re.search(r"\[16,12,16,12,12,16,12,12,16,12,12,16,12,12,16,60,45,52\]", SPEC)
sizes = [16, 12, 16, 12, 12, 16, 12, 12, 16, 12, 12, 16, 12, 12, 16, 60, 45, 52]
check("18 区大小表一致", bool(m) and sum(sizes) == 361 and len(sizes) == 18,
      f"sum={sum(sizes)}, n={len(sizes)}")
check("有效 sensel 361 / 原始 725", "361" in SPEC and "725" in SPEC, "见 §1 数据模型")
check("记录数 462", "462" in SPEC, "22 受试者 × 21 活动")

# ---------------- 3. Z-10 总体表述 ----------------
cond_act = re.search(r"\| `M4a` \| \*\*ACTIVITY_EQUAL\*\*", SPEC)
cond_pool = re.search(r"\| `M4a_pool` \| \*\*FRAME_POOLED\*\*", SPEC)
check("M4a 主定义 = ACTIVITY_EQUAL",
      bool(cond_act) and P.CVAR_POPULATION_PRIMARY == "ACTIVITY_EQUAL",
      f"protocol={P.CVAR_POPULATION_PRIMARY}")
check("M4a_pool = FRAME_POOLED 敏感性",
      bool(cond_pool) and P.CVAR_POPULATION_SENSITIVITY == "FRAME_POOLED",
      f"protocol={P.CVAR_POPULATION_SENSITIVITY}")

bad_lines = [ln for ln in SPEC.splitlines() if "恒成立" in ln]
unretracted = [ln for ln in bad_lines
               if ("撤回" not in ln) and ("~~" not in ln)]
check("已撤回的 'POOLED ≥ ACT-EQ 恒成立' 只出现在撤回/删除线上下文",
      bool(bad_lines) and not unretracted,
      f"命中 {len(bad_lines)} 行，未加撤回标记 {len(unretracted)} 行")

check("合同明确写出反例方向（POOLED < ACT-EQ）",
      "POOLED < ACT-EQ" in SPEC, "稀释情形")
check("合同明确写出等长不保证相等",
      "等长也不保证相等" in SPEC, "200/200 反例")

# ---------------- 4. Z-11 热度口径 ----------------
check("热度主口径常量", P.HOTNESS_PRIMARY == "ACTIVITY_EQUAL", P.HOTNESS_PRIMARY)
check("热度敏感性常量", P.HOTNESS_SENSITIVITY == "FRAME_WEIGHTED", P.HOTNESS_SENSITIVITY)
check("Jaccard 阈值 0.90 双侧一致",
      abs(P.HOTNESS_SENSITIVITY_MIN_JACCARD - 0.90) < 1e-12
      and "min Jaccard ≥ 0.90" in SPEC,
      f"{P.HOTNESS_SENSITIVITY_MIN_JACCARD}")
check("run_pb 主布局使用 ACT-EQ 热度",
      "train_hotness(cells_tr, mode=P.HOTNESS_PRIMARY)" in RUN_SRC,
      "fold_hotness()")
check("run_pb 不再以 train_scores 作为主布局来源",
      "P.train_scores(" not in RUN_SRC,
      "train_scores 已降为 DEPRECATED 敏感性别名")
check("run_pb 按记录喂入热度（cells_tr 每元素一条记录）",
      "cells_tr = [xa for s in train for (_, xa) in data[s]]" in RUN_SRC,
      "禁止传拼接矩阵")
check("hotness 诊断落盘", "layouts_frame_weighted" in RUN_SRC and "hotness" in RUN_SRC,
      "folds.json")

# ---------------- 5. 合同引用的单测必须真实存在 ----------------
cited = sorted(set(re.findall(r"`(test_[a-z0-9_]+)`", SPEC)))
missing = [t for t in cited if f"def {t}(" not in ALL_TESTS]
check("合同引用的测试名全部存在", not missing, f"引用 {len(cited)} 个；缺 {missing}")
check("已删除的旧测试名不再被引用",
      "test_pooled_dominates_activity_equal" not in SPEC
      and "def test_pooled_dominates_activity_equal(" not in ALL_TESTS,
      "旧断言已随 Z-10 一同移除")

# ---------------- 6. 版本标记 ----------------
check("合同版本标记 v1.5", "REVISION v1.5" in SPEC, "头部块")
check("代码注释指向 v1.5 审查件", "G4_PROTOCOL_REVIEW_v1.5.md" in PROTO_SRC, "protocol.py")
check("合同不自引自身哈希", "sha256 = " not in SPEC, "自引会造成哈希不自洽")

# ---------------- 7. 哈希登记必须等于磁盘真实值 ----------------
import hashlib  # noqa: E402

actual = hashlib.sha256((ROOT / "TASKSPEC_v1.md").read_bytes()).hexdigest()
dec = json.loads((ROOT / "p_b" / "DECISIONS.json").read_text(encoding="utf-8"))
cand = dec.get("frozen_protocol_candidate") or {}
check("DECISIONS 候选哈希 = 磁盘真实哈希", cand.get("sha256") == actual,
      f"{str(cand.get('sha256'))[:16]}… vs {actual[:16]}…")
# R12：原断言是"frozen 必须为 null"（授权前的时间点快照）。授权后它必然失败，会变成噪声并
# 掩盖真正的回归。改为**不变量**：未冻结合法；一旦冻结，必须同时等于作者签署常量与磁盘哈希。
SIGNED_SHA = "f7e2b131fcd56a9d9540b1d536c13cea9afdd78b14721fc450f5b3e8d3e0db43"
_frozen = dec.get("frozen_protocol_sha256")
check("G4 冻结状态自洽（未冻结，或 = 签署常量 = 磁盘）",
      _frozen is None or (_frozen == SIGNED_SHA == actual),
      "null" if _frozen is None else f"{str(_frozen)[:16]}…")
cv = json.loads((ROOT / "p_b" / "CODE_VERSION.json").read_text(encoding="utf-8"))
check("CODE_VERSION 快照哈希 = 磁盘真实哈希",
      (cv.get("protocol_snapshot") or {}).get("sha256") == actual,
      f"{str((cv.get('protocol_snapshot') or {}).get('sha256'))[:16]}…")
check("CODE_VERSION 字节/行数与磁盘一致",
      (cv.get("protocol_snapshot") or {}).get("bytes") == len(SPEC.encode("utf-8"))
      and (cv.get("protocol_snapshot") or {}).get("lines") == len(SPEC.splitlines()),
      f"{len(SPEC.encode('utf-8'))} B / {len(SPEC.splitlines())} 行")

n_ok = sum(1 for r in results if r["ok"])
payload = {
    "checked_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
    "spec_bytes": len(SPEC.encode("utf-8")),
    "spec_lines": len(SPEC.splitlines()),
    "n_checks": len(results),
    "n_ok": n_ok,
    "all_ok": n_ok == len(results),
    "checks": results,
}
out = ROOT / "_evidence" / "R8_CONSISTENCY_2026-11-23.json"
out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"{'OK' if payload['all_ok'] else 'FAIL':<5} {'检查':<48} 详情")
for r in results:
    print(f"{'OK' if r['ok'] else 'FAIL':<5} {r['check']:<48} {r['detail']}")
print(f"\n{n_ok}/{len(results)} 通过 → {out.name}")
sys.exit(0 if payload["all_ok"] else 1)
