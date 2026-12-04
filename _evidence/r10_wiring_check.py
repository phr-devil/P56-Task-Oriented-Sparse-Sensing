"""R10 准入前静态核查（不读数据、不拟合、不执行 P-B）

回答四个问题，且每个都用可复算的文本/哈希证据支撑：
  1. S3 的帧级去截断到底接上没有（修正前是"假敏感性"）；
  2. G4 待签哈希在四个位置是否同一个值（合同/登记/代码快照/待签件）；
  3. G2 是否仍为 PENDING，且未出现任何伪造证据文件；
  4. 门禁仍拒绝。
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p_b"))

import preflight as PF  # noqa: E402

PRE = (ROOT / "p_b" / "preflight.py").read_text(encoding="utf-8")
PROTO = (ROOT / "p_b" / "protocol.py").read_text(encoding="utf-8")
RUN = (ROOT / "p_b" / "run_pb.py").read_text(encoding="utf-8")
TPROTO = (ROOT / "p_b" / "tests" / "test_protocol.py").read_text(encoding="utf-8")
STATE = (ROOT / "STATE.md").read_text(encoding="utf-8")
G2DOC = (ROOT / "G2_ADMISSION_CHECK_2026-11-23.md").read_text(encoding="utf-8")
REQ = (ROOT / "PROTOCOL_CONFIRMATION_REQUEST_v1.6.md").read_text(encoding="utf-8")
DEC = json.loads((ROOT / "p_b" / "DECISIONS.json").read_text(encoding="utf-8"))
CV = json.loads((ROOT / "p_b" / "CODE_VERSION.json").read_text(encoding="utf-8"))
SPEC_SHA = hashlib.sha256((ROOT / "TASKSPEC_v1.md").read_bytes()).hexdigest()

results: list[dict] = []


def check(name: str, ok: bool, detail: str) -> None:
    results.append({"check": name, "ok": bool(ok), "detail": detail})


# ---------------- 1. S3 接线 ----------------
check("protocol 定义 frames_within_cap", "def frames_within_cap(" in PROTO, "S3 掩码算子")
check("run_pb 消费 drop_clipped_frames",
      'cfgv["drop_clipped_frames"]' in RUN and "P.frames_within_cap(xa)" in RUN,
      "修正前：该键只在 VERSIONS 里，无人读取 → S3 静默等于 S0")
check("S3 掩码同时作用于输入与目标",
      "xa[:, keep_frames[s][k]]" in RUN and "xa_te = xa_te[:, m]" in RUN,
      "训练矩阵与测试记录用同一掩码，避免 x/y 不同帧")
check("S3 统计落盘", '"s3_frame_filter": s3_stat' in RUN, "manifest.json")
check("S3 行为单测在场",
      "def test_single_clipped_sensel_drops_whole_frame(" in TPROTO
      and "def test_only_s3_enables_frame_filter(" in TPROTO,
      "test_protocol.TestS3FrameFilter")

# ---------------- 2. G4 四点同哈希 ----------------
cand = (DEC.get("frozen_protocol_candidate") or {}).get("sha256")
snap = (CV.get("protocol_snapshot") or {}).get("sha256")
check("合同哈希 = DECISIONS 候选", SPEC_SHA == cand, f"{SPEC_SHA[:16]}… vs {str(cand)[:16]}…")
check("合同哈希 = CODE_VERSION 快照", SPEC_SHA == snap, f"{SPEC_SHA[:16]}… vs {str(snap)[:16]}…")
check("待签件内嵌哈希 = 磁盘真实哈希", SPEC_SHA in REQ, "PROTOCOL_CONFIRMATION_REQUEST_v1.6.md")
# R12：原为"未提前冻结"（时间点快照）。授权后必然失败且变成噪声。改为不变量。
SIGNED_SHA = "f7e2b131fcd56a9d9540b1d536c13cea9afdd78b14721fc450f5b3e8d3e0db43"
_fr = DEC.get("frozen_protocol_sha256")
check("G4 冻结位自洽（未冻结，或 = 签署常量 = 磁盘）",
      _fr is None or (_fr == SIGNED_SHA == SPEC_SHA),
      "null" if _fr is None else f"{str(_fr)[:16]}…")

# ---------------- 3. G2 状态自洽且无伪造 ----------------
line = next((l for l in STATE.splitlines() if "AUTHOR_CHOICE_PROVENANCE" in l), "")
_waived = PF.AUTH_WAIVED in line
check("STATE 来源行处于合法状态",
      _waived or PF.AUTH_PENDING in line or "HOST_AUTHENTICATED" in line,
      (line or "<缺行>")[:70])
g2dir = ROOT / "_evidence" / "g2"
check("未创建任何 G2 证据文件（无伪造）", not g2dir.exists(),
      f"_evidence/g2 存在={g2dir.exists()}")
check("G2 文档写明本环境不具备认证能力",
      "本环境**不具备**真实宿主认证能力" in G2DOC and "防篡改" in G2DOC,
      "G2_ADMISSION_CHECK §7")
# 原为"豁免必须未启用"。R12 起改为：**若启用，必须通过受限豁免校验**（含 HOST 自称即拒）。
_w = (DEC.get("g2") or {}).get("waiver") or {}
check("G2 豁免若启用则必须通过受限校验",
      not _w or not PF.validate_g2_waiver(DEC),
      f"waiver.status={_w.get('status')!r}")

# ---------------- 4. 门禁结论必须与登记状态严格对应（防止自设放行） ----------------
fails = PF.check(version="S0", arms=("region1", "freq", "freq_matched"))
_expected_block = (
    (_fr != SPEC_SHA)
    or str((DEC.get("g5") or {}).get("status", "")).upper() != "GRANTED"
    or not (_waived or g2dir.exists())
    or any(str(DEC.get(k, "PENDING")).upper() == "PENDING" for k in ("o1", "o2", "o3"))
)
check("门禁结论与登记状态严格对应（无自设放行）",
      (_expected_block and len(fails) > 0) or ((not _expected_block) and len(fails) == 0),
      f"应有阻塞={_expected_block}, 实际阻塞={len(fails)}")

n_ok = sum(1 for r in results if r["ok"])
payload = {
    "checked_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
    "spec_sha256": SPEC_SHA,
    "n_checks": len(results),
    "n_ok": n_ok,
    "all_ok": n_ok == len(results),
    "checks": results,
}
out = ROOT / "_evidence" / "R10_WIRING_2026-11-23.json"
out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"{'OK' if payload['all_ok'] else 'FAIL':<5} {'检查':<40} 详情")
for r in results:
    print(f"{'OK' if r['ok'] else 'FAIL':<5} {r['check']:<40} {r['detail']}")
print(f"\n{n_ok}/{len(results)} 通过 -> {out.name}")
sys.exit(0 if payload["all_ok"] else 1)
