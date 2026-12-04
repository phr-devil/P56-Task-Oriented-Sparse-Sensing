"""R14 扩权门禁（E1/E2/E3）。与 `preflight.py` **分立**，不修改 R12 的 S0 授权记录。

为什么另开一个文件而不是改 `preflight.py`：
  `preflight.py` 里的 G5 分支记录的是 R12 对 S0 三臂的授权。若把 S3/dopt 塞进同一个
  `g5.scope`，那么"S0 是靠什么被放行的"这一历史事实就被改写了——审计时无法区分
  "当初就授权了 S3" 与 "后来补授权的"。故本模块只**读** `g5`（历史），只**认**
  `g5_expansion`（R14），两者互不覆盖。

它检查的五件事（任一不满足 → 退出码 2，不写任何文件）：
  1. 协议未被改动：`TASKSPEC_v1.md` 的 sha256 仍等于 `frozen_protocol_sha256`
  2. 数据未被改动：`dataset.mat` md5 等于 `EXPECTED_MD5`
  3. 扩权块存在、`status=GRANTED`、`raw_quote` 为作者原文（≥12 字符）
  4. 本次 `version` 与 `arms` 被 `scope` 逐项覆盖（不允许"笼统授权"）
  5. 同名 run 不得重复执行（防止用重跑覆盖既有证据）

用法：
    python p_b/exp_gate.py --version S3 --arms region1,freq,freq_matched --run EXP_E2_S3_20261124
    python p_b/exp_gate.py --selftest      # 合成用例，不读数据
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DECISIONS = HERE / "DECISIONS.json"
TASKSPEC = ROOT / "TASKSPEC_v1.md"
MAT = ROOT / "_DATA_STAGING" / "D1_ZENODO_4607289" / "dataset.mat"
EXPECTED_MD5 = "b1c5d467036bbc71cb9f900ad2588b89"
ALLOWED_ARMS = ("region1", "freq", "freq_matched", "dopt")
ALLOWED_VERSIONS = ("S0", "S3")
LABEL = "EXPLORATORY_POST_HOC_AUTHORIZED_2026-11-24"
MIN_QUOTE = 12


def sha256_of(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def md5_of(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def evaluate(decisions: dict, protocol_sha: str | None, data_md5: str | None,
             version: str, arms: list[str], run_name: str | None = None) -> list[str]:
    """纯函数：返回阻塞项；空列表 = 放行。"""
    fails: list[str] = []

    freeze = decisions.get("frozen_protocol_sha256")
    if not freeze:
        fails.append("G4：DECISIONS 缺 frozen_protocol_sha256")
    elif protocol_sha is None:
        fails.append("G4：TASKSPEC_v1.md 缺失")
    elif protocol_sha != freeze:
        fails.append(f"G4：协议哈希不匹配（现 {protocol_sha[:16]}… ≠ 冻结 {freeze[:16]}…）"
                     "——扩权不允许顺手改协议")

    if data_md5 is None:
        fails.append("G1：dataset.mat 缺失")
    elif data_md5 != EXPECTED_MD5:
        fails.append(f"G1：数据 md5 不匹配（{data_md5}）")

    ex = decisions.get("g5_expansion") or {}
    if str(ex.get("status", "")).upper() != "GRANTED":
        fails.append(f"G5-EXP：未扩权（status={ex.get('status')!r}）")
        return fails

    q = str(ex.get("raw_quote", "")).strip()
    if len(q) < MIN_QUOTE:
        fails.append(f"G5-EXP：raw_quote 过短（{len(q)} 字符 < {MIN_QUOTE}），不接受执行方转述")
    if not str(ex.get("granted_at", "")).strip():
        fails.append("G5-EXP：缺 granted_at")

    scope = ex.get("scope") or {}
    versions = [str(v) for v in (scope.get("versions") or [])]
    arm_list = [str(a) for a in (scope.get("arms") or [])]
    if version not in versions:
        fails.append(f"G5-EXP：版本 {version} 不在授权内（{versions}）")
    missing = [a for a in arms if a not in arm_list]
    if missing:
        fails.append(f"G5-EXP：臂 {missing} 不在授权内（{arm_list}）")
    bad = [a for a in arms if a not in ALLOWED_ARMS]
    if bad:
        fails.append(f"G5-EXP：臂 {bad} 不在本项目的 R14 白名单内（{list(ALLOWED_ARMS)}）")
    if version not in ALLOWED_VERSIONS:
        fails.append(f"G5-EXP：版本 {version} 不在白名单内（{list(ALLOWED_VERSIONS)}）")

    if run_name:
        done = [str(r) for r in (ex.get("executed_runs") or [])]
        if any(run_name in r for r in done):
            fails.append(f"G5-EXP：run {run_name} 已登记为执行过；重跑会覆盖既有证据")
    return fails


def check(version: str, arms: list[str], run_name: str | None = None) -> list[str]:
    decisions = json.loads(DECISIONS.read_text(encoding="utf-8")) if DECISIONS.exists() else {}
    proto = sha256_of(TASKSPEC) if TASKSPEC.exists() else None
    md5 = md5_of(MAT) if MAT.exists() else None
    return evaluate(decisions, proto, md5, version, arms, run_name)


def selftest() -> int:
    """合成用例：证明五个检查各自承重（含阳性对照，避免"永远拒绝"也能通过）。"""
    SHA, MD5 = "a" * 64, EXPECTED_MD5
    base = {"frozen_protocol_sha256": SHA,
            "g5_expansion": {"status": "GRANTED", "raw_quote": "synthetic author quote for expansion",
                             "granted_at": "2026-11-24",
                             "scope": {"versions": ["S0", "S3"],
                                       "arms": list(ALLOWED_ARMS)},
                             "executed_runs": []}}

    def d(**over):
        x = json.loads(json.dumps(base))
        x["g5_expansion"].update(over)
        return x

    cases = [
        ("E2 放行（S3 三臂）", d(), SHA, MD5, "S3", ["region1", "freq", "freq_matched"], None, False),
        ("E1 放行（S0 四臂）", d(), SHA, MD5, "S0", list(ALLOWED_ARMS), None, False),
        ("E3 放行（S0 四臂）", d(), SHA, MD5, "S0", list(ALLOWED_ARMS), None, False),
        ("协议被改", d(), "b" * 64, MD5, "S3", ["region1"], None, True),
        ("数据不符", d(), SHA, "0" * 32, "S3", ["region1"], None, True),
        ("未扩权", {**base, "g5_expansion": {**base["g5_expansion"], "status": "PENDING"}},
         SHA, MD5, "S3", ["region1"], None, True),
        ("quote 为空", d(raw_quote="  "), SHA, MD5, "S3", ["region1"], None, True),
        ("S1 未被授权（只在 S0/S3）", d(), SHA, MD5, "S1", ["region1"], None, True),
        ("新臂 s_tail 未授权", d(), SHA, MD5, "S0", ["region1", "s_tail"], None, True),
        ("重复执行同名 run", d(executed_runs=["_runs/EXP_E2_S3_20261124"]),
         SHA, MD5, "S3", ["region1"], "EXP_E2_S3_20261124", True),
    ]
    ok = True
    print("R14 扩权门禁自测（合成输入）")
    for name, dec, psha, md5, ver, arms, run, expect_fail in cases:
        fails = evaluate(dec, psha, md5, ver, arms, run)
        good = bool(fails) == expect_fail
        ok = ok and good
        print(f"  {'OK ' if good else 'FAIL'} {name:<28} {'REFUSED' if fails else 'PASSED'}"
              f"  {'; '.join(fails)[:90] if fails else ''}")
    print(f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main() -> int:
    if "--selftest" in sys.argv:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--run", default=None)
    a = ap.parse_args()
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    fails = check(a.version, arms, a.run)
    if fails:
        print("EXP-GATE: REFUSED — 未执行")
        for f in fails:
            print("  -", f)
        return 2
    print(f"EXP-GATE: PASSED  version={a.version} arms={arms} label={LABEL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
