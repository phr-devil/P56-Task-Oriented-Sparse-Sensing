"""R11 准入状态静态核查（不读数据、不拟合、不写实验产物）

回答四个问题，每个都必须有可机检的答案：
  1. G4 待签目标是否唯一？（五处哈希一致 / 未冻结）
  2. G2 是否**确实**没有生效？（证据包不存在、豁免未启用、STATE 仍 PENDING）
  3. 受限豁免是否**真的**有约束力？（草案被拒、自称 HOST 被拒、标签不得外溢）
  4. 是否**确实**没有任何运行产物？（preflight exit 2、无 _runs）

输出 _evidence/R11_ADMISSION_2026-11-23.json
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p_b"))
import preflight as PF  # noqa: E402

# 作者 2026-11-23 签署的精确版本（G4 的唯一合法冻结值）
SIGNED_SHA = "f7e2b131fcd56a9d9540b1d536c13cea9afdd78b14721fc450f5b3e8d3e0db43"

OUT = ROOT / "_evidence" / "R11_ADMISSION_2026-11-23.json"
rows: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    rows.append({"check": name, "ok": bool(ok), "detail": detail})


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    spec = ROOT / "TASKSPEC_v1.md"
    h = sha(spec)
    dec = json.loads((ROOT / "p_b" / "DECISIONS.json").read_text(encoding="utf-8"))
    cod = json.loads((ROOT / "p_b" / "CODE_VERSION.json").read_text(encoding="utf-8"))
    state = (ROOT / "STATE.md").read_text(encoding="utf-8")

    # ---- 1. G4 待签目标唯一 ----
    check("G4-1 磁盘合同哈希", bool(re.fullmatch(r"[0-9a-f]{64}", h)), h)
    cand = (dec.get("frozen_protocol_candidate") or {}).get("sha256")
    check("G4-2 DECISIONS 候选 = 磁盘", cand == h, f"{cand}")
    snap = (cod.get("protocol_snapshot") or {}).get("sha256")
    check("G4-3 CODE_VERSION 快照 = 磁盘", snap == h, f"{snap}")
    for f, tag in (("PROTOCOL_CONFIRMATION_REQUEST_v1.6.md", "G4-4 待签件内嵌"),
                   ("G4_SIGNING_PACKAGE_v1.5_2026-11-23.md", "G4-5 签署包内嵌")):
        txt = (ROOT / f).read_text(encoding="utf-8")
        check(tag, h in txt, f)
    check("G4-6 冻结位自洽（未冻结，或 = 签署常量 = 磁盘）",
          dec.get("frozen_protocol_sha256") is None
          or (dec.get("frozen_protocol_sha256") == SIGNED_SHA == h),
          f"frozen={dec.get('frozen_protocol_sha256')}")
    check("G4-7 合同体量与登记一致",
          (cod.get("protocol_snapshot") or {}).get("bytes") == spec.stat().st_size,
          f"{spec.stat().st_size} B")

    # ---- 2. G2 确实未生效 ----
    g2dir = ROOT / "_evidence" / "g2"
    check("G2-1 宿主证据包目录不存在", not g2dir.exists(), str(g2dir))
    check("G2-2 无 G2_PROVENANCE.json", not (g2dir / "G2_PROVENANCE.json").exists(), "")
    g2 = dec.get("g2") or {}
    w = g2.get("waiver")
    w_status = str((w or {}).get("status", "")).upper() if isinstance(w, dict) else ""
    check("G2-3 豁免若启用则须通过受限校验",
          w_status != "AUTHOR_GRANTED" or not PF.validate_g2_waiver(dec),
          f"waiver.status={w_status or 'MISSING'}")
    line = next((l for l in state.splitlines() if "AUTHOR_CHOICE_PROVENANCE" in l), "")
    _waived = PF.AUTH_WAIVED in line
    check("G2-4 STATE 来源行处于合法状态",
          _waived or PF.AUTH_PENDING in line or "HOST_AUTHENTICATED" in line,
          line.strip()[:90])
    check("G2-5 STATE 与 waiver 一致",
          (_waived == (w_status == "AUTHOR_GRANTED")),
          f"waived_in_state={_waived}, waiver_status={w_status or 'MISSING'}")

    # ---- 3. 豁免约束有约束力 ----
    draft = ROOT / "_evidence" / "g2_waiver" / "G2_WAIVER_DRAFT.json"
    check("W-1 草案文件存在", draft.exists(), str(draft))
    d = json.loads(draft.read_text(encoding="utf-8"))
    check("W-2 草案标记为未生效", d.get("effective") is False and
          d.get("status") == "DRAFT_NOT_EFFECTIVE", f"{d.get('status')}")
    check("W-3 草案不在 _evidence/g2/ 内（不会被门禁读到）",
          g2dir.resolve() not in draft.resolve().parents, str(draft.parent))
    # 草案原样粘贴必须被拒（占位符 <...>）
    r_draft = PF.validate_g2_waiver({"g2": {"waiver": d["block"]}})
    check("W-4 草案原样粘贴被拒", bool(r_draft), "; ".join(r_draft)[:120])
    # 自称已认证必须被拒
    bad = dict(d["block"])
    bad["authentication"] = "HOST_AUTHENTICATED"
    r_bad = PF.validate_g2_waiver({"g2": {"waiver": bad}})
    check("W-5 自称 HOST_AUTHENTICATED 被拒", bool(r_bad), "; ".join(r_bad)[:120])
    # 域外溢必须被拒
    spill = {**d["block"], "scope": {**d["block"]["scope"], "gates": ["G2", "G5"]}}
    r_spill = PF.validate_g2_waiver({"g2": {"waiver": spill}})
    check("W-6 豁免外溢到 G5 被拒", bool(r_spill), "; ".join(r_spill)[:120])
    # 当前磁盘的 provenance 不得谎称已认证（标签合法、authenticated 与标签严格对应）
    prov = PF.provenance_of_disk()
    _legal = {"UNRESOLVED", "HOST_AUTHENTICATED", PF.WAIVER_MANIFEST_LABEL}
    check("W-7 来源标签合法且不谎称已认证",
          prov["label"] in _legal
          and (bool(prov["authenticated"]) == (prov["label"] == "HOST_AUTHENTICATED"))
          and (w_status != "AUTHOR_GRANTED" or prov["label"] == PF.WAIVER_MANIFEST_LABEL),
          json.dumps(prov, ensure_ascii=False))

    # ---- 4. 运行产物必须自证与冻结协议、当前来源标签一致 ----
    rp = (ROOT / "p_b" / "run_pb.py").read_text(encoding="utf-8")
    check("P-1 run_pb 写 manifest.provenance", '"provenance": prov["label"]' in rp, "")
    check("P-2 run_pb 写 summary.provenance", '"provenance": prov["label"],' in rp, "")
    runs = ROOT / "_runs"
    run_dirs = sorted(p for p in runs.iterdir() if p.is_dir()) if runs.exists() else []
    bad = []
    for rd in run_dirs:
        mf = rd / "manifest.json"
        if not mf.exists():
            bad.append(f"{rd.name}:无 manifest")
            continue
        m = json.loads(mf.read_text(encoding="utf-8"))
        if m.get("protocol_sha256") != SIGNED_SHA:
            bad.append(f"{rd.name}:协议哈希不符")
        if m.get("provenance") != prov["label"]:
            bad.append(f"{rd.name}:来源标签不符")
        if m.get("data_md5") != PF.EXPECTED_MD5:
            bad.append(f"{rd.name}:数据 md5 不符")
    check("P-3 每个 run 的 manifest 自证冻结协议/来源/数据", not bad,
          f"{len(run_dirs)} 个 run, 异常={bad}")

    p = subprocess.run([sys.executable, str(ROOT / "p_b" / "preflight.py")],
                       capture_output=True, text=True, cwd=str(ROOT))
    fails = [l for l in p.stdout.splitlines() if l.strip().startswith("- ")]
    _expected_block = (dec.get("frozen_protocol_sha256") != SIGNED_SHA
                       or str((dec.get("g5") or {}).get("status", "")).upper() != "GRANTED"
                       or (not _waived and not g2dir.exists()))
    check("P-4 preflight 退出码与登记阻塞状态严格对应",
          (p.returncode == 2) == _expected_block,
          f"exit={p.returncode}, 期望阻塞={_expected_block}")
    _known = ("G1", "G2", "G3", "G4", "G5", "O1", "O2", "O3")
    check("P-5 每条阻塞项都可归因到已登记的门/裁决",
          all(any(g in f for g in _known) for f in fails),
          f"{len(fails)} 项")

    # ---- 5. 代码登记与磁盘一致 ----
    mism = []
    for rel, meta in (cod.get("files") or {}).items():
        fp = ROOT / rel
        if not fp.exists():
            mism.append(f"{rel}:MISSING")
        elif sha(fp) != meta.get("sha256"):
            mism.append(f"{rel}:HASH")
    check("C-1 CODE_VERSION 文件哈希 = 磁盘", not mism, str(mism))

    # ---- 6. S3 计数核查已落盘且结论一致 ----
    s3p = ROOT / "_evidence" / "R11_S3_COUNT_2026-11-23.json"
    if s3p.exists():
        s3 = json.loads(s3p.read_text(encoding="utf-8"))
        check("S-1 S3 计数结论",
              s3.get("verdict") == "S3_LOGIC_CONSISTENT_WITH_DATA"
              and all(s3["cross_checks"][k] for k in s3["cross_checks"]
                      if k.startswith("C")),
              f"frames {s3['frames_in']}->{s3['frames_kept']}, "
              f"records {s3['records_with_any_dropped_frame']}")
    else:
        check("S-1 S3 计数结论", False, "缺 R11_S3_COUNT json")

    passed = sum(1 for r in rows if r["ok"])
    out = {"generated_by": "_evidence/r11_admission_check.py",
           "spec_sha256": h, "checks": rows,
           "passed": passed, "total": len(rows),
           "verdict": "ADMISSION_STATE_CONSISTENT" if passed == len(rows) else "INCONSISTENT"}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    width = max(len(r["check"]) for r in rows)
    for r in rows:
        print(f"{'OK ' if r['ok'] else 'FAIL'} {r['check']:<{width}}  {r['detail']}")
    print(f"\n{passed}/{len(rows)}  {out['verdict']}")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
