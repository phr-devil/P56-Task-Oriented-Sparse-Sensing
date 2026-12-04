#!/usr/bin/env bash
# R72 RUNBOOK — 最短复现路径（CPU，零训练）
# 前置：python 3.13 + numpy/torch；数据在 _data_staging/R55/slp_cache.npz；
#       权重在 _evidence/r62_out/（见 _release/MODEL_INDEX.json）。
set -e
cd "$(dirname "$0")/../_evidence"

# 0) 门禁（必须先过）
python -m py_compile r7*.py && (cd ../ && pytest p_b/tests -q)
python - <<'PY'
import hashlib;print(hashlib.sha256(open('../p_b/protocol.py','rb').read()).hexdigest())
PY

# 1) 候选池与两端标称（R69）—— 若已有 E69_f*.json 可跳过
#    python r69_eval.py --folds 0 --ks 4,8,12,16 --threads 5

# 2) DiffRob 终验 / 四类扰动 / 真实失效（R71；每折 408/112/102 次前向）
for f in 0 1 2 3 4; do python -u r71_final.py --fold $f --k 4 --threads 5; done
for f in 0 1 2 3 4; do python -u r71_pert.py  --fold $f --threads 4;     done
for f in 0 1 2 3 4; do python -u r71_fail.py  --fold $f --threads 4;     done

# 3) 汇总（零前向）
python -u r71_alg.py && python -u r71_alg4.py && python -u r71_stat.py
python -u r71_pert_ana.py && python -u r71_design.py

# 4) R72 交叉解码器（零 JAPI 前向，纯线性代数，约 5 分钟）
python -u r72_xdec.py --folds 0,1,2,3,4 --ks 4,8,12 --feats mean
python -u r72_xdec.py --folds 0,1,2,3,4 --ks 4,8,12 --feats rich
python -u r72_xdec_ana.py

# 5) R72 终审与口径纠正
python -u r72_restat.py && python -u r72_audit.py

# 6) 资产清单（重新生成 sha256）
python -u r72_pack.py
