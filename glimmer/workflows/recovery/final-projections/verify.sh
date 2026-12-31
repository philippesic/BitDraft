#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
py=../../../.venv/bin/python
sha256sum -c --quiet pilot.sha256 receipts.sha256
bash pins.sh | cmp - before.log
"$py" -B cost.py | cmp - cost.log
"$py" -B audit.py dense01 | cmp - dense.log
"$py" -B audit.py dense01 live01 | cmp - audit.log
python3 -B recount.py dense01 audit.log | cmp - recount.log
python3 -B tables.py audit.log | cmp - tables.log
"$py" -B marginal.py dense01 live01 | cmp - marginal.log
python3 -B tasks.py | cmp - tasks.log
python3 -B check_report.py
echo FINAL_PROJECTIONS_AUDIT_PASS
