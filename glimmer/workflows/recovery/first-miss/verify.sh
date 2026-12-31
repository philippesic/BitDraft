#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" CUDA_VISIBLE_DEVICES=""
python_bin=../../../.venv/bin/python
sha256sum --check --quiet dependencies.sha256 receipts.sha256
cmp before.log after.log
"$python_bin" -B gains.py
"$python_bin" -B test.py -v
for tool in metrics scores attribution; do
    "$python_bin" -B "$tool.py" miss02 | cmp - "$tool.log"
done
"$python_bin" -B split.py unary01 | cmp - split.log
echo FIRST_MISS_AUDIT_PASS
