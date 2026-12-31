#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" TMPDIR=$PWD OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=../../../.venv/bin/python
sha256sum -c --quiet receipts.sha256 pilot.sha256
(cd ../first-miss && sha256sum -c --quiet receipts.sha256 dependencies.sha256)
"$py" -B ../raw-head-live/pins.py | cmp - before.log
cmp before.log after.log
"$py" -B combine.py | cmp - combine.log
"$py" -B analyze.py dense02 | cmp - dense.log
"$py" -B analyze.py dense02 live01 | cmp - analysis.log
"$py" -B table.py dense02 live01 | cmp - table.log
"$py" -B overlap.py dense02 | cmp - overlap.log
python3 -B tasks.py | cmp - tasks.log
echo LAYER_RESCUE_AUDIT_PASS
