#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
py=../../../.venv/bin/python
sha256sum -c --quiet pilot.sha256
"$py" -B audit.py dense01 live01 > audit.log
python3 -B recount.py dense01 audit.log > recount.log
python3 -B tables.py audit.log > tables.log
"$py" -B marginal.py dense01 live01 > marginal.log
python3 -B tasks.py 1373 1375 > tasks.log
cmp <(sed -n '/^total$/,$p' dense.log) <(sed -n '/^total$/,$p' audit.log)
cat tasks.log recount.log
grep '^natural ' audit.log
