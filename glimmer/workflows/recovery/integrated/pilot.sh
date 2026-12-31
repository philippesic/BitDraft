#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
out=$1
mode=$2
shift 2
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv
if [[ $mode == graph ]]; then
    ../../../.venv/bin/python -Bu graph.py "$out" "$@"
else
    ../../../.venv/bin/python -Bu bench.py "$out" run "$@"
fi
echo INTEGRATED_PASS
