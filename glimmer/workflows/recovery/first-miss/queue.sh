#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
job=$1
name=$2
cap=$3
shift 3
[[ "$job" =~ ^firstmiss[0-9]+$ && ! -e "$job.log" && "$name" =~ ^(miss|unary)[0-9]+$ && "$cap" =~ ^[0-9]+$ && "$cap" -le 320 ]]
for tag in "$@"; do [[ "$tag" =~ ^(liveq|livew|q|w|codes|float|clip)$ && ! -e "$name/$tag" ]]; done
export TMPDIR="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
../../../.venv/bin/python -B -c "import run; run.guard($cap+10)"
JW=$HOME/.codex/skills/jobwatch/jobwatch.py
python3 "$JW" start --project bitdraft --thread "$CODEX_THREAD_ID" --job "$job" --group gpu --memory 14G \
 --cmd "ulimit -c 0 && umask 077 && export TMPDIR=$PWD CUDA_CACHE_PATH=$PWD/cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 FM_CAP=$cap && timeout -k 5 $cap taskset -c 0-3 ../../../.venv/bin/python -Bu run.py run $name $*" \
 --cwd "$PWD" --log "$PWD/$job.log" --metric 'step=step=([0-9]+)' --milestone 'first@40s:step>=1' --milestone 'pair@85s:step>=12' \
 --stall 45s --deadline "$((cap+15))s" --fail 'Traceback|CUDA error|out of memory' --done FIRST_MISS_PASS --inbox-only
python3 "$JW" wait --job "bitdraft:$job"
