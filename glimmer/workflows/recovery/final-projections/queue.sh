#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
job=$1
name=$2
cap=$3
shift 3
[[ "$job" =~ ^finalproj[0-9]+$ && ! -e "$job.log" && "$name" =~ ^(dense|live)[0-9]+$ && "$cap" =~ ^[0-9]+$ && "$cap" -le 265 ]]
for tag in "$@"; do [[ "$tag" =~ ^(w|g|u|d|gu|gd|ud|gud)$ && ! -e "$name/$tag" ]]; done
export TMPDIR="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 0-2 ../../../.venv/bin/python -B -c "import pilot; pilot.guard($cap+10,idle=False)"
JW=$HOME/.codex/skills/jobwatch/jobwatch.py
python3 "$JW" start --project bitdraft --thread "$CODEX_THREAD_ID" --job "$job" --group gpu --memory 12G \
 --cmd "ulimit -c 0 && umask 077 && export TMPDIR=$PWD CUDA_CACHE_PATH=$PWD/cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LR_CAP=$cap && timeout -k 5 $cap taskset -c 0-2 ../../../.venv/bin/python -Bu pilot.py $name $*" \
 --cwd "$PWD" --log "$PWD/$job.log" --metric 'step=step=([0-9]+)' --milestone 'first@40s:step>=1' --milestone 'pair@85s:step>=12' \
 --poll 5s --stall 50s --deadline "$((cap+15))s" --fail 'Traceback|CUDA error|out of memory' --done RESCUE_PASS --inbox-only
python3 "$JW" wait --job "bitdraft:$job"
