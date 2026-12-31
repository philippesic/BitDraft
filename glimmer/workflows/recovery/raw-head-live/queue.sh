#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
name=$1
[[ "$name" =~ ^rawlive[a-z0-9]+$ && ! -e "$name" && ! -e "$name.log" ]]
JW=$HOME/.codex/skills/jobwatch/jobwatch.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
../../../.venv/bin/python -B live.py test "$name"
../../../.venv/bin/python -B -c 'import live; live.guard(340)'
python3 "$JW" start --project bitdraft --thread "$CODEX_THREAD_ID" --job "$name" --group gpu --memory 18G \
 --cmd "ulimit -c 0 && umask 077 && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 && timeout -k 5 330 ../../../.venv/bin/python -Bu live.py run $name" \
 --cwd "$PWD" --log "$PWD/$name.log" --metric 'step=step=([0-9]+)' --milestone 'first@60s:step>=1' --milestone 'forward@165s:step>=36' \
 --stall 60s --deadline 345s --fail 'Traceback|CUDA error|out of memory' --done RAW_HEAD_PASS --inbox-only
python3 "$JW" wait --job "bitdraft:$name"
