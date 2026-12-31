#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
JW=$HOME/.codex/skills/jobwatch/jobwatch.py
python3 "$JW" start --job "$1" --project bitdraft --thread "$CODEX_THREAD_ID" --group default --memory 12G --cmd "bash build.sh" --cwd "$PWD" --log "$PWD/$1.log" --metric 'step=\[([0-9]+)/' --done BUILT_INTEGRATED --fail 'FAILED:|fatal error:' --stall 5m --deadline 50m --inbox-only
python3 "$JW" wait --job "bitdraft:$1"
