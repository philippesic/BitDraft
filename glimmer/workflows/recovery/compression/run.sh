#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES="" MALLOC_ARENA_MAX=2 PYTHONDONTWRITEBYTECODE=1
out=artifacts/recovery/compression
if [ "$#" = 0 ]; then
    set -- assets bf16 w1a4 reload4 native4 wide4 w1a8 reload8 native8 wide8 audit
fi
for step in "$@"; do
    if [[ ${CHECK_ASTRA:-0} = 1 ]]; then
        remaining=$(python3 artifacts/recovery/astra_remaining.py)
        echo "$remaining"
        python3 -c 'import ast,sys; sys.exit(0 if ast.literal_eval(sys.argv[1])["primary"]>=10 else 10)' "$remaining"
    fi
    case "$step" in
        assets|audit) command=(artifacts.recovery.compression."$step") ;;
        bf16|w1a4|w1a8|reload4|reload8) command=(artifacts.recovery.compression.control "$step") ;;
        native4|native8) command=(artifacts.recovery.compression.native "w1a${step: -1}") ;;
        wide4|wide8) command=(artifacts.recovery.compression.native "w1a${step: -1}" --wide) ;;
        *) echo "Unknown control step $step" >&2; exit 2 ;;
    esac
    .venv/bin/python -m "${command[@]}" 2>&1 | tee "$out/$step.log"
done
