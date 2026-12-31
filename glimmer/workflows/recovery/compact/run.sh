#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
cd "$(dirname "$0")/../../.."
export PYTHONPATH=bitdraft/model CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
src=artifacts/recovery/compact
test_bin=artifacts/recovery/native/tests/bin/test_dflash2_native
out=$(mktemp -d "$src/run-XXXXXXXX")
echo "$out"
budget() {
    local remaining
    remaining=$(python3 artifacts/recovery/astra_remaining.py)
    echo "$remaining"
    python3 -c 'import ast,sys; sys.exit(0 if ast.literal_eval(sys.argv[1])["primary"] >= 10 else 10)' "$remaining"
}
for kind in Q4_K Q6_K; do
    budget
    .venv/bin/python -B "$src/compact.py" "$kind" "$out" > "$out/$kind.log" 2>&1
    "$test_bin" --check-load "$out/w1a8-$kind.gguf" --ngl 0 > "$out/load-$kind.log" 2>&1
    grep -F 'LOAD_OK layers=5 n_embd=6656' "$out/load-$kind.log"
    grep -F 'DFlash W1A8 v2 admitted' "$out/load-$kind.log"
done
budget
.venv/bin/python -B "$src/audit.py" "$out"
.venv/bin/python -B "$src/matched.py" "$out"
"$test_bin" --check-load "$out/matched-Q4_K.gguf" --ngl 0 > "$out/load-matched.log" 2>&1
grep -F 'LOAD_OK layers=5 n_embd=6656' "$out/load-matched.log"
grep -Ei 'type +q4_K: +36 tensors' "$out/load-matched.log"
if grep -Fq 'DFlash W1A8 v2 admitted' "$out/load-matched.log"; then exit 1; fi
for tag in source Q4_K Q6_K; do
    budget
    systemd-run --user --scope --quiet -p MemoryMax=2800M -p MemoryHigh=2300M -p MemorySwapMax=0 .venv/bin/python -B "$src/native.py" "$out" "$tag"
done
budget
