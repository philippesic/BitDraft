#!/usr/bin/env bash
set -euo pipefail

# Repeatable small-to-10K Glimmer NVFP4 screen commands (screen-plan -> write -> replay -> verify -> parity).
# Never uses IQ3/IQ2/IQ1 targets. Run GPU stages through jobwatch (pueue group gpu) once official NVFP4 models
# and restored prompt banks are in place.
#
# Usage:
#   ./run_screen_commands.sh budget                # Print exact 1K / 3K / 10K storage budgets
#   ./run_screen_commands.sh smoke-cpu             # Run end-to-end synthetic CPU smoke test
#   ./run_screen_commands.sh print-nvfp4-commands  # Print exact 64 -> 1K-A/1K-B -> 3K -> 10K NVFP4 commands

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WRITER_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$WRITER_ROOT/../../.." && pwd)"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
export PYTHONPATH="$REPO_ROOT:$WRITER_ROOT:${PYTHONPATH:-}"

cmd="${1:-budget}"
case "$cmd" in
  budget)
    for n in 16 64 1000 3000 10000; do
      echo "=== Storage budget: N=$n records @ 2048 mean tokens (Glimmer H=6656, 5 taps) ==="
      "$PYTHON" -m glimmer_writer budget --records "$n" --mean-tokens 2048 --max-tokens 4096
    done
    ;;
  smoke-cpu)
    OUT="${2:-$WRITER_ROOT/.smoke-e2e-out}"
    rm -rf "$OUT"
    "$PYTHON" -m glimmer_writer smoke-e2e "$OUT" --records 16 --hidden 256
    ;;
  print-nvfp4-commands)
    cat <<'EOF'
# ==============================================================================
# Repeatable Glimmer NVFP4 Small -> 1K (Disjoint A/B) -> 3K -> 10K Screen Flow
# ==============================================================================
# Prerequisites (restored concurrently; never substitute IQ3/IQ2/IQ1!):
#   TARGET_NVFP4=/path/to/Muse-Glimmer-1.5-30B-NVFP4.gguf
#   ASSISTANT_FC=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant.gguf   # or .pt/.npz fc.weight
#   LLAMA_SERVER=/path/to/llama-server                                # patched with GGML_CUDA_DECODE_CONSISTENT=32
#   GLIMMER_CAP=/home/philip/BitDraft/artifacts/recovery/writer/native/glimmer_capture
#   MASTER_BANK=/path/to/restored-500k-bank/train.jsonl
#   EXCLUSIONS=/path/to/restored-exclusions/protection.json
#   DEV_BANK=/path/to/restored-dev/dev.jsonl
#   WORK_ROOT=/path/to/glimmer-nvfp4-screen                           # >= 160 GiB free for 10K INT8 (~129 GiB features)
#
# export PYTHONPATH="/home/philip/BitDraft:/home/philip/BitDraft/artifacts/recovery/writer"
# PY="/home/philip/BitDraft/.venv/bin/python"

# 1. Plan 10K screen with two disjoint 1K draws (draw_a, draw_b), 3K subset (subset_c), and 256-row calibration reserve:
"$PY" -m glimmer_writer screen-plan "$MASTER_BANK" "$WORK_ROOT/plan-10k" \
  --target "$TARGET_NVFP4" \
  --target-precision nvfp4 \
  --exclusion "$EXCLUSIONS" \
  --dev-bank "$DEV_BANK" \
  --seed 8101 \
  --total 10000 --draw-a 1000 --draw-b 1000 --subset-c 3000 --calibration 256 \
  --max-total-tokens 4096

"$PY" -m glimmer_writer verify-screen "$WORK_ROOT/plan-10k/screen-plan.json"

# 2. Small 64-record qualification pilot (single-slot, context_checkpoints=false, decode_consistent=true):
#    Write specification JSON pointing bank -> $WORK_ROOT/plan-10k/draws/draw_a.jsonl (first=0, count=64, shard_records=16),
#    then queue via jobwatch (pueue group gpu):
#    jobwatch start --group gpu --name glimmer:write-64 -- \
#      "$PY" -m glimmer_writer write "$WORK_ROOT/specs/write-64.json" "$WORK_ROOT/streams-64"
#
#    Replay matched FP16 vs INT8 on the exact same 64 non-IQ3 streams and verify parity:
#    jobwatch start --group gpu --name glimmer:replay-64-f16 -- \
#      "$PY" -m glimmer_writer replay "$WORK_ROOT/specs/replay-64.json" "$WORK_ROOT/corpus-64-f16" \
#      --storage-mode fused_f16 --fc-path "$ASSISTANT_FC" --device cuda
#    jobwatch start --group gpu --name glimmer:replay-64-i8 -- \
#      "$PY" -m glimmer_writer replay "$WORK_ROOT/specs/replay-64.json" "$WORK_ROOT/corpus-64-i8" \
#      --storage-mode fused_int8 --fc-path "$ASSISTANT_FC" --bootstrap-records 32 --fit-stride 4 --device cuda
#    "$PY" -m glimmer_writer verify-corpus "$WORK_ROOT/corpus-64-f16"
#    "$PY" -m glimmer_writer verify-corpus "$WORK_ROOT/corpus-64-i8"
#    "$PY" -m glimmer_writer compare-parity "$WORK_ROOT/corpus-64-f16" "$WORK_ROOT/corpus-64-i8" --fc-path "$ASSISTANT_FC"

# 3. Disjoint 1K Draw A & Draw B (~12.9 GiB INT8 each @ 2048 tok/rec):
#    Run write + replay on draws/draw_a.jsonl (fit bootstrap scale on Draw A TRAIN), then reuse
#    --scale-file "$WORK_ROOT/corpus-1k-a-i8/codec-scale.json" on draws/draw_b.jsonl, subset_c (3K), and screen (10K).
#    Crash-safe resume: re-running the exact same `write` or `replay` command verifies completed shards/cells and resumes.

# 4. 3K subset (~38.7 GiB INT8) and full 10K screen (~128.9 GiB INT8):
#    Write remaining shards (records 2000..2999 for 3K, 3000..9999 for 10K) into separate shard ranges or a single
#    resumable writer output directory (shard_records=250 -> 40 shards for 10K), then replay in 1,000-record chunks
#    with `--scale-file` pinned to the sealed NVFP4 TRAIN scale file.
EOF
    ;;
  *)
    echo "Unknown command: $cmd (expected budget | smoke-cpu | print-nvfp4-commands)" >&2
    exit 2
    ;;
esac
