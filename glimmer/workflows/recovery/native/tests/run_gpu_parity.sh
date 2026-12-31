#!/usr/bin/env bash
set -euo pipefail
unset CUDA_VISIBLE_DEVICES
cd /home/philip/BitDraft/artifacts/recovery/native

echo "=== GPU 1/5: test_w1ax_ops (CUDA default fused IMMA, W1WIDE=0) ==="
BITDRAFT_PACK_TRACE=1 ./tests/bin/test_w1ax_ops --backend cuda

echo "=== GPU 2/5: test_w1ax_ops (CUDA unfused control, GGML_CUDA_DISABLE_FUSION=1) ==="
GGML_CUDA_DISABLE_FUSION=1 BITDRAFT_PACK_TRACE=1 ./tests/bin/test_w1ax_ops --backend cuda

echo "=== GPU 3/5: test_w1ax_ops (CUDA W1WIDE=1 tile16) ==="
BITDRAFT_PACK_W1WIDE=1 BITDRAFT_PACK_TRACE=1 ./tests/bin/test_w1ax_ops --backend cuda

echo "=== GPU 4/5: test_w1ax_ops (CUDA W1WIDE=2 tile32) ==="
BITDRAFT_PACK_W1WIDE=2 BITDRAFT_PACK_TRACE=1 ./tests/bin/test_w1ax_ops --backend cuda

echo "=== GPU 5/5: run_parity_suite.py (CPU + CUDA fused/unfused/wide/FA/5L/A4A8/ctx_other) ==="
/home/philip/BitDraft/.venv/bin/python -u tests/run_parity_suite.py \
  --binary tests/bin/test_dflash2_native \
  --work-dir tests/work \
  --mode both \
  --report-json tests/parity_both.json

echo "GPU_PARITY_COMPLETE"
