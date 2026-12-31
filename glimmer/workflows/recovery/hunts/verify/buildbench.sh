#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
RUNTIME_SRC="$PWD/src"
RUNTIME_BIN="$PWD/next/bin"

g++ -O3 -std=c++17 -Wall -Wextra -Werror \
    -I"$RUNTIME_SRC/include" \
    -I"$RUNTIME_SRC/ggml/include" \
    "$SCRIPT_DIR/bench.cpp" \
    -L"$RUNTIME_BIN" \
    -Wl,-rpath,"$RUNTIME_BIN" \
    -Wl,-rpath-link,"$RUNTIME_BIN" \
    -lllama -lggml -lggml-base \
    -o "$SCRIPT_DIR/bench"

chmod +x "$SCRIPT_DIR/bench"
echo "Built $SCRIPT_DIR/bench"
