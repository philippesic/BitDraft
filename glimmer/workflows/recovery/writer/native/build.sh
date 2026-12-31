#!/usr/bin/env bash
set -euo pipefail

# Build native/glimmer_capture against restored upstream llama.cpp (commit 43f93ee8f1614e5d9b8af3ffa3be8af5c21d8100).
# Usage:
#   LLAMA_SRC=/path/to/llama.cpp LLAMA_BIN=/path/to/llama.cpp/build/bin ./build.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
LLAMA_SRC="${LLAMA_SRC:-$ROOT_DIR/artifacts/qwen4/runtime/src}"
LLAMA_BIN="${LLAMA_BIN:-$ROOT_DIR/artifacts/qwen4/runtime/build/bin}"

if [[ ! -f "$LLAMA_SRC/include/llama.h" ]]; then
    echo "Missing llama.h under LLAMA_SRC=$LLAMA_SRC (restore llama.cpp @ 43f93ee8f1614e5d9b8af3ffa3be8af5c21d8100 first)" >&2
    exit 1
fi
if [[ ! -d "$LLAMA_BIN" ]]; then
    echo "Missing built runtime libraries under LLAMA_BIN=$LLAMA_BIN" >&2
    exit 1
fi

g++ -O3 -std=c++17 -Wall -Wextra -Werror \
    -I"$LLAMA_SRC/include" \
    -I"$LLAMA_SRC/ggml/include" \
    -I"$LLAMA_SRC/vendor" \
    "$SCRIPT_DIR/glimmer_capture.cpp" \
    -L"$LLAMA_BIN" \
    -Wl,-rpath,"$LLAMA_BIN" \
    -Wl,-rpath-link,"$LLAMA_BIN" \
    -lllama -lggml -lggml-base \
    -o "$SCRIPT_DIR/glimmer_capture"

chmod +x "$SCRIPT_DIR/glimmer_capture"
echo "Built $SCRIPT_DIR/glimmer_capture"
