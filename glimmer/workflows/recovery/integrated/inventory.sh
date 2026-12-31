#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash replay.sh
sha256sum -c inputs.sha256
ninja -C build -n llama ggml-cuda | grep 'no work to do'
grep -F -- '--ftz=false' build/build.ninja | grep 'FLAGS' | cut -c 1-400
grep -E '^CMAKE_CUDA_ARCHITECTURES:|^GGML_CUDA:|^CMAKE_BUILD_TYPE:' build/CMakeCache.txt
test ! -f runtime.sha256
sha256sum build/bin/{llama-server,libggml*.so,libllama*.so,test_dflash2_native,test_w1ax_ops} > runtime.sha256
for bin in build/bin/{llama-server,test_dflash2_native,test_w1ax_ops}; do
    LD_LIBRARY_PATH=$PWD/build/bin ldd "$bin" | grep -E 'lib(ggml|llama)|not found'
done
