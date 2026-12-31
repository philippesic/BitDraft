set -euo pipefail
mkdir -p build/bin src/ggml/src/ggml-cuda
cp -a ../verify/stock/ggml build/
cp -a ../verify/stock/bin/lib{llama,ggml*}.so* build/bin/
cp -a ../verify/src/ggml/{include,src} src/ggml/
sed "s|$(realpath ../verify/stock)/../src|$PWD/src|g;s|$(realpath ../verify/stock)/../build|$PWD/build|g" ../verify/stock/compile.sh > build/compile.sh
