set -euo pipefail
v=$(realpath ../verify)
bin=$v/stock/bin
flags=(-std=c++17 -O3 -Wall -Wextra -Werror -I"$v/src/include" -I"$v/src/ggml/include")
g++ "${flags[@]}" -fPIC -shared trace.cpp -ldl -o trace.so
g++ "${flags[@]}" greedy.cpp -L"$bin" -Wl,-rpath,"$bin" -Wl,-rpath-link,"$bin" -lllama -lggml -lggml-base -ldl -o greedy
