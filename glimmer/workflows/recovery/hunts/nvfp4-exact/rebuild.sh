set -euo pipefail
export CUDA_VISIBLE_DEVICES="" TMPDIR=$PWD
repo=$(realpath ../../../qwen4/runtime-dc/src)
for f in mm.cu ggml-cuda.cu decode-consistent.cuh; do
    cp "$repo/ggml/src/ggml-cuda/$f" src/ggml/src/ggml-cuda/
done
(cd src && patch -p1 < ../nvfp4-exact.patch)
python3 - <<'PY'
import json
from pathlib import Path
item=next(x for x in json.load(open('../verify/stock/compile_commands.json')) if x['file'].endswith('/ggml-cuda.cu'))
Path('build/graph.sh').write_text(item['command'].replace(item['directory'][:-6],str(Path.cwd()))+'\n')
PY
cd build
bash -e graph.sh
sed 's|-o bin/libggml-cuda.so.1.3.0 |-o staged.so |' compile.sh > staged.sh
bash -e staged.sh
