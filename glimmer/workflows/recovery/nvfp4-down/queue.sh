set -euo pipefail
umask 077
cd "$(dirname "$0")"
id=$1
cap=$2
name=nvdown$id
jw=$HOME/.codex/skills/jobwatch/jobwatch.py
[[ "$id" =~ ^[0-9]+$ && "$cap" =~ ^[0-9]+$ && "$cap" -le 280 && ! -e "$name.log" && ! -e "panel$id" ]]
bash cpu ../../../.venv/bin/python -B -c 'import panel as p; p.budget(305); print(p.idle_check(p.live.memory()))'
python3 "$jw" start --project bitdraft --job "$name" --thread "$CODEX_THREAD_ID" --group gpu --memory 12G --cwd "$PWD" --log "$PWD/$name.log" \
 --cmd "umask 077 && ulimit -c 0 && export TMPDIR=$PWD CUDA_CACHE_PATH=$PWD/cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 && timeout -k 5 $cap taskset -c 0-2 ../../../.venv/bin/python -Bu panel.py run panel$id" \
 --metric 'step=step=([0-9]+)' --milestone 'first@45s:step>=1' --milestone 'probe@110s:step>=15' --stall 50s --deadline "$((cap+10))s" --poll 5s --done NV_DOWN_VERIFIED --fail 'Traceback|CUDA error|out of memory|guard stop' --inbox-only
python3 "$jw" wait --job "bitdraft:$name"
