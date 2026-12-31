set -euo pipefail
cd "$(dirname "$0")"
umask 077
job=compactdown$1
name=panel$1
cap=$2
[[ "$1" =~ ^[0-9]+$ && ! -e "$job.log" && ! -e "$name" && "$cap" =~ ^[0-9]+$ && "$cap" -le 340 ]]
export TMPDIR="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash cpu ../../../.venv/bin/python -B -c "import panel; panel.guard($cap+12,idle=False)"
JW=$HOME/.codex/skills/jobwatch/jobwatch.py
python3 "$JW" start --project bitdraft --thread "$CODEX_THREAD_ID" --job "$job" --group gpu --memory 12G \
 --cmd "ulimit -c 0 && umask 077 && export TMPDIR=$PWD CUDA_CACHE_PATH=$PWD/cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HC_CAP=$cap && timeout -k 5 $cap taskset -c 0-3 ../../../.venv/bin/python -Bu panel.py run $name" \
 --cwd "$PWD" --log "$PWD/$job.log" --metric 'step=step=([0-9]+)' --milestone 'first@40s:step>=1' --milestone 'probe@115s:step>=36' \
 --poll 5s --stall 45s --deadline "$((cap+15))s" --fail 'Traceback|CUDA error|out of memory' --done COMPACT_DOWN_PASS --inbox-only
python3 "$JW" wait --job "bitdraft:$job"
