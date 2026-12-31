export CUDA_VISIBLE_DEVICES="" MALLOC_ARENA_MAX=2 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5
base=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
unset PYTHONOPTIMIZE
export PYTHONPATH=$(realpath "$base/../../..")
py=$PYTHONPATH/.venv/bin/python
function memory_ready {
    awk '/MemAvailable:/ {exit ($2 < 16*1024*1024)}' /proc/meminfo || return
    ps -eo rss=,comm= | awk '$1 > 4*1024*1024 || $2 == "test_dflash2_na" || $2 == "bench" {busy=1} END {exit busy}'
}
function readiness {
    local deadline=$((SECONDS + 120))
    until memory_ready; do
        if (( SECONDS >= deadline )); then
            echo "Another large job is running or available RAM is below 16 GiB" >&2
            return 1
        fi
        sleep 3
    done
    python3 "$base/../astra_remaining.py" | python3 -c 'import ast,sys; info=ast.literal_eval(input());print(info);sys.exit(10 if info["primary"]<10 else 0)' || return
    free -h
    grep pswp /proc/vmstat
    ps -eo pid,rss,comm --sort=-rss | head -6
}
