#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
case ${1:-} in ""|--trace|--reuse) ;; *) echo "Use check.sh [--trace|--reuse]" >&2; exit 2 ;; esac
ulimit -c 0
bash build.sh
run=$(mktemp -d "$base/check.XXXXXXXX")
echo "$run"
function run_step {
    local label=$1
    shift
    readiness
    /usr/bin/time -f 'peak_kib=%M elapsed=%e' -o "$label.time" "$py" "$@" > "$label.log" 2>&1 || {
        tail -30 "$label.log"
        return 1
    }
    cat "$label.time"
    awk -F '[= ]' '$1 == "peak_kib" && $2 > 12*1024*1024 {exit 1}' "$label.time"
    grep pswp /proc/vmstat
}
for width in 4 8; do
    tag=w1a$width
    mkdir "$run/$tag"
    cd "$run/$tag"
    for method in python cpu; do
        run_step "$method" "$base/replay.py" "$tag" "$method" --blind
        grep 'drafts' "$method.log"
    done
done
if [[ ${1:-} == --trace || ${1:-} == --reuse ]]; then
    mkdir "$run/trace"
    cd "$run/trace"
    if [[ $1 == --reuse ]]; then
        ln -s "$base"/a4/{nodes.tsv,*.bin} .
    else
        run_step capture "$base/run-native.py" w1a4
    fi
    cmp out.bin "$base/../compression/w1a4-output.bin"
    for method in python local rounded codes cpu_fc cpu_sum cpu; do
        run_step "$method" "$base/replay.py" w1a4 "$method"
    done
    "$py" "$base/verify.py"
fi
