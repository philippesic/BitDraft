#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
JW=$HOME/.codex/skills/jobwatch/jobwatch.py
job=$1
[[ "$job" =~ ^integrated-[a-z0-9-]+$ && ! -e "$job" && ! -e "$job.log" ]]
case "$2" in
    graph) limit=200 ;;
    http) limit=285 ;;
    *) exit 1 ;;
esac
if [[ $2 == http ]]; then
    sha256sum -c models.sha256
fi
bash replay.sh
sha256sum -c inputs.sha256 > /dev/null
sha256sum -c runtime.sha256
printf -v command '%q ' bash pilot.sh "$@"
python3 "$JW" start --job "$job" --project bitdraft --thread "$CODEX_THREAD_ID" --group gpu --memory 18G \
    ${AFTER:+--after "$AFTER"} --cmd "timeout -k 5 $limit $command" --cwd "$PWD" --log "$PWD/$job.log" --metric 'step=step=([0-9]+)' \
    --milestone 'first@90s:step>=1' --done INTEGRATED_PASS --fail 'Traceback|out of memory|CUDA error' --deadline "$((limit+10))s" --stall 90s --inbox-only
python3 "$JW" wait --job "bitdraft:$job"
