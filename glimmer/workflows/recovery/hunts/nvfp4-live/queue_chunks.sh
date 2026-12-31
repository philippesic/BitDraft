set -euo pipefail
cd "$(dirname "$0")"
jw="$HOME/.codex/skills/jobwatch/jobwatch.py"
name=$1
limit=$2
shift 2
[[ "$name" =~ ^nvl[0-9]+$ && ! -e "$name" && ! -e "$name.log" ]]
py=../../../../.venv/bin/python
"$py" -B -c 'from run import budget; budget()'
printf -v cmd '%q ' "$py" -B -u chunks.py "$name" "$@"
python3 "$jw" start --job "$name" --project bitdraft --group gpu --thread "$CODEX_THREAD_ID" --memory 21G --cwd "$PWD" --cmd "timeout -k 5s ${limit}s $cmd" --log "$PWD/$name.log" --metric 'step=step=([0-9]+)' --milestone 'first@70s:step>=1' --done LIVE_FINISHED --fail 'Traceback|out of memory|guard stop' --stall 90s --deadline 60m --inbox-only
python3 "$jw" wait --job "bitdraft:$name"
