set -euo pipefail
umask 077
cd "$(dirname "$0")"
jw="$HOME/.codex/skills/jobwatch/jobwatch.py"
name=$1
[[ "$name" =~ ^resumedlive[0-9]+$ && ! -e "$name" && ! -e "$name.log" ]]
py=../../../.venv/bin/python
"$py" -B -c 'from live import budget; budget()'
python3 "$jw" start --job "$name" --project bitdraft --group gpu --thread "$CODEX_THREAD_ID" --memory 21G --cwd "$PWD" --cmd "timeout -k 5s 125s $py -B -u live.py $name" --log "$PWD/$name.log" --metric 'step=step=([0-9]+)' --milestone 'first@70s:step>=1' --done LIVE_FINISHED --fail 'Traceback|out of memory|guard stop' --stall 90s --deadline 55m --inbox-only
python3 "$jw" wait --job "bitdraft:$name"
