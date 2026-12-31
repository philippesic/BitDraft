set -euo pipefail
cd "$(dirname "$0")"
umask 077
py=../../../.venv/bin/python
grep -qx 'COMPACT_DOWN_PASS 36 witness + 72 timing responses' compactdown01.log
python3 -B tasks.py "$@" >tasks.log
"$py" -B panel.py audit panel01 >audit.log
"$py" -B summary.py panel01 >summary.log
python3 -B recount.py panel01 >recount.log
bash pins.sh after.log
cmp before.log after.log
sha256sum --quiet -c pilot.sha256
echo COLLECT_PASS
