set -euo pipefail
cd "$(dirname "$0")"
py=../../../.venv/bin/python
sha256sum --quiet -c receipts.sha256 pilot.sha256
bash pins.sh /dev/null
"$py" -B mix.py | diff - mix.log
"$py" -B panel.py audit panel01 | diff - audit.log
"$py" -B summary.py panel01 | diff - summary.log
python3 -B recount.py panel01 | diff - recount.log
python3 -B tasks.py | diff - tasks.log
echo COMPACT_DOWN_OFFLINE_PASS
