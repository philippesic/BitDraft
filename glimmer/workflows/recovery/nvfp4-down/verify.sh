set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c pins
sha256sum --quiet -c receipts.sha256
../../../.venv/bin/python -B panel.py audit panel01
python3 -B recount.py panel01
python3 -B summary.py panel01
python3 -B tasks.py
