set -euo pipefail
(cd ../first-miss && sha256sum -c --quiet dependencies.sha256 receipts.sha256)
../../../.venv/bin/python -B ../raw-head-live/pins.py | tee "$1" | diff - ../first-miss/before.log
