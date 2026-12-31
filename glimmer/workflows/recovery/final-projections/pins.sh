set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
(cd ../layer-rescue && sha256sum -c --quiet pilot.sha256 receipts.sha256)
(cd ../first-miss && sha256sum -c --quiet dependencies.sha256 receipts.sha256)
../../../.venv/bin/python -B ../raw-head-live/pins.py | cmp - ../layer-rescue/before.log
echo PINS_PASS
