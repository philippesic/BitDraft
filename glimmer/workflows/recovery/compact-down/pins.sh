set -euo pipefail
(cd ../raw-head-live && sha256sum -c --quiet receipts.sha256)
(cd ../first-miss && sha256sum -c --quiet dependencies.sha256 && grep -E '  (\./)?(build|unary_build)\.py$' receipts.sha256 | sha256sum -c --quiet)
(cd ../layer-rescue && grep -E '  \./(witness\.(cu|so)|live01/(w|4|q)/[^/]+\.json)$' receipts.sha256 | sha256sum -c --quiet && grep 'models/dflash.cpp' pilot.sha256 | sha256sum -c --quiet)
../../../.venv/bin/python -B ../raw-head-live/pins.py | tee "$1" | diff - ../layer-rescue/before.log
(cd ../final-projections && sha256sum -c --quiet receipts.sha256)
(cd ../compact-hybrid && sha256sum -c --quiet receipts.sha256 pilot.sha256)
