set -euo pipefail
cd "$(dirname "$0")"
echo '5f2539b0aa4809485895f557ff11789a72c8c793ac1e663006ab608a57543453  ../frozen-roundtrip/v1/synthetic-step2.gguf' | sha256sum -c -
cd ../hunts/nvfp4-live
grep -E 'local-nvfp4|raw-head|glimmer-pilot' pins | sha256sum -c -
sha256sum -c guarded.sha256 setup.sha256 chunks.sha256 final.sha256
