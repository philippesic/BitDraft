set -euo pipefail
cd "$(dirname "$0")"
l=../hunts/nvfp4-live
grep -E 'gguf|json' "$l/pins" | sed 's|  |  ../hunts/nvfp4-live/|'
grep -E 'build/bin/(lib|llama-server)' "$l/guarded.sha256" | sed 's|  |  ../hunts/nvfp4-live/|'
grep -E 'witness.so|run.py' "$l/setup.sha256" | sed 's|  |  ../hunts/nvfp4-live/|'
grep -E 'libllama|witness.so| w1a8-down-' ../compact-down/pilot.sha256 | sed 's|  |  ../compact-down/|'
sha256sum "$l"/nvl02/{0b,3}/{argv.json,server.log,warm.json,code.json,prose.json,math.json,code2.json} "$l"/nvl03/wc/0t/{warm,code,prose,math,code2}.json ../../../bitdraft/runtime/{server,child}.py ../../../bitdraft/config.py
