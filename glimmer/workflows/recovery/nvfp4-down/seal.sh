set -euo pipefail
cd "$(dirname "$0")"
find . -type f ! -path './cache/*' ! -name receipts.sha256 ! -name verify.log -print0 | sort -z | xargs -0 sha256sum >receipts.sha256
