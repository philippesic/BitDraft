set -euo pipefail
cd "$(dirname "$0")"
find . -type f ! -name 'receipts.sha256' ! -name 'verify.log' ! -path './cache/*' ! -name '*.gguf' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >receipts.sha256
