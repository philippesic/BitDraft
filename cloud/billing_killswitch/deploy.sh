#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PROJECT_ID="${GCP_PROJECT_ID:-bitdraft}"
REGION="${GCP_REGION:-us-central1}"
FUNCTION_NAME="${FUNCTION_NAME:-billing-killswitch}"
PUBSUB_TOPIC="${PUBSUB_TOPIC:-billing-alerts}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-}"
ARCHIVE_PROJECT_IDS="${ARCHIVE_PROJECT_IDS:-}"
ENABLE_BILLING_UNLINK="${ENABLE_BILLING_UNLINK:-false}"
CREDIT_BUDGET_NAME="${CREDIT_BUDGET_NAME:-bitdraft-credit-400}"
UNCOVERED_BUDGET_NAME="${UNCOVERED_BUDGET_NAME:-bitdraft-uncovered-1}"
_trim() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "$s"
}

GROSS_BUDGET_ID="$(_trim "${GROSS_BUDGET_ID:-${CREDIT_BUDGET_ID:-}}")"
UNCOVERED_BUDGET_ID="$(_trim "${UNCOVERED_BUDGET_ID:-}")"

if [[ -z "${AUTHORIZED_BUDGET_IDS:-}" && -n "${GROSS_BUDGET_ID}" && -n "${UNCOVERED_BUDGET_ID}" ]]; then
  RAW_AUTHORIZED_BUDGET_IDS="${GROSS_BUDGET_ID},${UNCOVERED_BUDGET_ID}"
else
  RAW_AUTHORIZED_BUDGET_IDS="${AUTHORIZED_BUDGET_IDS:-}"
fi

NORMALIZED_BUDGET_IDS=()
if [[ -n "${RAW_AUTHORIZED_BUDGET_IDS}" ]]; then
  RAW_AUTHORIZED_BUDGET_IDS="${RAW_AUTHORIZED_BUDGET_IDS//$'\r'/,}"
  RAW_AUTHORIZED_BUDGET_IDS="${RAW_AUTHORIZED_BUDGET_IDS//$'\n'/,}"
  IFS=',' read -r -a _raw_budget_parts <<< "${RAW_AUTHORIZED_BUDGET_IDS}"
  for _part in "${_raw_budget_parts[@]}"; do
    _trimmed="$(_trim "${_part}")"
    if [[ -n "${_trimmed}" ]]; then
      NORMALIZED_BUDGET_IDS+=("${_trimmed}")
    fi
  done
fi
if (( ${#NORMALIZED_BUDGET_IDS[@]} == 0 )); then
  echo "ERROR: AUTHORIZED_BUDGET_IDS (or GROSS_BUDGET_ID + UNCOVERED_BUDGET_ID) must contain at least one non-empty budget ID" >&2
  exit 1
fi
AUTHORIZED_BUDGET_IDS="$(IFS=','; echo "${NORMALIZED_BUDGET_IDS[*]}")"

WATERMARK_GCS_BUCKET="$(_trim "${WATERMARK_GCS_BUCKET:-}")"
_bucket_check="${WATERMARK_GCS_BUCKET#gs://}"
_bucket_check="${_bucket_check//\//}"
if [[ -z "${WATERMARK_GCS_BUCKET}" || -z "${_bucket_check}" || "${WATERMARK_GCS_BUCKET}" =~ [[:space:]] ]]; then
  echo "ERROR: WATERMARK_GCS_BUCKET must be set to a non-empty bucket name without whitespace for durable watermark persistence" >&2
  exit 1
fi

WATERMARK_GCS_PREFIX="${WATERMARK_GCS_PREFIX:-killswitch-watermarks}"
REQUIRE_BILLING_PERIOD="${REQUIRE_BILLING_PERIOD:-true}"

if [[ "${ENABLE_BILLING_UNLINK}" == "true" ]]; then
  echo "WARNING: ENABLE_BILLING_UNLINK=true. NEVER deploy this with billing unlink enabled on a checkpoint-archive project!" >&2
fi

ENV_PAIRS=(
  "GCP_PROJECT_ID=${PROJECT_ID}"
  "ENABLE_BILLING_UNLINK=${ENABLE_BILLING_UNLINK}"
  "ARCHIVE_PROJECT_IDS=${ARCHIVE_PROJECT_IDS}"
  "CREDIT_BUDGET_NAME=${CREDIT_BUDGET_NAME}"
  "UNCOVERED_BUDGET_NAME=${UNCOVERED_BUDGET_NAME}"
  "AUTHORIZED_BUDGET_IDS=${AUTHORIZED_BUDGET_IDS}"
  "WATERMARK_GCS_BUCKET=${WATERMARK_GCS_BUCKET}"
  "WATERMARK_GCS_PREFIX=${WATERMARK_GCS_PREFIX}"
  "REQUIRE_BILLING_PERIOD=${REQUIRE_BILLING_PERIOD}"
)
if [[ -n "${GROSS_BUDGET_ID}" ]]; then
  ENV_PAIRS+=("CREDIT_BUDGET_ID=${GROSS_BUDGET_ID}")
fi
if [[ -n "${UNCOVERED_BUDGET_ID}" ]]; then
  ENV_PAIRS+=("UNCOVERED_BUDGET_ID=${UNCOVERED_BUDGET_ID}")
fi

ENV_VARS="^@^$(IFS=@; echo "${ENV_PAIRS[*]}")"

ARGS=(
  gcloud functions deploy "${FUNCTION_NAME}"
  --gen2
  --project="${PROJECT_ID}"
  --region="${REGION}"
  --runtime=python311
  --source="${SCRIPT_DIR}"
  --entry-point=billing_killswitch
  --trigger-topic="${PUBSUB_TOPIC}"
  --retry
  --max-instances=2
  --memory=256Mi
  --timeout=300s
  --set-env-vars="${ENV_VARS}"
)

if [[ -n "${SERVICE_ACCOUNT}" ]]; then
  ARGS+=(--service-account="${SERVICE_ACCOUNT}")
fi

echo "Deploying Gen2 ${FUNCTION_NAME} to project=${PROJECT_ID} region=${REGION} with RETRY_POLICY_RETRY (--retry)..."
exec "${ARGS[@]}"
