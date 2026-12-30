# BitDraft GCP Billing Kill-Switch (Gen2)

Versioned Cloud Function Gen2 handler (`main.py`) and deployment script (`deploy.sh`) for hard cost containment on the `bitdraft` GCP compute project.

## Budget Rules

| Budget (`budgetDisplayName`) | Fire threshold | NOOP example |
| --- | --- | --- |
| `$400` credit budget (`CREDIT_BUDGET_NAME`, default `bitdraft-credit-400`) | `costAmount >= $390.00` OR `alertThresholdExceeded >= 0.975` | `$350.00` (`0.875`) → **NOOP** |
| `$1/mo` uncovered budget (`UNCOVERED_BUDGET_NAME`, default `bitdraft-uncovered-1`) | `costAmount >= $0.50` OR `alertThresholdExceeded >= 0.50` | `$0.40` (`0.40`) → **NOOP** |
| Any other budget name | Always **IGNORED** (unauthorized budget) | Zero GCP API calls |

## Safety Guarantees

1. **Retry on transient failure:** `deploy.sh` uses `--retry` (`RETRY_POLICY_RETRY`), never `DO_NOT_RETRY`. Partial failures after per-VM/per-disk error isolation raise `KillswitchPartialFailureError` so Eventarc/Pub/Sub retries cleanly.
2. **Per-VM error isolation + stop fallback:** Iterates every active and `TERMINATED` Spot VM across all zones, polls delete operations to `DONE`, and falls back to `stop` if deleting a running VM fails.
3. **Disposable detached disk cleanup:** Deletes **only** detached disks (`users` empty) explicitly labeled `labels.bitdraft-disposable=true`. Attached disks and unlabeled disks are never touched.
4. **Checkpoint-archive protection:** `ENABLE_BILLING_UNLINK` defaults to `false`. **NEVER** enable billing unlink on a project hosting GCS checkpoint archives (unlinking billing disables bucket access). Any project listed in `ARCHIVE_PROJECT_IDS` is hard-blocked from billing unlink even if `ENABLE_BILLING_UNLINK=true`.
5. **Dry-run & idempotency:** Setting `"dryRun": true` in a test Pub/Sub message (or `DRY_RUN=true`) evaluates thresholds and reports target VMs/disks with zero mutating API calls. Repeated deliveries treat 404 as `already_gone`.

## Deployment

```bash
GCP_PROJECT_ID=bitdraft \
ARCHIVE_PROJECT_IDS=bitdraft-archive \
ENABLE_BILLING_UNLINK=false \
./cloud/billing_killswitch/deploy.sh
```

## Offline Tests

```bash
.venv/bin/pytest tests/test_billing_killswitch.py -q
```
