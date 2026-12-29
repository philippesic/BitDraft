from pathlib import Path

import bitdraft.data.isolation as isolation
from bitdraft.data.protection import (
    canonical_identity,
    has_heldout_identity,
    has_heldout_record_identity,
    source_names,
)
from bitdraft.io import Record, read_json, record, resolve_ref, sequence, string
from bitdraft.supervision import record_names

SUPERSEDED_PROTECTION = "1f9ffa1290c834758c643780a22bc4f198359ff53465b93c34ccff39fdb9dc23"


def check_train_protection(protected: set[str]) -> None:
    if len(protected) == 103726 and canonical_identity(sorted(protected)) == SUPERSEDED_PROTECTION:
        raise ValueError("superseded December TRAIN exclusions, rebuild from split audit")


def admission(
    row: Record, prompt: str, target: str, protection: str, purpose: str, bank: str, provenance: str
) -> Record:
    if purpose not in {"fit", "calibration"}:
        raise ValueError("unknown screening purpose")
    return {
        "schema": "train-screen-v1",
        "purpose": purpose,
        "bank_sha256": bank,
        "provenance_sha256": provenance,
        "target_sha256": target,
        "protected_sha256": protection,
        "identity_sha256": canonical_identity(
            {
                "id": row["id"],
                "source": row["source"],
                "group": row["group"],
                "aliases": row["aliases"],
                "topic": row["topic"],
                "prompt": prompt,
            }
        ),
    }


def capture_source(row: Record, root: Path, *, verify_all: bool = False) -> Record | None:
    source: Record | None = None
    files = row["files"] if verify_all else row.get("files", [])
    for ref in sequence(files):
        path = root / (ref if isinstance(ref, str) else string(record(ref)["path"]))
        is_source = path.name == "source.json" or (
            path.is_symlink() and path.resolve().name == "source.json"
        )
        if verify_all or is_source:
            path = resolve_ref(ref, root, verify=True)
        if is_source:
            if source is not None:
                raise ValueError("ambiguous replay source record")
            source = read_json(path)
    return source


class ScreenGuard:
    def __init__(self, protected: set[str], purpose: str | None = None) -> None:
        check_train_protection(protected)
        self.protected = protected
        self.purpose = purpose
        self.protection: str | None = None
        self.screened: bool | None = None
        self.used: set[str] = set()
        self.clearance: isolation.Clearance | None = None

    def check(
        self,
        row: Record,
        prompt: str,
        target: str,
        evidence: Record,
        *,
        source: Record | None = None,
        metadata_root: Path | None = None,
        stream_tokens: tuple[int, ...] | None = None,
    ) -> None:
        if has_heldout_record_identity(row):
            raise ValueError("repeated or protected screening family")
        if source is not None:
            if any(
                field in source and source[field] != row.get(field)
                for field in ("id", "role", "group", "source")
            ):
                raise ValueError("capture source disagrees with selected TRAIN record")
            names = record_names(row | source)
            if "source_key" in source:
                names.update(source_names(row | source))
            if (
                names & self.protected
                or has_heldout_identity(names)
                or has_heldout_record_identity(source)
            ):
                raise ValueError("protected source identity in TRAIN")
        if target == isolation.TARGET:
            if "screen" not in row:
                raise ValueError("1.3 requires screened TRAIN inputs")
            if self.clearance is None:
                self.clearance = isolation.Clearance()
            if metadata_root is not None:
                self.clearance.capture(evidence, metadata_root)
            elif stream_tokens is not None:
                self.clearance.stream(evidence["screen_sha256"], stream_tokens)
            else:
                raise ValueError("missing isolation evidence")
        screened = "screen" in row
        if self.screened is None:
            self.screened = screened
        if self.screened != screened:
            raise ValueError("cannot mix screened and legacy records")
        if not screened:
            if "screen_sha256" in evidence:
                raise ValueError("missing screen binding")
            return
        screen = record(row["screen"])
        if self.protection is None:
            self.protection = canonical_identity(sorted(self.protected))
        if self.purpose is None:
            self.purpose = string(screen["purpose"])
        if (
            row["role"] != "train"
            or row["ancestry"] != "verified"
            or screen
            != admission(
                row,
                prompt,
                target,
                self.protection,
                self.purpose,
                string(screen["bank_sha256"]),
                string(screen["provenance_sha256"]),
            )
            or evidence.get("screen_sha256") != canonical_identity(screen)
        ):
            raise ValueError("screen purpose, identity, target or exclusions differ")
        names = record_names(row) | {prompt}
        if names & self.used or names & self.protected or has_heldout_identity(names):
            raise ValueError("repeated or protected screening family")
        self.used.update(names)
