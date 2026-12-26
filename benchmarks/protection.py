import hashlib

from bitdraft.contracts import Record, sequence, string
from bitdraft.records import canonical


def bank_names(row: Record) -> set[str]:
    return {
        string(row["id"]).strip(),
        string(row["group"]).strip(),
        *(string(v).strip() for v in sequence(row.get("aliases", []))),
    }


def bind_bank_role(row: Record, roles: dict[str, str]) -> None:
    role = string(row["role"])
    names = source_names(row)
    names.add(string(row["token_sha256"]).strip())
    if "heldout24" in names or role not in {"train", "dev"}:
        raise ValueError("protected identity or unsupported bank role")
    if any(roles.setdefault(name, role) != role for name in names):
        raise ValueError("bank identity crosses TRAIN and DEV")


def source_names(row: Record, rendered: str | None = None) -> set[str]:
    names = bank_names(row) | {string(row.get("source_key")).strip()}
    if "split" in row:
        names.add(string(row["split"]).strip())
    if rendered is not None:
        names.update(
            (
                hashlib.sha256(rendered.encode()).hexdigest(),
                hashlib.sha256(" ".join(rendered.split()).encode()).hexdigest(),
                hashlib.sha256(canonical(row["messages"])).hexdigest(),
            )
        )
    return names
