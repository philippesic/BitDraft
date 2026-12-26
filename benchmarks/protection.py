import hashlib
import re

from bitdraft.contracts import Record, record, sequence, string
from bitdraft.data import Artifact
from bitdraft.records import identity, read


def protected_names(ref: Artifact) -> set[str]:
    ref.verify()
    values = read(ref.path, 256 * 1024 * 1024)
    names = {string(v).strip() for v in sequence(values["identities"])}
    if values.get("schema") != "bank-protection-v1" or not names or "" in names:
        raise ValueError("invalid prompt bank protection")
    return names


def bank_names(row: Record) -> set[str]:
    return {
        string(row["id"]).strip(),
        string(row["group"]).strip(),
        *(string(v).strip() for v in sequence(row.get("aliases", []))),
    }


def tool_families(tools: list[Record]) -> list[str]:
    return [
        "tool-schema:" + identity({"tools": sorted(tools, key=identity)}),
        *sorted({"tool-function:" + identity(tool) for tool in tools}),
    ]


def check_tool_families(row: Record) -> None:
    aliases = {string(v).strip() for v in sequence(row.get("aliases", []))}
    split = string(row.get("split", ""))
    if (
        not re.fullmatch(r"tool-schema:[0-9a-f]{64}", split)
        or split not in aliases
        or not any(re.fullmatch(r"tool-function:[0-9a-f]{64}", name) for name in aliases)
    ):
        raise ValueError("missing tool bundle or function identities")
    tools = [record(v) for v in sequence(row.get("tools", []))]
    if tools or row.get("convention") == "native":
        expected = tool_families(tools)
        if not tools or split != expected[0] or not aliases.issuperset(expected):
            raise ValueError("native tool identities disagree with the bank")


def bind_bank_role(row: Record, roles: dict[str, str]) -> None:
    role = string(row["role"])
    if row.get("source") in {"toolace", "hermes", "glaive"}:
        check_tool_families(row)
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
    if "messages" in row:
        names.add(identity(row["messages"]))
    if rendered is not None:
        names.update(
            (
                hashlib.sha256(rendered.encode()).hexdigest(),
                hashlib.sha256(" ".join(rendered.split()).encode()).hexdigest(),
                identity({"text": rendered}),
            )
        )
    return names
