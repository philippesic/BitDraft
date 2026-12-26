from pathlib import Path

import pytest

from benchmarks.comparison import Comparison
from benchmarks.native import file_reference
from benchmarks.runtime_policy import arguments
from benchmarks.serving import server_arguments
from bitdraft.contracts import sequence
from bitdraft.records import canonical, identity, read
from tests.test_arm_depths import LEGACY_PROTOCOL
from tests.test_references import evidence


def declare(path: Path, shortlists: object, **extra: object) -> Comparison:
    raw = read(path)
    raw.pop("shortlists", None)
    if shortlists is not None:
        raw["shortlists"] = shortlists
    raw.update(extra)
    path.write_bytes(canonical(raw))
    return Comparison.load(path)


def flag(argv: list[str]) -> str | None:
    return (
        argv[argv.index("--spec-draft-shortlist") + 1] if "--spec-draft-shortlist" in argv else None
    )


def test_omitted_shortlist_keeps_the_legacy_protocol_and_server_arguments(tmp_path: Path) -> None:
    spec = Comparison.load(evidence(tmp_path))
    protocol = spec.reference_protocol()
    pinned = {**protocol, "serving": ["source", *sequence(protocol["serving"])[1:]]}
    assert spec.shortlists == () and identity(pinned) == LEGACY_PROTOCOL
    assert "arm_shortlists" not in protocol and "shortlist" not in spec.arm_protocol("baseline")
    assert flag(server_arguments(spec, spec.arms[1], 1)) is None
    assert arguments(Path("s"), Path("t"), Path("d"), 16, 3, 1) == arguments(
        Path("s"), Path("t"), Path("d"), 16, 3, 1, shortlist=None
    )
    with pytest.raises(ValueError, match="needs a drafter"):
        arguments(Path("s"), Path("t"), None, 16, 3, 1, shortlist=Path("x"))


def test_declared_shortlist_binds_identity_and_serves_only_its_arm(tmp_path: Path) -> None:
    path = evidence(tmp_path)
    legacy = Comparison.load(path)
    (tmp_path / "shortlist.i32").write_bytes(bytes(8))
    sidecar = file_reference(tmp_path / "shortlist.i32")
    spec = declare(path, {"baseline": sidecar})
    digest = str(sidecar["sha256"])
    assert spec.reference_protocol() == {
        **legacy.reference_protocol(),
        "arm_shortlists": {"baseline": digest},
    }
    assert spec.arm_protocol("target") == legacy.arm_protocol("target")
    drafted = spec.arm_protocol("baseline")
    assert drafted["shortlist"] == digest
    assert flag([str(v) for v in sequence(drafted["draft_arguments"])]) == "shortlist"
    assert flag(server_arguments(spec, spec.arms[1], 1)) == str(tmp_path / "shortlist.i32")
    assert flag(server_arguments(spec, spec.arms[0], 1)) is None
    spec.verify()
    for invalid in ({"target": sidecar}, {"missing": sidecar}, {}):
        with pytest.raises(ValueError, match="shortlist"):
            declare(path, invalid)
    with pytest.raises(ValueError, match="draft-dflash"):
        declare(path, {"baseline": sidecar}, speculation={"baseline": "draft-dspark"})
