import json
from dataclasses import asdict
from pathlib import Path

from sealed_input import SealedRun, locked, require

from bitdraft.io import canonical_json, file_ref, read_json, sha256_file

D = Path(__file__).resolve().parent
BANK = D / "short02"
OLD = D.parent / "int8-store/archives/short02"
BF = D.parent / "fast-writer/synthetic/short02"
ORIGINAL = "0431d4739b501647fea3cba6602aaa0ca7bb52ca66ff3006ea20802179e8fb84"
ARCHIVE = "de9d79070ac20198f28edcc7e16cacf2575ae1cf8c110ada74d98ac45a260d62"
SPEC = "specification.json"
SEAL = "complete.json"


def size(root):
    files = [p for p in root.rglob("*") if p.is_file()]
    return dict(
        files=len(files),
        logical=sum(p.stat().st_size for p in files),
        allocated=sum(p.stat().st_blocks * 512 for p in [root, *root.rglob("*")]),
    )


def compare():
    run = SealedRun.open(BF, ORIGINAL)
    run.verify_all()
    require(sha256_file(OLD / SEAL) == ARCHIVE, "archive seal")
    control = read_json(OLD / SEAL)
    require(
        sha256_file(OLD / SPEC) == control["specification_sha256"]
        and read_json(OLD / SPEC)["complete_sha256"] == ORIGINAL,
        "old spec",
    )
    other = D / "restart"
    for root in [BANK, other]:
        require(not any(p.is_symlink() for p in root.rglob("*")), "links")

    def inventory(root):
        return {p.relative_to(root): sha256_file(p) for p in root.rglob("*") if p.is_file()}

    require(inventory(BANK) == inventory(other), "restart drift")
    for name in [
        SPEC,
        "official-nvfp4.json",
        "protection.json",
        "shards/streams-00000.json",
        "shards/streams-00000.receipt",
    ]:
        require((BANK / name).read_bytes() == (BF / name).read_bytes(), name)
    for row, receipt in zip(run.rows, control["rows"], strict=True):
        key = f"{row.index:05d}"
        folder = BANK / "rows" / key
        require(
            (folder / "record.json").read_bytes()
            == (BF / "rows" / key / "record.json").read_bytes(),
            "record",
        )
        require(
            (OLD / key / "receipt.json").read_bytes() == canonical_json(receipt)
            and receipt["source"] == asdict(row),
            "receipt",
        )
        for name, pin in zip(["taps5.i8g128", "labels.safetensors"], receipt["files"], strict=True):
            require(
                file_ref(OLD / key / name, OLD / key) == pin
                and (folder / name).read_bytes() == (OLD / key / name).read_bytes(),
                name,
            )
    print("matched 4 records, 5 origin files, 4 labels, 4 packed files, all resumed files")
    print("tap bytes", sum(p.stat().st_size for p in BANK.glob("rows/*/taps5.i8g128")))
    for root in [BANK, other, BF, OLD]:
        print(root.relative_to(D.parent), size(root), sha256_file(root / SEAL))


def trace():
    pids = set()
    for phase, expected in zip(("first", "resume", "full", "replay"), (1, 3, 4, 0), strict=True):
        events = (D / f"{phase}.trace").read_text().splitlines()
        (result,) = [
            json.loads(line[7:])
            for line in (D / f"{phase}.log").read_text().splitlines()
            if line.startswith("result ")
        ]
        pids.add(result["pid"])
        require(
            not any(
                any(
                    part in line
                    for part in (
                        "capture.safetensors",
                        "/synthetic/",
                        "/archives/",
                        "/packed-writer/banks/",
                        "/fast-writer/runs/",
                        '.bf16"',
                    )
                )
                for line in events
            ),
            "control access",
        )
        created = [line for line in events if "O_CREAT" in line and "/rows/.pending/" in line]
        renamed = [line for line in events if "rename" in line and "/rows/.pending/" in line]
        require(len(created) == len(renamed) == 4 * expected, "row files")
        require(
            sorted(line.split('"')[1] for line in created)
            == sorted(line.split('"')[1] for line in renamed),
            "unaccounted staging",
        )
        creates = [line.split('"')[1] for line in events if "O_CREAT" in line]
        require(
            all(path.startswith((str(D) + "/", "/proc/self/")) for path in creates),
            "unexpected output",
        )
        require(
            not any(path.endswith((".safetensors", ".bf16")) for path in creates), "intermediate"
        )
        require(
            sum("/short02/" in path or "/restart/" in path for path in creates)
            == 4 * expected + {"first": 4, "resume": 3, "full": 7, "replay": 0}[phase],
            "bank writes",
        )
        if phase in ("full", "replay"):
            require(
                result["totals"]
                == dict(
                    embedding_rows=654,
                    a4=10920,
                    fc=0,
                    lm_head=68,
                    blocks=3 * expected,
                    fast_pack=10920,
                    tiled_head=68,
                    kept=66,
                    deferred=0,
                    restored=0,
                    generated=4,
                ),
                "execution counts",
            )
            require(result["pin"] == sha256_file(BANK / SEAL), "live seal")

        for name in ("labels.safetensors", "record.json", "receipt.json", "taps5.i8g128"):
            require(sum(name in line for line in renamed) == expected, "publication")
        require(result["totals"]["blocks"] == 3 * expected, "block count")
        print(
            phase,
            result["pid"],
            len(events),
            "events",
            len(created),
            "stage creates",
            len(renamed),
            "file publishes",
        )
    require(
        len(pids) == 4 and (D / "before").read_bytes() == (D / "after").read_bytes(),
        "fresh restart",
    )


if __name__ == "__main__":
    with locked(BANK), locked(OLD), locked(BF), locked(D / "restart"):
        compare()
    trace()
