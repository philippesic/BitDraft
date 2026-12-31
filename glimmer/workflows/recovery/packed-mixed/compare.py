import json
import math
import re
from collections import Counter
from pathlib import Path

import archive
import torch
from archive import LABELS, PACKED, SEAL, SPEC, WIDTH
from reader import BANK, HERE, RECORD, LiveArchive
from sealed_input import MASKS, locked, require
from train_input import int8_roundtrip

from bitdraft.io import read_json, sha256_file

R = HERE.parent
STREAMED = R / "fast-writer/fw-control01.log"
OFFLINE = R / "packed-writer/banks/mixed01"


def events(path, name):
    return [
        json.loads(line[len(name) + 1 :])
        for line in path.read_text().splitlines()
        if line.startswith(name + " {")
    ]


def trace():
    trace = (HERE / "write.trace").read_text()
    require(
        not re.search(
            r"capture\.safetensors|/synthetic/|/archives/|/packed-writer/banks/|/fast-writer/runs/|\.bf16\"",
            trace,
        ),
        "control or capture access",
    )
    creates = [line.split('"')[1] for line in trace.splitlines() if "O_CREAT" in line]
    require(
        all(p.startswith((str(HERE) + "/", "/proc/self/")) for p in creates), "unaccounted write"
    )
    staged = [p for p in creates if p.startswith(str(BANK) + "/")]
    moves = [
        line.split('"')
        for line in trace.splitlines()
        if " rename(" in line and str(BANK) + "/" in line and "/.tmp-" in line
    ]
    require(
        len(staged) == 27 and sorted(staged) == sorted(line[1] for line in moves), "bank writes"
    )
    output = Counter(Path(line[3]).name for line in moves)
    require(
        output
        == Counter(
            {
                RECORD: 5,
                LABELS: 5,
                PACKED: 5,
                "receipt.json": 5,
                SEAL: 1,
                SPEC: 1,
                "live.json": 1,
                "official-nvfp4.json": 1,
                "protection.json": 1,
                "streams-00000.json": 1,
                "streams-00000.receipt": 1,
            }
        ),
        "outputs",
    )
    print("traced bank publications", output)
    (result,) = events(HERE / "write.log", "result")
    require(
        result["pin"] == sha256_file(BANK / SEAL) and result["sealed"] and result["reused"] == 0,
        "live result",
    )
    require(
        result["totals"]
        == dict(
            embedding_rows=10610,
            a4=411684,
            fast_pack=411684,
            lm_head=2637,
            tiled_head=2637,
            deferred=2,
            restored=2,
            fc=0,
            kept=2634,
            generated=5,
            blocks=167,
        ),
        "execution",
    )
    print(result)


def storage(path):
    items = [path, *path.rglob("*")]
    require(not any(p.is_symlink() for p in items), "link")
    files = [p for p in items if p.is_file()]
    print(
        path.relative_to(R),
        dict(
            files=len(files),
            bytes=sum(p.stat().st_size for p in files),
            allocated=sum(p.stat().st_blocks * 512 for p in items),
            seal=sha256_file(path / SEAL),
        ),
    )


def same(*files):
    require(len({sha256_file(p) for p in files}) == 1, str(files))


def compare():
    trace()
    old = archive.Archive("mixed01")
    source = old.source
    live = LiveArchive()
    require(
        sha256_file(STREAMED) == "a436587eb4ea953d38faf0179b85a95d0ed4e45e94f97d54645285aea22c78e8",
        "historical replay log",
    )
    (checked,) = events(STREAMED, "verified")
    require(checked["complete_sha256"] == source.complete_sha256, "replay identity")
    reference = events(STREAMED, "streamed_match")
    require(len(reference) == len(source.rows) == len(live.rows) == 5, "coverage")
    with locked(source.root), locked(old.root), locked(BANK), locked(OFFLINE):
        for name in (
            SPEC,
            "protection.json",
            "official-nvfp4.json",
            "shards/streams-00000.json",
            "shards/streams-00000.receipt",
        ):
            same(BANK / name, source.root / name, OFFLINE / "origin" / name)
        same(OFFLINE / SEAL, old.root / SEAL)
        same(OFFLINE / SPEC, old.root / SPEC)
        diff = energy = square = 0
        for i, row in enumerate(source.rows):
            key = f"{i:05d}"
            folder = BANK / "rows" / key
            same(folder / RECORD, source.root / "rows" / key / RECORD, OFFLINE / key / RECORD)
            meta = read_json(folder / RECORD)
            check = reference[i]
            require(
                check["index"] == i
                and check["counts"] == meta["counts"]
                and check["decisions"] == len(meta["generated"])
                and not any(check["dispatch"].values()),
                "replay counters",
            )
            for pin in old.receipts[i]["files"]:
                name = pin["path"]
                require(sha256_file(folder / name) == pin["sha256"], "historical payload pin")
                same(folder / name, old.root / key / name, OFFLINE / key / name)
            name, original = source.read(i)
            actual, packed = live.read(i)
            require(actual == name and set(original) == set(packed), "identity")
            for field in (*MASKS, "tokens"):
                require(
                    torch.equal(original[field], packed[field])
                    and original[field].dtype == packed[field].dtype,
                    field,
                )
            for raw, got in zip(original["raw"].split(64), packed["raw"].split(64), strict=True):
                expected = int8_roundtrip(raw)
                require(
                    torch.equal(got.view(torch.int16), expected.view(torch.int16)), "round trip"
                )
                diff += (raw != got).sum().item()
                energy += raw.float().square().sum(dtype=torch.float64).item()
                square += (raw.float() - got.float()).square().sum(dtype=torch.float64).item()
            del original, packed, raw, got, expected
            print(
                i,
                row.category,
                row.length,
                len(meta["generated"]),
                meta["raw_sha256"],
                meta["logits_sha256"],
                sha256_file(folder / PACKED),
            )
        n = sum(r.length for r in live.rows) * WIDTH
        print(
            dict(
                values=n,
                masks=len(MASKS),
                different_from_bf16=diff,
                relative_l2=math.sqrt(square / energy),
                tap_bytes=sum(p.stat().st_size for p in BANK.glob("rows/*/" + PACKED)),
            )
        )
        for path in (BANK, source.root, old.root, OFFLINE):
            storage(path)


if __name__ == "__main__":
    compare()
