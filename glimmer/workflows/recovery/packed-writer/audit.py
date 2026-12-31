import argparse
import fcntl
import hashlib
import json
import os
import stat
import struct
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIB, GIB = 1 << 20, 1 << 30
WIDTH, MAX_N = 33280, 8192
FIXED, PER_TOKEN = 32 + WIDTH * 4, WIDTH + WIDTH // 128 * 2
LABEL_HEADER, RECEIPT_LIMIT, SEAL_LIMIT = 4096, 1536, 16 * MIB
PACKED, LABELS, RECORD, RECEIPT = (
    "taps5.i8g128",
    "labels.safetensors",
    "record.json",
    "receipt.json",
)
SPEC, SEAL = "specification.json", "complete.json"
FILES = {PACKED, LABELS, RECORD, RECEIPT}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, limit, expected=None):
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= limit,
        f"bad file {path}",
    )
    if expected is not None:
        with path.open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == expected, f"digest {path}")
    return path


PINS = json.loads(
    checked(
        HERE / "pins.json", MIB, "c9f06bc491dc8904f6d4e5c117f7c409079371170e1175560140f8c543b329f9"
    ).read_bytes()
)


@contextmanager
def lock(root, writing=False):
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, (fcntl.LOCK_EX if writing else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def inventory(path):
    require(path.is_dir() and not path.is_symlink(), f"bad directory {path}")
    return {p.name for p in path.iterdir()}


def metadata_limit(name):
    if name.endswith(".receipt"):
        return 4096
    if name.startswith("shards/") or name == "protection.json":
        return 64 * MIB
    return SEAL_LIMIT if name == SEAL else MIB


def check_metadata(root, pins):
    checked(root / SPEC, MIB, pins["spec"])
    origin = root / "origin"
    refs = pins["origin"]
    require(inventory(origin) == {s.split("/")[0] for s in refs}, "origin inventory")
    require(
        inventory(origin / "shards") == {s[7:] for s in refs if s.startswith("shards/")}, "shards"
    )
    for name, pin in refs.items():
        checked(origin / name, metadata_limit(name), pin)


def check_row(folder, pin):
    require(inventory(folder) == FILES, "row inventory")
    receipt = json.loads(checked(folder / RECEIPT, RECEIPT_LIMIT, pin).read_bytes())
    row = receipt["source"]
    checked(folder / RECORD, MIB, row["record_sha256"])
    n = row["length"]
    require(0 < n <= MAX_N, "row length")
    taps, labels = receipt["files"]
    require(taps["path"] == PACKED and taps["bytes"] == FIXED + PER_TOKEN * n, "packed geometry")
    require(labels["path"] == LABELS and labels["bytes"] <= 17 * n + LABEL_HEADER, "label geometry")
    for ref in (taps, labels):
        path = checked(folder / ref["path"], ref["bytes"], ref["sha256"])
        require(path.stat().st_size == ref["bytes"], "payload length")
    with (folder / PACKED).open("rb") as f:
        require(f.read(32) == struct.pack("<8sQIIQ", b"BDFC0001", n, WIDTH, 128, 0), "header")
        require(f.read(WIDTH * 4) == struct.pack("<f", 1.0) * WIDTH, "factors")
    return receipt


def verify(root, name):
    pins = PINS[name]
    with lock(root):
        require(
            inventory(root) == {SPEC, SEAL, "origin", *pins["rows"]},
            "incomplete or unexpected inventory",
        )
        seal = json.loads(checked(root / SEAL, SEAL_LIMIT, pins["seal"]).read_bytes())
        check_metadata(root, pins)
        rows = [check_row(root / key, pin) for key, pin in pins["rows"].items()]
        require(seal == dict(rows=rows, specification_sha256=pins["spec"]), "seal content")
        print(
            name,
            "offline verified",
            len(rows),
            "rows",
            sum(r["source"]["length"] for r in rows),
            "positions",
            pins["seal"],
        )
        return rows


def capacity(positions=15_121_094, rows=10_000):
    require(1 <= rows <= 10_000 and rows <= positions <= rows * MAX_N, "capacity geometry")
    shards = (rows + 99) // 100
    return dict(
        taps=positions * PER_TOKEN + rows * FIXED,
        supervision=positions * 17 + rows * LABEL_HEADER,
        records_receipts=rows * (MIB + RECEIPT_LIMIT),
        specs_manifests_seals=3 * MIB + 2 * SEAL_LIMIT + 64 * MIB,
        shards=shards * (64 * MIB + 4096),
        scratch=FIXED + (PER_TOKEN + 17) * MAX_N + LABEL_HEADER + MIB + RECEIPT_LIMIT,
        allocation_allowance=(5 * rows + 2 * shards + 32) * 65536,
        free_reserve=2 * GIB,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=[*PINS, "capacity"])
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if args.name == "capacity":
        plan = capacity()
        total = sum(plan.values())
        for label, size in plan.items():
            print(label, size, f"{size / GIB:.5f} GiB")
        print("budget", total, f"{total / GIB:.5f} GiB", "headroom", f"{696 - total / GIB:.5f} GiB")
        print("BF16 taps only", f"{15_121_094 * WIDTH * 2 / GIB:.5f} GiB")
    else:
        verify(args.root or HERE / "banks" / args.name, args.name)
