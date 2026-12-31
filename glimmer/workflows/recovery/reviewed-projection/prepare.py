from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import fixtures
import reviewed_input as reader
import torch
from sealed_input import check_spec, regular, require
from source_rows import HERE, SHORT_REF, plan_rows
from test_reviewed import PINS as SHORT

from bitdraft.data.protection import canonical_identity
from bitdraft.io import canonical_json, read_json, sha256_file

MIXED = reader.Pins(
    SHORT.audit,
    "7d7f69d6747996180ef355682a5a734de2a5f4e3aaff23f2c62375cec944ff92",
    "9b340dc9985a57dcb0a14959f96b7769451c452ff2b66dbe458146bcc2da2f81",
    "66726708a3b4282ff2cc327f513ce859292a492bb73546dfdb816a0fafb1ef4e",
    0,
    5,
)
SUITES = {"short02": SHORT, "mixed01": MIXED}


def mixed_rows(audit, fixture):
    pins = MIXED
    root = reader.WRITER / "synthetic/mixed01"
    require(
        os.environ["CUDA_VISIBLE_DEVICES"] == ""
        and not torch.cuda.is_initialized()
        and torch.get_num_threads() <= 2,
        "CPU verification only",
    )
    with reader.store.locked(root, False):
        reader._layout(root, pins)
        seal = regular(root / "complete.json")
        require(sha256_file(seal) == pins.complete, "mixed completion")
        done = read_json(seal)
        require(check_spec(root, done)[:3] == ("raw", 0, 5), "mixed spec")
        spec = read_json(regular(root / "specification.json"))
    runtime = reader.inputs.runtime()
    require(canonical_identity(runtime) == reader.RUNTIME, "mixed writer runtime")
    runtime["fixture"] = dict(suite="mixed", sha256=sha256_file(reader.WRITER / "fixtures.py"))
    data = reader._review(audit / "review", audit, pins, fixture)
    expected = reader.store.specification(data, runtime, spec["packages"], "raw", "resident")
    require(
        canonical_json(expected) == canonical_json(spec)
        and canonical_identity(expected["settings"]) == reader.RAW_RESIDENT
        and canonical_identity(expected) == done["run_sha256"],
        "mixed binding",
    )
    require(reader.store.run(root, data, expected, "verify", 0) is True, "mixed incomplete")
    with reader.store.locked(root, False):
        reader._layout(root, pins)
        reader.store.verify_equal(seal, canonical_json(done))
        reader.store.verify_equal(root / "specification.json", canonical_json(expected))
        for i, (item, entry) in enumerate(zip(data.items, done["rows"], strict=True)):
            yield reader._read(root, item, data.tokenizer, pins, expected, entry, i)


def suite(name):
    pins = SUITES[name]
    root = reader.WRITER / "synthetic" / name
    with TemporaryDirectory(dir=HERE) as tmp:
        audit = Path(tmp)
        upstream, spec = fixtures.fixture(audit, mixed=name == "mixed01")
        require(upstream == pins.upstream, "fixture drift")
        rows = (
            mixed_rows(audit, spec)
            if name == "mixed01"
            else reader._checked(root, audit / "review", audit, pins, fixture=spec)
        )
        return plan_rows(rows, pins, True)


def prepare():
    require(
        __debug__ and not torch.cuda.is_initialized() and len(os.sched_getaffinity(0)) <= 2,
        "CPU wrapper",
    )
    data = {name: suite(name) for name in SUITES}
    ref = read_json(SHORT_REF)
    for item in ref["greedy_prefix"] + ref["sampled_label_agreement"]:
        old = item["meta"]
        m = data["short02"][old["index"]]["meta"]
        require(
            all(m[k] == v for k, v in old.items() if k not in ("pins", "run_sha256")),
            "short binding",
        )
    for name, rows in data.items():
        print(
            "verified",
            name,
            [(e["meta"]["prompt"], e["meta"]["stored"], e["alignment"]) for e in rows],
        )
    require(not torch.cuda.is_initialized(), "unexpected CUDA")
    return data


if __name__ == "__main__":
    require(len(sys.argv) == 1, "fixed schedule")
    data = prepare()
    with (HERE / "plan.json").open("xb") as out:
        out.write(canonical_json(data))
    print("plan", sha256_file(HERE / "plan.json"))
