import importlib.util
import subprocess
import sys
import time

import inputs
import store
import torch
from capture import Engine, memory
from main import local, synthetic
from prompts import require
from safetensors.torch import load_file

from bitdraft.data.protection import canonical_identity
from bitdraft.io import canonical_json, file_ref, read_json, sha256_file

REFERENCE = inputs.HERE.parent / "official-writer"
SEALS = {
    "raw": "07e745feaee5fa730912659de106e8765aaf7670265ba6a3d0de6369e90db95a",
    "fused": "378dcbd4f4b17fefefa20db819ae44917c9eb3ad196f158c3ded03a9782fc6f3",
}


def compare(folder, kind):
    ref = REFERENCE / "synth1" / kind
    require(sha256_file(ref / "complete.json") == SEALS[kind], "changed synth1 seal")
    seal = read_json(ref / "complete.json")
    require(
        canonical_identity(read_json(ref / "specification.json")) == seal["run_sha256"],
        "reference spec",
    )
    require(read_json(folder / "complete.json")["shards"] == seal["shards"], "shard mismatch")
    for entry in seal["rows"]:
        rel = f"rows/{entry['index']:05d}"
        old, new = ref / rel, folder / rel
        names = ("record.json", "capture.safetensors")
        require(
            [file_ref(old / k, old) for k in names] == entry["files"]
            and (old / "receipt.json").read_bytes() == canonical_json(entry["files"]),
            "changed synth1 row",
        )
        expected, actual = [read_json(root / names[0]) for root in (old, new)]
        actual.pop("dispatch")
        require(
            actual.pop("run_sha256") == read_json(folder / "complete.json")["run_sha256"],
            "new binding",
        )
        require(
            expected.pop("run_sha256") == seal["run_sha256"] and expected == actual,
            "synth1 metadata",
        )
        a, b = [load_file(root / names[1]) for root in (old, new)]
        require(
            a.keys() == b.keys()
            and all(
                a[k].dtype == b[k].dtype
                and torch.equal(a[k].view(torch.uint8), b[k].view(torch.uint8))
                for k in a
            ),
            "synth1 bytes",
        )
    store.log(
        "synth1",
        kind=kind,
        rows=len(seal["rows"]),
        decisions=seal["decisions"],
        stored=seal["stored"],
        seal=SEALS[kind],
    )


def short(folder):
    require(
        not folder.exists() and not folder.with_name(folder.name + "-fused").exists(),
        "use fresh directories",
    )
    subprocess.run(
        [
            inputs.HERE / "run",
            "generate",
            folder.name,
            "--synthetic",
            "short",
            "--count",
            "4",
            "--budget-gib",
            "1",
            "--max-new",
            "1",
        ],
        check=True,
    )
    first = folder / "rows/00000/record.json"
    saved = first.stat()
    require(
        len(list((folder / "rows").iterdir())) == 1 and not (folder / "complete.json").exists(),
        "prefix",
    )
    runtime = inputs.runtime()
    data = synthetic(runtime, "short", 0, 4)
    packages = inputs.packages()
    engine = Engine("resident")
    for kind in ("raw", "fused"):
        run_dir = folder if kind == "raw" else folder.with_name(folder.name + "-fused")
        spec = store.specification(data, runtime, packages, kind, "resident")
        for action, factory in (
            ("generate", lambda _: engine),
            ("generate", None),
            ("verify", None),
            ("replay", lambda _: engine),
        ):
            require(store.run(run_dir, data, spec, action, store.GIB, factory), action)
        compare(run_dir, kind)
    require(
        (first.stat().st_ino, first.stat().st_mtime_ns) == (saved.st_ino, saved.st_mtime_ns),
        "prefix overwritten",
    )
    print("restart verified")


def control(folder):
    runtime = inputs.runtime()
    data = synthetic(runtime, "mixed", 0, 5)
    spec = store.specification(data, runtime, inputs.packages(), "raw", "resident")
    require(store.run(folder, data, spec, "verify", 2 * store.GIB), "mixed seal")
    path = REFERENCE / "capture.py"
    require(
        sha256_file(path) == "35fbe0ed96d175dbfb0282707c5113704bbb9e4e6094c84136cab70369db7e78",
        "changed reference",
    )
    source = importlib.util.spec_from_file_location("reference_capture", path)
    old = importlib.util.module_from_spec(source)
    source.loader.exec_module(old)
    engine = old.Engine("streamed")
    accelerated = ("fast_pack", "tiled_head", "deferred", "restored")
    with store.locked(folder, False):
        for i, item in enumerate(data.items):
            meta, _, value = store.load_row(folder / f"rows/{i:05d}", item, data.tokenizer, i, spec)
            t = time.monotonic()
            result = engine.generate(item, "raw", replay=meta["generated"])
            seconds = time.monotonic() - t
            counters = {k: engine.p.counts[k] for k in accelerated}
            require(not any(counters.values()) and not engine.head.w.is_cuda, "accelerated control")
            require(
                result.counts == meta["counts"]
                and result.generated == meta["generated"]
                and result.raw_sha256 == meta["raw_sha256"]
                and result.logits_sha256 == meta["logits_sha256"]
                and torch.equal(result.feature.view(torch.uint8), value.view(torch.uint8)),
                f"control mismatch at {i}",
            )
            store.log(
                "streamed_match",
                index=i,
                decisions=len(result.generated),
                counts=result.counts,
                dispatch=counters,
                seconds=seconds,
                memory=memory(),
            )
            del result, value


if __name__ == "__main__":
    action, name = sys.argv[1:]
    task = {"qualify": short, "control": control}[action]
    task(inputs.HERE / "synthetic" / local(name))
    print("qualification complete")
