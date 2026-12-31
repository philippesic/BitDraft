from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Iterator
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path

import bridge
import capture
import inputs
import store
import torch
from prompts import SLOT, require

from bitdraft.data.protection import canonical_identity
from bitdraft.io import (
    canonical_json,
    integer,
    parse_json,
    read_json,
    record,
    sha256_bytes,
    sha256_file,
)

HERE = Path(__file__).resolve().parent
WRITER = HERE.parent / "fast-writer"
RUNTIME = "e72d173361b735d5d80340aa78dbc0ee19ba29fa5c993e42b4f39e65ffbf531a"
RAW_RESIDENT = "1e9aa432ff9e21830b79fedb321138e868fe8c0c51a3873d3e8835ca8b990e01"
ASSISTANT = "02500436e0662d12dfb03a25e93c2fb59941ed786d0abe055519dd6ccba6ca65"


@dataclass(frozen=True)
class Pins:
    audit: str
    review: str
    screen: str
    complete: str
    first: int
    count: int

    def __post_init__(self) -> None:
        for digest in (self.audit, self.review, self.screen, self.complete):
            require(
                isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest), "SHA-256 required"
            )
        require(
            0 <= integer(self.first) < self.first + integer(self.count) <= 10000, "screen range"
        )

    @property
    def upstream(self) -> dict[str, str]:
        return dict(audit=self.audit, review=self.review, screen=self.screen)


@dataclass(frozen=True)
class RawRow:
    raw: torch.Tensor
    tokens: torch.Tensor
    meta: dict

    def anchors(self, limit: int = 32) -> range:
        require(1 <= integer(limit) <= 32, "anchor limit")
        p = self.meta["prompt"]
        return range(p, min(p + limit, len(self.tokens) - 1))


def _directory(path: Path) -> None:
    require(path.resolve() == path and path.is_dir(), "missing or redirected directory")


def _regular(path: Path) -> None:
    require(not path.is_symlink() and path.is_file(), f"missing or linked {path.name}")


def _inventory(path: Path, files: set[str], dirs: set[str]) -> None:
    _directory(path)
    require({p.name for p in path.iterdir()} == files | dirs, f"inventory mismatch in {path.name}")
    for name in files:
        _regular(path / name)
    for name in dirs:
        _directory(path / name)


def _layout(root: Path, pins: Pins) -> None:
    _inventory(
        root,
        {"complete.json", "specification.json", "protection.json", "official-nvfp4.json"},
        {"rows", "shards"},
    )
    rows = {f"{i:05d}" for i in range(pins.first, pins.first + pins.count)}
    _inventory(root / "rows", set(), rows)
    for name in rows:
        _inventory(
            root / "rows" / name, {"record.json", "receipt.json", "capture.safetensors"}, set()
        )
    files = {
        f"streams-{i:05d}.{ext}"
        for i in range((pins.count + 99) // 100)
        for ext in ("json", "receipt")
    }
    _inventory(root / "shards", files, set())


def _binding(root: Path, pins: Pins, synthetic: bool) -> tuple[dict, dict]:
    _directory(root)
    with store.locked(root, False):
        seal = root / "complete.json"
        _regular(seal)
        require(seal.stat().st_size <= 16 << 20, "oversized completion")
        payload = seal.read_bytes()
        require(sha256_bytes(payload) == pins.complete, "complete digest")
        done = record(parse_json(payload.decode()))
        require(canonical_json(done) == payload, "noncanonical completion")
        path = root / "specification.json"
        _regular(path)
        require(path.stat().st_size <= 1 << 20, "oversized specification")
        spec = read_json(path)
        require(canonical_identity(spec) == done["run_sha256"], "run digest")
        bound = spec["inputs"]
        require(
            bound["fixture"] is synthetic and ("fixture" in spec["runtime"]) is synthetic,
            "fixture mismatch",
        )
        require(
            integer(bound["first"]) == pins.first
            and integer(bound["count"]) == pins.count
            and all(bound[k] == v for k, v in pins.upstream.items()),
            "upstream pins or range",
        )
        require(
            spec["schema"] == "glimmer-official-direct-v1"
            and spec["isolation_certified"] is False
            and spec["target"] == inputs.TARGET
            and canonical_identity(spec["settings"]) == RAW_RESIDENT,
            "official resident raw settings required",
        )
        _layout(root, pins)
    runtime = inputs.runtime()
    require(canonical_identity(runtime) == RUNTIME, "writer stack changed")
    if synthetic:
        runtime["fixture"] = dict(suite="short", sha256=sha256_file(WRITER / "fixtures.py"))
    require(canonical_json(runtime) == canonical_json(spec["runtime"]), "runtime mismatch")
    packages = spec["packages"]
    expected = {inputs.MODEL.name: inputs.TARGET, inputs.ASSISTANT.name: ASSISTANT}
    require(set(packages) == set(expected), "package inventory")
    for name, pin in expected.items():
        pkg = packages[name]
        require(pkg["sha256"] == canonical_identity(pkg["files"]) == pin, "package digest")
    return spec, done


def _review(folder: Path, audit: Path, pins: Pins, fixture: dict | None) -> inputs.Reviewed:
    _directory(audit)
    _regular(audit / "report.json")
    if fixture is None:
        _regular(audit / "quarantine.jsonl")
    files = {"review.json", "protection.json", "calibration-reserve.json", "prompt-ids.jsonl"}
    _inventory(folder, files | {f"{name}.jsonl" for name in bridge.DRAWS}, set())
    for path, digest in (
        (audit / "report.json", pins.audit),
        (folder / "review.json", pins.review),
    ):
        require(sha256_file(path) == digest, f"wrong {path.name} pin")
        doc = read_json(path)
        require(doc.get("training_approved", False) is False, "conflicting approval")
    data = inputs.review(folder, audit, pins.upstream, pins.first, pins.count, fixture=fixture)
    require(data.pins["fixture"] is (fixture is not None), "review fixture mismatch")
    return data


def _read(root: Path, item, tok, pins: Pins, spec: dict, entry: dict, index: int) -> RawRow:
    folder = root / "rows" / f"{index:05d}"
    _directory(folder)
    meta, refs, value = store.load_row(folder, item, tok, index, spec)
    require(
        canonical_json(dict(index=index, files=refs)) == canonical_json(entry),
        "row changed since verification",
    )
    require(
        canonical_json(meta["counts"])
        == canonical_json(capture.counts(item, meta["generated"], "raw")),
        "invalid counters",
    )
    stream = meta["stream_row"]["stream"]
    origin = stream["origin"]
    tokens = torch.tensor(stream["tokens"], dtype=torch.int64, device="cpu")
    p = len(item.prompt)
    require(
        origin["synthetic"] is spec["inputs"]["fixture"]
        and p == stream["prompt_tokens"]
        and p <= len(tokens) <= SLOT
        and value.device.type == "cpu"
        and value.is_contiguous(),
        "invalid raw record",
    )
    raw = value.clone()
    require(sha256_bytes(capture.raw_bytes(raw)) == meta["raw_sha256"], "copied tap digest")
    return RawRow(
        raw,
        tokens,
        dict(
            index=index,
            id=meta["stream_row"]["id"],
            synthetic=origin["synthetic"],
            purpose="offline diagnostics only",
            isolation_certified=False,
            training_approved=False,
            upstream_gaps=tuple(spec["inputs"]["gaps"]),
            pins=asdict(pins),
            run_sha256=meta["run_sha256"],
            target_sha256=spec["target"],
            target_precision=origin["target_precision"],
            features=spec["settings"]["features"],
            head=spec["settings"]["head"],
            settings_sha256=RAW_RESIDENT,
            hf_outputs=tuple(spec["settings"]["hf_outputs"]),
            record_sha256=refs[0]["sha256"],
            capture_sha256=refs[1]["sha256"],
            raw_sha256=meta["raw_sha256"],
            logits_sha256=meta["logits_sha256"],
            tokens_sha256=stream["tokens_sha256"],
            prompt_sha256=item.row["token_sha256"],
            prompt=p,
            stored=len(tokens) - p,
            mode="sampled_label_agreement" if item.temperature else "greedy_prefix",
            temperature=item.temperature,
            top_p=item.top_p,
            seed=item.seed,
            thinking=stream["thinking"],
            effort=origin["reasoning_effort"],
            cap=item.cap,
            stop=origin["stop_type"],
            terminal_id=meta["terminal_id"],
        ),
    )


def _checked(
    root: Path, review: Path, audit: Path, pins: Pins, *, fixture: dict | None = None
) -> Iterator[RawRow]:
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not torch.cuda.is_initialized()
        and torch.get_num_threads() <= 2,
        "use the CPU wrapper",
    )
    require(
        inputs.HERE == WRITER
        and Path(store.__file__).parent == WRITER
        and Path(capture.__file__).parent == WRITER,
        "wrong writer modules",
    )
    spec, done = _binding(root, pins, fixture is not None)
    data = _review(review, audit, pins, fixture)
    packages = inputs.packages() if fixture is None else spec["packages"]
    expected = store.specification(data, spec["runtime"], packages, "raw", "resident")
    require(canonical_json(spec) == canonical_json(expected), "unbound writer specification")
    require(store.run(root, data, expected, "verify", 0) is True, "incomplete run")
    with store.locked(root, False):
        _layout(root, pins)
        store.verify_equal(root / "complete.json", canonical_json(done))
        store.verify_equal(root / "specification.json", canonical_json(expected))
        for index, (item, entry) in enumerate(
            zip(data.items, done["rows"], strict=True), pins.first
        ):
            yield _read(root, item, data.tokenizer, pins, expected, entry, index)


def iter_reviewed(name: str, review: str, pins: Pins) -> Iterator[RawRow]:
    for value in (name, review):
        require(
            isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value),
            "plain local name required",
        )
    return _checked(WRITER / "runs" / name, bridge.HERE / review, bridge.AUDIT, pins)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify a reviewed official NVFP4 raw pilot for offline diagnostics"
    )
    parser.add_argument("name")
    parser.add_argument("--review", required=True)
    for key in ("audit", "review", "screen", "complete"):
        parser.add_argument(f"--{key}-sha256", required=True)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    pins = Pins(
        args.audit_sha256,
        args.review_sha256,
        args.screen_sha256,
        args.complete_sha256,
        args.first,
        args.count,
    )
    positions = stored = rows = 0
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        for row in iter_reviewed(args.name, args.review, pins):
            rows += 1
            positions += len(row.tokens)
            stored += row.meta["stored"]
    require(rows == pins.count, "incomplete iteration")
    print(
        json.dumps(
            dict(
                rows=rows,
                positions=positions,
                stored=stored,
                pins=asdict(pins),
                run_sha256=row.meta["run_sha256"],
                settings_sha256=RAW_RESIDENT,
                synthetic=False,
                upstream_gaps=row.meta["upstream_gaps"],
                isolation_certified=False,
                training_approved=False,
                purpose="offline diagnostics only",
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
