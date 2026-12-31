import importlib.metadata
import importlib.util
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

import audit
import bridge
import prompts
import torch
from glimmer_writer.spec import (
    GLIMMER_EOG_IDS,
    GLIMMER_HF_TARGET_LAYER_IDS,
    GLIMMER_TEMPLATE_SHA256,
    validate_non_iq3_target,
)
from prompts import MODEL, SLOT, TOKENIZER, Official, require

from bitdraft.data import protection
from bitdraft.data.protection import canonical_identity
from bitdraft.data.writer import load_bank
from bitdraft.io import canonical_json, file_ref, read_json, sha256_bytes, sha256_file

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "official-run"
LOADER = HERE.parent / "official-speed/accelerate_nv.py"
LOADER_SHA256 = "139161ed03f8f94cc43596901785832537e757257d8eb18f299851b387c1cda7"
DEFER_ABOVE = 2048
ASSISTANT = MODEL.with_name(MODEL.name + "-assistant")
TARGET = "c89f471349b198c07e0f36ea39ec126a2cd3b3a19fb59cdb9ad1d9e45229269d"
SUMS = "508103cedf4a7f68884115d3908a276dcc905ca9de200b347efb7e4146fae2c9"
PINS = {
    "deps/transformers/models/muse_glimmer/modeling_muse_glimmer.py": "0bdd4135a84c2e8a985b8f967cb3b7d69eadea74a155db03725578f718e66825",
    "deps/transformers/cache_utils.py": "ecba41a19b244632e40e74569747deaa3128ea3ac16c1271dd07da6e0dfb6a2f",
    "native.py": "f3286adb8468eae557a082b19c0e3cf18ce56567ba406ac0d404f18e299145da",
    "pilot.py": "ff5fe0076fdc5949e612e778a7341d66f520f1a8da8e23fcf7bc8a362db6f371",
    "deps.lock": "94a455b6a58914d92aec31325dd6c3e60fc105cbcd1057acb3f49748448a2ef9",
    "env": "612693ccd40cdd64807b72fdd27c4d7ce5374f2c6436ba7f8ffa6d46cbaed782",
}


def packages():
    path = MODEL.parent / "SHA256SUMS"
    require(sha256_file(path) == SUMS, "official checksums changed")
    result = {}
    for model in (MODEL, ASSISTANT):
        lines = [
            line
            for line in path.read_text().splitlines()
            if line.split()[1].startswith(model.name + "/")
        ]
        for line in lines:
            digest, name = line.split()
            require(sha256_file(model.parent / name) == digest, f"official file changed {name}")
        result[model.name] = dict(files=lines, sha256=canonical_identity(lines))
        print("verified package", model.name, len(lines), canonical_identity(lines), flush=True)
    require(result[MODEL.name]["sha256"] == TARGET, "unexpected target")
    validate_non_iq3_target(target_sha256=TARGET, target_name=MODEL.name)
    dc = read_json(ASSISTANT / "config.json")
    require(
        dc["rms_norm_eps"] == 1e-5
        and dc["dflash_config"]["mask_token_id"] == 201818
        and tuple(dc["dflash_config"]["target_layer_ids"]) == GLIMMER_HF_TARGET_LAYER_IDS
        and set(read_json(MODEL / "generation_config.json")["eos_token_id"]) == GLIMMER_EOG_IDS,
        "official architecture mismatch",
    )
    return result


def checked_loader():
    source = LOADER.read_bytes()
    require(
        not LOADER.is_symlink() and sha256_bytes(source) == LOADER_SHA256, "changed accelerator"
    )
    return source


def accelerator():
    source = checked_loader()
    spec = importlib.util.spec_from_file_location("accelerate_nv", LOADER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(source, str(LOADER), "exec"), module.__dict__)
    return module


def runtime():
    checked_loader()
    require(
        __debug__ and os.environ["PYTHONHASHSEED"] == "0" and os.environ["HF_HUB_OFFLINE"] == "1",
        "use run",
    )
    for name, digest in PINS.items():
        require(sha256_file(PILOT / name) == digest, f"changed pilot dependency {name}")
    versions = {
        k: importlib.metadata.version(k)
        for k in ("transformers", "safetensors", "torch", "triton", "tokenizers", "numpy", "jinja2")
    }
    require(versions["transformers"] == "5.27.1", "wrong transformers version")
    require(
        (versions["torch"], versions["triton"], versions["safetensors"])
        == ("2.14.0", "3.8.0", "0.8.0")
        and torch.version.cuda == "13.0"
        and os.environ["PYTORCH_ALLOC_CONF"] == "expandable_segments:True",
        "unqualified accelerator stack",
    )
    paths = [
        LOADER,
        HERE / "run",
        HERE / "main.py",
        HERE / "inputs.py",
        HERE / "capture.py",
        HERE / "store.py",
        prompts.HERE / "prompts.py",
        prompts.HERE / "bridge.py",
        prompts.HERE / "dependencies.sha256",
        audit.HERE / "audit.py",
        *sorted((HERE.parent / "writer/glimmer_writer").glob("*.py")),
        *[
            HERE.parents[2] / "bitdraft/data" / f
            for f in ("streams.py", "replay.py", "writer.py", "protection.py")
        ],
        HERE.parents[2] / "bitdraft/io.py",
    ]
    return dict(
        pilot=PINS,
        accelerator=dict(
            sha256=LOADER_SHA256,
            loader="accelerate_nv.load",
            backend="pread",
            fast_pack=True,
            tiled_rows=3072,
            defer_above=DEFER_ABOVE,
            device="NVIDIA GeForce RTX 5080",
            allocator=os.environ["PYTORCH_ALLOC_CONF"],
            cuda=torch.version.cuda,
        ),
        dependencies={os.path.relpath(p, HERE): sha256_file(p) for p in paths},
        versions=versions,
        python=platform.python_version(),
    )


@dataclass(frozen=True)
class Reviewed:
    items: list
    tokenizer: Official
    pins: dict
    exclusions: bytes


def review(folder, audit_folder, pins, first, count, *, fixture=None):
    require(not folder.is_symlink() and folder.is_dir(), "review directory missing or redirected")
    require(sha256_file(folder / "review.json") == pins["review"], "wrong review digest")
    require(sha256_file(audit_folder / "report.json") == pins["audit"], "wrong audit digest")
    meta = read_json(folder / "review.json")
    report = read_json(audit_folder / "report.json")
    require(
        meta["schema"] == "glimmer-token-review-v1"
        and meta["status"] == report["status"] == "provisional_review_only"
        and meta["generation_approved"] is meta["calibration_released"] is False
        and meta["isolation_certified"] is report["isolation_certified"] is False
        and meta["audit_sha256"] == pins["audit"]
        and meta["audit_code"] == report["code"] == sha256_file(Path(audit.__file__))
        and meta["upstream_gaps"] == report["gaps"] == audit.GAPS
        and meta["bank"] == report["bank"]
        and meta["seed"] == report["seed"] == audit.SEED
        and meta["tokenizer_sha256"] == TOKENIZER
        and meta["template_sha256"] == GLIMMER_TEMPLATE_SHA256
        and meta["cutoff_date"] == "2026-02-28"
        and meta["current_date"] is None
        and meta["slot_context"] == SLOT
        and meta["reasoning"] == {"false": "low", "true": "high"}
        and meta["code"]
        == {
            k: sha256_file(prompts.HERE / k)
            for k in ("bridge.py", "prompts.py", "dependencies.sha256", "run")
        },
        "review provenance mismatch",
    )
    files = meta["files"]
    require(
        set(files)
        == {n + ".jsonl" for n in bridge.DRAWS}
        | {"calibration-reserve.json", "prompt-ids.jsonl", "protection.json"},
        "review file set",
    )
    for name, ref in files.items():
        path = folder / name
        require(not path.is_symlink() and file_ref(path, folder) == ref, f"review drift {name}")
    require(pins["screen"] == files["screen.jsonl"]["sha256"], "wrong screen digest")
    spec = read_json(audit.SPEC) if fixture is None else fixture
    unit = spec["production"]["stage_size"]
    total = unit * 10
    require(
        0 <= first < first + count <= total and total == meta["draws"]["screen"]["after"]["rows"],
        "invalid screen range",
    )
    if fixture is None:
        bridge.pins()
        require(
            total == 10000
            and sha256_file(audit_folder / "quarantine.jsonl") == report["quarantine_sha256"],
            "audit quarantine mismatch",
        )
        guard, source = audit.load()
        require(
            meta["audit_pins"] == report["pins"] == source["pins"]
            and report["coverage"] == source["coverage"],
            "audit inputs changed",
        )
    else:
        guard = audit.Guard([], [])
    excluded = folder / "protection.json"
    reserved = read_json(folder / "calibration-reserve.json")
    protected = protection.protected_names(excluded)
    require(
        "heldout24" in protected
        and guard.ids <= protected
        and read_json(excluded)["isolation_certified"] is False
        and reserved["schema"] == "review-only-calibration-reserve-v1"
        and reserved["isolation_certified"] is False
        and reserved["calibration_sha256"] == report["bank"]["calibration.jsonl"]
        and len(reserved["reserved"])
        == meta["calibration_reserved"]
        == report["audit"]["cal"]["rows"]
        and all({r["id"], r["token_sha256"]} <= protected for r in reserved["reserved"]),
        "missing exclusions",
    )
    guard.ids.update(protected)
    screen = folder / "screen.jsonl"
    rows, loaded_protected = load_bank(screen, "train", 0, order="bank")
    require(
        len(rows) == total
        and loaded_protected == protected
        and bridge.describe(rows) == meta["draws"]["screen"]["after"],
        "wrong train membership",
    )
    tok = Official()
    items = []
    for i, (row, entry) in enumerate(
        zip(rows, bridge.lines(folder / "prompt-ids.jsonl"), strict=True)
    ):
        require(
            row["protection"] == files["protection.json"]
            and row["isolation_certified"] is False
            and (row["stage"], row["order"]) == divmod(i, unit)
            and row["token_sha256"]
            == entry["token_sha256"]
            == canonical_identity({"tokens": entry["tokens"]})
            and row["id"] == entry["id"]
            and len(entry["tokens"]) == row["input_tokens"],
            f"ledger mismatch at {i}",
        )
        if not first <= i < first + count:
            continue
        raw = {k: v for k, v in row.items() if k not in prompts.RESERVED}
        raw.update(
            stage=row["bank_stage"],
            order=row["bank_order"],
            tokenization="target-independent-provisional",
        )
        flags, _ = guard.check(raw)
        require(not flags, f"protected at {i} {flags}")
        encoded, keys = prompts.encode(raw, tok, spec)
        expected = encoded | dict(
            bank_stage=raw["stage"],
            bank_order=raw["order"],
            stage=i // unit,
            order=i % unit,
            protection=files["protection.json"],
            isolation_certified=False,
        )
        require(
            canonical_json(row) == canonical_json(expected)
            and keys.isdisjoint(protected)
            and not prompts.too_long(row, spec),
            f"binding failure at {i}",
        )
        items.append(tok.verify(row, entry["tokens"]))
    require(len(items) == count and sha256_file(screen) == pins["screen"], "screen changed")
    exclusions = excluded.read_bytes()
    require(
        sha256_bytes(exclusions) == files["protection.json"]["sha256"],
        "protection changed",
    )
    return Reviewed(
        items,
        tok,
        pins
        | dict(files=files, first=first, count=count, gaps=audit.GAPS, fixture=fixture is not None),
        exclusions,
    )
