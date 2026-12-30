import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Barrier
from typing import Any

from bitdraft.clock import now
from bitdraft.config import fixed_slot_environment, qualified_runtime_env
from bitdraft.eval.metrics import json_sha256, reconcile, signature, verify_completion
from bitdraft.eval.verifier import mapped_files, validate_sampler_result
from bitdraft.io import (
    integer,
    number,
    read_json,
    record,
    resolve_ref,
    sequence,
    sha256_file,
    string,
    write_json,
)
from bitdraft.runtime.server import (
    completion_payload,
    cuda_identity,
    launch_server,
    port_number,
    request,
    server_argv,
)

Row = dict[str, Any]
INPUTS = Path(__file__).with_name("suite13-inputs.json")
INPUT_HASH = "b7f5b3b19eadae574fb6996f76f3977d8ed978b523f1fcc196ae93146bc34e46"
FIXED = "stock-concurrency-1227/fixed/"
BINS = FIXED + "bin/"
ENV = {"BITDRAFT_PREFILL": "1", "BITDRAFT_VECTOR": "1", "BITDRAFT_BATCH_TRACE": "0"}
MODELS = dict(
    target="models/qwen35-4b-mtp-nvfp4.gguf",
    stock="models/dflash-4b-q4km.gguf",
    w1m="release/hf-staging/Qwen3.5-4B-BitDraft-W1_M.gguf",
    wsp="wsp-clean/W1_M-WSP.gguf",
)
WITNESSES = ("none", "dflash", "w1m", "wsp")
DEFAULT_WITNESS: dict[str, str] = {
    "target": "none",
    "stock": "dflash",
    "w1m": "w1m",
    "wsp": "wsp",
}
TOKENIZER = "runtime-fix-1227/helpers/bin/binary-tokenize"
VERIFIER = "runtime-fix-1227/helpers/bin/binary-verifier-test"
SEED = 1301227
HEX64 = re.compile(r"^[a-f0-9]{64}$")


@dataclass(frozen=True)
class RuntimeBundle:
    manifest_path: Path
    manifest_sha256: str
    source_commit: str
    source_bundle: Path
    source_bundle_sha256: str
    cmake_cache: Path
    cmake_cache_sha256: str
    server: Path
    server_sha256: str
    libraries: tuple[tuple[Path, str], ...]
    sampler_dir: Path
    verifier: Path
    verifier_sha256: str

    @property
    def library_paths(self) -> list[Path]:
        return [path for path, _ in self.libraries]

    @property
    def library_hashes(self) -> dict[str, str]:
        return {path.name: digest for path, digest in self.libraries}

    @property
    def sampler_libraries(self) -> dict[Path, str]:
        return {
            path: digest
            for path, digest in self.libraries
            if not path.name.startswith(("libmtmd", "libllama-server"))
        }

    def receipt_binding(self) -> Row:
        return dict(
            manifest_sha256=self.manifest_sha256,
            source_commit=self.source_commit,
            source_bundle_sha256=self.source_bundle_sha256,
            cmake_cache_sha256=self.cmake_cache_sha256,
            server_sha256=self.server_sha256,
            verifier_sha256=self.verifier_sha256,
            libraries=self.library_hashes,
            env=runtime_env_matrix(),
        )

    def launch_binding(self, sampler_sha256: str | None = None) -> Row:
        return dict(
            manifest_sha256=self.manifest_sha256,
            server_sha256=self.server_sha256,
            verifier_sha256=self.verifier_sha256,
            libraries=self.library_hashes,
            **({"sampler_sha256": sampler_sha256} if sampler_sha256 is not None else {}),
        )


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def check_no_p1f0(env: dict[str, str]) -> None:
    packing = any(
        env.get(key) not in (None, "", "0")
        for key in ("BITDRAFT_PACK_DRAFT", "BITDRAFT_PACK_PROCESS")
    )
    if packing and (
        env.get("BITDRAFT_PACK_FA_CONSISTENT") != "1"
        or env.get("BITDRAFT_PACK_WSP_CONSISTENT") != "1"
    ):
        raise ValueError("unsafe p1f0 packing environment rejected")


def validate_runtime_env(env: dict[str, str], width: int, *, speculative: bool) -> dict[str, str]:
    check_no_p1f0(env)
    expected = qualified_runtime_env(width, speculative=speculative)
    require(env == expected, "runtime environment mismatch")
    return expected


def runtime_env_matrix() -> dict[str, dict[str, str]]:
    return dict(
        single=qualified_runtime_env(1, speculative=True),
        batch_target=qualified_runtime_env(2, speculative=False),
        batch_draft=qualified_runtime_env(2, speculative=True),
    )


def default_sampler_dir(manifest_path: Path) -> Path:
    resolved = manifest_path.resolve()
    if resolved.parent.name == "manifest":
        return (resolved.parent.parent / "sampler").resolve()
    return (resolved.parent / "sampler").resolve()


def _verified_manifest_ref(raw: object, base: Path, reason: str) -> tuple[Path, str]:
    entry = record(raw)
    require(set(entry) == {"path", "sha256", "bytes"}, reason)
    raw_path = string(entry["path"])
    digest = string(entry["sha256"])
    require(bool(HEX64.fullmatch(digest)), reason)
    integer(entry["bytes"])
    candidate = Path(raw_path)
    unresolved = candidate if candidate.is_absolute() else base / candidate
    require(not unresolved.is_symlink(), f"{reason}: symlink not allowed")
    resolved = resolve_ref(entry, base, verify=True)
    return resolved, digest


def load_runtime_manifest(manifest_path: Path, *, sampler_dir: Path | None = None) -> RuntimeBundle:
    resolved = manifest_path.resolve()
    require(resolved.is_file(), f"missing runtime manifest: {manifest_path}")
    manifest_sha256 = sha256_file(resolved)
    raw = read_json(resolved)
    require(raw.get("status") == "observed", "unsupported runtime manifest status")
    require(raw.get("verification_trace", False) is False, "instrumented runtime cannot be used")
    source_commit = string(raw["source_commit"]).strip()
    require(bool(source_commit), "missing runtime source commit")
    source_bundle, source_bundle_sha = _verified_manifest_ref(
        raw["source_bundle"], resolved.parent, "invalid runtime source_bundle"
    )
    cmake_cache, cmake_cache_sha = _verified_manifest_ref(
        raw["cmake_cache"], resolved.parent, "invalid runtime cmake_cache"
    )
    entries = sequence(raw["artifacts"])
    require(bool(entries), "runtime manifest has no artifacts")
    servers: list[tuple[Path, str]] = []
    libs: list[tuple[Path, str]] = []
    seen_names: set[str] = set()
    for entry in entries:
        path, digest = _verified_manifest_ref(entry, resolved.parent, "invalid runtime artifact")
        require(path.name not in seen_names, f"duplicate runtime artifact: {path.name}")
        seen_names.add(path.name)
        if path.name == "llama-server":
            servers.append((path, digest))
        elif path.name.startswith("lib") and ".so" in path.name:
            libs.append((path, digest))
        else:
            raise ValueError(f"unexpected runtime artifact: {path.name}")
    require(len(servers) == 1, "runtime manifest requires exactly one llama-server")
    server, server_sha = servers[0]
    require(bool(libs), "runtime manifest requires shared libraries")
    require(
        all(lib.parent == server.parent for lib, _ in libs),
        "runtime libraries must live alongside llama-server",
    )
    lib_names = [lib.name for lib, _ in libs]
    require(
        any(name.startswith("libggml-base.so") for name in lib_names)
        and any(name.startswith("libllama.so") for name in lib_names)
        and any(name.startswith("libllama-common.so") for name in lib_names),
        "runtime manifest missing core ggml/llama libraries",
    )
    sorted_libs = tuple(sorted(libs, key=lambda item: (item[0].name, str(item[0]))))
    sampler_folder = default_sampler_dir(resolved) if sampler_dir is None else sampler_dir.resolve()
    require(sampler_folder.is_dir(), f"missing runtime sampler directory: {sampler_folder}")
    spec_path = sampler_folder / "specification.json"
    require(spec_path.is_file(), f"missing runtime sampler specification: {spec_path}")
    spec = read_json(spec_path)
    require(spec.get("schema") == 1, "unsupported sampler specification schema")
    verifier_path, verifier_sha = _verified_manifest_ref(
        spec["binary"], sampler_folder, "invalid sampler verifier binary"
    )
    spec_source_path, spec_source_sha = _verified_manifest_ref(
        spec["source"], sampler_folder, "invalid sampler source reference"
    )
    require(
        spec_source_path == resolved and spec_source_sha == manifest_sha256,
        "sampler specification does not bind this runtime manifest",
    )
    expected_sampler_libs = {
        path: digest
        for path, digest in sorted_libs
        if not path.name.startswith(("libmtmd", "libllama-server"))
    }
    spec_libs: dict[Path, str] = {}
    for item in sequence(spec["libraries"]):
        lib_path, lib_sha = _verified_manifest_ref(
            item, sampler_folder, "invalid sampler library reference"
        )
        spec_libs[lib_path] = lib_sha
    require(
        bool(expected_sampler_libs) and spec_libs == expected_sampler_libs,
        "sampler specification libraries do not match runtime manifest",
    )
    return RuntimeBundle(
        manifest_path=resolved,
        manifest_sha256=manifest_sha256,
        source_commit=source_commit,
        source_bundle=source_bundle,
        source_bundle_sha256=source_bundle_sha,
        cmake_cache=cmake_cache,
        cmake_cache_sha256=cmake_cache_sha,
        server=server,
        server_sha256=server_sha,
        libraries=sorted_libs,
        sampler_dir=sampler_folder,
        verifier=verifier_path,
        verifier_sha256=verifier_sha,
    )


def verify_runtime_files(runtime: RuntimeBundle) -> None:
    require(
        sha256_file(runtime.manifest_path) == runtime.manifest_sha256,
        "runtime manifest changed",
    )
    require(
        sha256_file(runtime.source_bundle) == runtime.source_bundle_sha256,
        "runtime source bundle changed",
    )
    require(
        sha256_file(runtime.cmake_cache) == runtime.cmake_cache_sha256,
        "runtime cmake cache changed",
    )
    require(sha256_file(runtime.server) == runtime.server_sha256, "runtime llama-server changed")
    require(sha256_file(runtime.verifier) == runtime.verifier_sha256, "runtime verifier changed")
    for lib_path, lib_hash in runtime.libraries:
        require(sha256_file(lib_path) == lib_hash, f"runtime library changed: {lib_path.name}")


def gguf_witness(path: Path, witness: str) -> Row:
    from bitdraft.model.weights import gguf_api

    require(witness in WITNESSES, f"unknown draft witness: {witness}")
    require(path.is_file(), f"missing model file: {path}")
    with path.open("rb") as handle:
        require(handle.read(4) == b"GGUF", f"model is not a GGUF file: {path}")
    try:
        reader = gguf_api().GGUFReader(str(path))
        fields = reader.fields
    except Exception as exc:
        raise ValueError(f"unreadable GGUF model: {path}") from exc
    arch = (
        string(fields["general.architecture"].contents())
        if "general.architecture" in fields
        else ""
    )
    w1ax = (
        integer(fields["dflash.w1ax.version"].contents())
        if "dflash.w1ax.version" in fields
        else None
    )
    wsp = (
        integer(fields["dflash.wsp.version"].contents()) if "dflash.wsp.version" in fields else None
    )
    shortlist_size = (
        integer(fields["dflash.vocab_shortlist.size"].contents())
        if "dflash.vocab_shortlist.size" in fields
        else None
    )
    if witness == "none":
        require(
            arch == "qwen35" and w1ax is None and wsp is None,
            "target GGUF cannot carry drafter or WSP markers",
        )
    elif witness == "dflash":
        require(
            arch == "dflash" and w1ax is None and wsp is None,
            "standard DFlash GGUF cannot carry W1_M or WSP markers",
        )
    elif witness == "w1m":
        require(
            arch == "dflash" and w1ax is not None and w1ax >= 1 and wsp is None,
            "W1_M GGUF requires dflash.w1ax.version without WSP marker",
        )
    else:
        require(
            arch == "dflash" and w1ax is not None and w1ax >= 1 and wsp == 1,
            "WSP GGUF requires dflash.w1ax.version and dflash.wsp.version == 1",
        )
    ffn_weights = {
        t.name: t.tensor_type.name
        for t in reader.tensors
        if t.name.endswith((".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"))
    }
    if witness in ("w1m", "wsp"):
        require(
            not ffn_weights,
            "W1_M/WSP GGUF cannot carry unpacked standard .ffn_*.weight tensors",
        )
    return dict(
        architecture=arch,
        ffn_weights=ffn_weights,
        w1ax_version=w1ax,
        wsp_version=wsp,
        shortlist_size=shortlist_size,
    )


def pins() -> dict[str, str]:
    require(sha256_file(INPUTS) == INPUT_HASH, "suite input definition changed")
    return {k: string(v) for k, v in record(read_json(INPUTS)["files"]).items()}


def verify_files(root: Path, names: list[str]) -> None:
    expected = pins()
    for name in names:
        require(sha256_file(root / name) == expected[name], f"suite pin failed: {name}")


def libraries(root: Path) -> list[Path]:
    return [(root / k).resolve() for k in pins() if k.startswith(BINS + "lib")]


def qualification(root: Path, folder: Path, *, runtime: RuntimeBundle | None = None) -> str:
    p = pins()
    if runtime is not None:
        verify_runtime_files(runtime)
        target_hash = p[MODELS["target"]]
        spec = read_json(folder / "specification.json")
        require(spec.get("schema") == 1, "unsupported sampler specification schema")
        spec_source, spec_source_sha = _verified_manifest_ref(
            spec["source"], folder, "invalid sampler source reference"
        )
        spec_verifier, spec_verifier_sha = _verified_manifest_ref(
            spec["binary"], folder, "invalid sampler verifier reference"
        )
        spec_target, spec_target_sha = _verified_manifest_ref(
            spec["target"], folder, "invalid sampler target reference"
        )
        if spec_target != (root / MODELS["target"]).resolve():
            require(
                sha256_file(root / MODELS["target"]) == target_hash,
                "suite pin failed: target model",
            )
        expected_libs = runtime.sampler_libraries
        spec_libs: dict[Path, str] = {}
        for item in sequence(spec["libraries"]):
            lib_path, lib_sha = _verified_manifest_ref(
                item, folder, "invalid sampler library reference"
            )
            spec_libs[lib_path] = lib_sha
        require(
            spec_source == runtime.manifest_path
            and spec_source_sha == runtime.manifest_sha256
            and spec_verifier == runtime.verifier
            and spec_verifier_sha == runtime.verifier_sha256
            and spec_target_sha == target_hash
            and bool(expected_libs)
            and spec_libs == expected_libs,
            "sampler specification does not match runtime manifest or target",
        )
        result = read_json(folder / "result.json")
        validate_sampler_result(result, "cuda")
        require(
            result["target_sha256"] == target_hash
            and result["runtime_source_sha256"] == runtime.manifest_sha256
            and result["verifier_sha256"] == runtime.verifier_sha256
            and result["library_sha256"]
            == {lib.name: digest for lib, digest in expected_libs.items()}
            and set(expected_libs) <= mapped_files((folder / "library-maps.txt").read_bytes()),
            "unbound CUDA result",
        )
        raw = read_json(folder / "stdout.json")
        require(
            {
                "status",
                "distribution_cases",
                "eos_stopped",
                "match_eos_returned_tokens",
                "eos_returned_tokens",
                "device",
            }
            <= raw.keys()
            and all(result[k] == v for k, v in raw.items()),
            "sampler stdout differs",
        )
        return sha256_file(folder / "result.json")
    result = read_json(folder / "result.json")
    validate_sampler_result(result, "cuda", 10000)
    libs = {
        lib for lib in libraries(root) if not lib.name.startswith(("libmtmd", "libllama-server"))
    }
    require(
        result["target_sha256"] == p[MODELS["target"]]
        and result["runtime_source_sha256"] == p[FIXED + "source.patch"]
        and result["verifier_sha256"] == p[VERIFIER]
        and result["library_sha256"] == {lib.name: sha256_file(lib) for lib in libs}
        and libs <= mapped_files((folder / "library-maps.txt").read_bytes()),
        "unbound CUDA result",
    )
    raw = read_json(folder / "stdout.json")
    require(
        {
            "status",
            "distribution_cases",
            "eos_stopped",
            "match_eos_returned_tokens",
            "eos_returned_tokens",
            "device",
        }
        <= raw.keys()
        and all(result[k] == v for k, v in raw.items()),
        "sampler stdout differs",
    )
    return sha256_file(folder / "result.json")


def query(task: Row, slot: int) -> Row:
    sampled = task["scenario"] == "sampled"
    return completion_payload(
        task["tokens"], task["cap"], task["seed"], 0.7 if sampled else 0.0, 0.9 if sampled else 1.0
    ) | dict(id_slot=slot)


def command(
    root: Path,
    arm: str,
    models: dict[str, str],
    port: int,
    width: int,
    shortlist: str | None = None,
    *,
    runtime: RuntimeBundle | None = None,
) -> list[str]:
    draft = root / models[arm] if arm != "target" else None
    require(arm != "target" or (draft is None and shortlist is None), "target cannot speculate")
    target = root / models.get("target", MODELS["target"])
    server_binary = runtime.server if runtime is not None else root / BINS / "llama-server"
    argv = server_argv(
        server_binary,
        target,
        port,
        32768,
        draft,
        slots=width,
        shortlist=root / shortlist if shortlist is not None else None,
    )
    if width > 1:
        argv += ["--cont-batching", "--no-kv-unified"]
    if draft:
        argv += ["--spec-draft-shortlist-request-rows", "2048"]
    return argv


def waves(tasks: list[Row], width: int) -> list[list[Row]]:
    require(width in (1, 2, 4, 8) and bool(tasks) and len(tasks) % width == 0, "incomplete waves")
    return [[tasks[0] | dict(cap=24)]] + [tasks[i : i + width] for i in range(0, len(tasks), width)]


def execute(
    root: Path,
    folder: Path,
    arm: str,
    models: dict[str, str],
    tasks: list[Row],
    width: int,
    binding: str | None = None,
    *,
    shortlist: str | None = None,
    witness: str | None = None,
    runtime: RuntimeBundle | None = None,
    sampler_sha256: str | None = None,
) -> None:
    if runtime is None:
        require(fixed_slot_environment() == ENV, "expected fixed slot environment")
        session_env = ENV
        extra_env: dict[str, str] | None = None
        lib_dir = root / BINS
    else:
        verify_runtime_files(runtime)
        session_env = validate_runtime_env(
            qualified_runtime_env(width, speculative=arm != "target"),
            width,
            speculative=arm != "target",
        )
        ambient = fixed_slot_environment()
        if ambient:
            check_no_p1f0(ambient)
            check_no_p1f0(session_env | ambient)
            for key, value in ambient.items():
                require(
                    session_env.get(key) == value,
                    f"mismatched ambient runtime environment variable: {key}",
                )
        extra_env = session_env
        lib_dir = runtime.server.parent
    if arm == "target":
        require(shortlist is None and witness in (None, "none"), "target cannot speculate")
    elif witness is not None:
        require(witness in WITNESSES and witness != "none", "drafter needs non-none witness")
    folder.mkdir(parents=True, exist_ok=False)
    port = port_number()
    argv = command(root, arm, models, port, width, shortlist, runtime=runtime)
    launch_payload: Row = dict(
        arm=arm,
        port=port,
        argv=argv,
        env=session_env,
        gpu=cuda_identity(),
        consistent=32,
        inputs=INPUT_HASH,
        plan=json_sha256(tasks),
        **({"binding": binding} if binding is not None else {}),
    )
    if runtime is not None:
        launch_payload["runtime"] = runtime.launch_binding(sampler_sha256)
    write_json(folder / "launch.json", launch_payload)
    with (
        launch_server(argv, lib_dir, folder / "server.log", port, extra_env=extra_env),
        ThreadPoolExecutor(max_workers=width) as pool,
    ):
        for index, block in enumerate(waves(tasks, width)):
            barrier = Barrier(len(block))

            def one(item: tuple[int, Row], sync: Barrier = barrier) -> Row:
                slot, task = item
                payload = query(task, slot)
                require(
                    len(payload["prompt"]) + task["cap"] + 8 < 32768 // width,
                    "insufficient slot context",
                )
                sync.wait(timeout=20)
                start = now()
                response = request(port, "completion", payload, timeout=150)
                end = now()
                return dict(id=task["id"], query=payload, response=response, start=start, end=end)

            receipts = list(pool.map(one, enumerate(block)))
            write_json(folder / f"{index}.json", dict(rows=receipts), indent=None)
            for row in receipts:
                verify_completion(row["response"], row["query"], arm != "target", "draft-dflash")
            print(
                folder.name,
                "wave",
                index,
                "tokens",
                sum(len(r["response"]["tokens"]) for r in receipts),
                flush=True,
            )
    write_json(
        folder / "seal.json", {p.name: sha256_file(p) for p in folder.iterdir() if p.is_file()}
    )


def validate_session(
    root: Path,
    folder: Path,
    arm: str,
    models: dict[str, str],
    tasks: list[Row],
    width: int,
    binding: str | None = None,
    *,
    shortlist: str | None = None,
    witness: str | None = None,
    runtime: RuntimeBundle | None = None,
    sampler_sha256: str | None = None,
) -> list[Row]:
    if arm == "target":
        require(shortlist is None and witness in (None, "none"), "target cannot speculate")
    seal = read_json(folder / "seal.json")
    require(
        seal
        == {
            p.name: sha256_file(p)
            for p in folder.iterdir()
            if p.is_file() and p.name != "seal.json"
        },
        "session seal mismatch",
    )
    launch = read_json(folder / "launch.json")
    if runtime is not None:
        verify_runtime_files(runtime)
        raw_env = record(launch["env"])
        require(
            all(isinstance(v, str) for v in raw_env.values()),
            "invalid launch environment value",
        )
        expected_env = validate_runtime_env(
            {k: str(v) for k, v in raw_env.items()}, width, speculative=arm != "target"
        )
        expected_launch: Row = dict(
            arm=arm,
            port=launch["port"],
            argv=command(
                root, arm, models, integer(launch["port"]), width, shortlist, runtime=runtime
            ),
            env=expected_env,
            gpu=string(launch["gpu"]),
            consistent=32,
            inputs=INPUT_HASH,
            plan=json_sha256(tasks),
            runtime=runtime.launch_binding(sampler_sha256),
            **({"binding": binding} if binding is not None else {}),
        )
        expected_libs = set(runtime.library_paths)
    else:
        expected_launch = dict(
            arm=arm,
            port=launch["port"],
            argv=command(root, arm, models, integer(launch["port"]), width, shortlist),
            env=ENV,
            gpu=string(launch["gpu"]),
            consistent=32,
            inputs=INPUT_HASH,
            plan=json_sha256(tasks),
            **({"binding": binding} if binding is not None else {}),
        )
        expected_libs = set(libraries(root))
    require(launch == expected_launch, "launch mismatch")
    require(
        read_json(folder / "release.json") == dict(reaped=True, returncode=0)
        and expected_libs <= mapped_files((folder / "library-maps.txt").read_bytes()),
        "process or library failure",
    )
    log = (folder / "server.log").read_text(errors="replace")
    draft = arm != "target"
    require(
        f"n_slots = {width}, n_ctx_slot = {32768 // width}, kv_unified = 'false'" in log
        and ("DFlash exec_cropped active" in log) == draft,
        "slot or draft mismatch",
    )
    expected_witness = witness if witness is not None else DEFAULT_WITNESS.get(arm)
    if arm == "target":
        require(expected_witness == "none", "target cannot speculate")
    if expected_witness is not None:
        require(expected_witness in WITNESSES, "unknown draft witness")
        require((expected_witness != "none") == draft, "target cannot speculate")
        require(
            ("WSP CUDA packed projections launched" in log) == (expected_witness == "wsp")
            and ("W1_M fused gate+up+swiglu+down_pack launched" in log)
            == (expected_witness in ("w1m", "wsp")),
            "wrong kernel",
        )
    result: list[Row] = []
    responses: list[Row] = []
    wave_blocks = waves(tasks, width)
    extra_waves = {
        p.name for p in folder.iterdir() if p.is_file() and re.fullmatch(r"\d+\.json", p.name)
    } - {f"{i}.json" for i in range(len(wave_blocks))}
    require(not extra_waves, "unexpected wave receipt file in session")
    last = 0.0
    for index, block in enumerate(wave_blocks):
        rows = [record(v) for v in sequence(read_json(folder / f"{index}.json")["rows"])]
        starts = [number(r["start"]) for r in rows]
        ends = [number(r["end"]) for r in rows]
        require(last <= min(starts) and max(starts) < min(ends), "nonoverlapping or unordered wave")
        last = max(ends)
        for slot, (task, r) in enumerate(zip(block, rows, strict=True)):
            payload = query(task, slot)
            response = record(r["response"])
            require(
                r["id"] == task["id"]
                and json_sha256(r["query"]) == json_sha256(payload)
                and integer(response["id_slot"]) == slot,
                "request drift",
            )
            native = verify_completion(response, payload, draft, "draft-dflash")
            timings = record(response["timings"])
            require(
                (ends[slot] - starts[slot]) * 1000 + 1
                >= number(timings["prompt_ms"]) + number(timings["predicted_ms"]),
                "HTTP shorter than native processing",
            )
            responses.append(response)
            if index:
                result.append(
                    dict(
                        id=task["id"],
                        arm=arm,
                        signature=json_sha256(signature(response)),
                        n=len(sequence(response["tokens"])),
                        hit=response["stop_type"] == "limit",
                        seconds=ends[slot] - starts[slot],
                        wall=max(ends) - min(starts),
                        wave=index,
                        **native,
                    )
                )
    if draft and width == 1:
        rounds = reconcile(log, responses, 1)
        for row, count in zip(result, rounds, strict=True):
            row["rounds"] = count
    else:
        counts = re.findall(r"#gen tokens =\s*(\d+), #acc tokens =\s*(\d+)", log)
        if draft:
            prev_gen = prev_acc = 0
            for gen_s, acc_s in counts:
                gen_v, acc_v = int(gen_s), int(acc_s)
                require(
                    gen_v >= prev_gen and acc_v >= prev_acc and acc_v <= gen_v,
                    "non-monotonic intra-wave counters",
                )
                prev_gen, prev_acc = gen_v, acc_v
        proposed = accepted = 0
        for position, response in enumerate(responses, 1):
            timing = record(response["timings"])
            proposed += integer(timing.get("draft_n", 0))
            accepted += integer(timing.get("draft_n_accepted", 0))
            if draft and (position - 1) % width == 0:
                require(
                    len(counts) >= position
                    and tuple(map(int, counts[position - 1])) == (proposed, accepted),
                    "wave counters disagree",
                )
        require(
            (len(counts) == len(responses) and any(r["proposed"] for r in result))
            if draft
            else not counts,
            "wave counters disagree",
        )
    return result
