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
    boolean,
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
# Quantized GGML types accepted by native dflash.cpp for shortlist rows (stored or derived):
# ggml_is_quantized(t) && !ggml_quantize_requires_imatrix(t).
DERIVED_SHORTLIST_TYPES: dict[int, str] = {
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    18: "IQ3_XXS",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    29: "IQ1_M",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
    40: "NVFP4",
    41: "Q1_0",
    42: "Q2_0",
}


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


def validate_runtime_env(
    env: dict[str, str], width: int, *, speculative: bool, consistent_fa: bool = False
) -> dict[str, str]:
    check_no_p1f0(env)
    expected = qualified_runtime_env(width, speculative=speculative, consistent_fa=consistent_fa)
    require(env == expected, "runtime environment mismatch")
    return expected


def runtime_env_matrix() -> dict[str, dict[str, str]]:
    return dict(
        single=qualified_runtime_env(1, speculative=True),
        batch_b1_draft=qualified_runtime_env(1, speculative=True, consistent_fa=True),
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


def gguf_witness(path: Path, witness: str, *, target_vocab_size: int | None = None) -> Row:
    from bitdraft.model.gguf_io import open_gguf

    require(witness in WITNESSES, f"unknown draft witness: {witness}")
    if target_vocab_size is not None:
        require(
            type(target_vocab_size) is int and target_vocab_size > 0,
            "target_vocab_size must be a positive integer",
        )
    require(path.is_file(), f"missing model file: {path}")
    with path.open("rb") as handle:
        require(handle.read(4) == b"GGUF", f"model is not a GGUF file: {path}")
    try:
        reader = open_gguf(path)
    except Exception as exc:
        raise ValueError(f"unreadable GGUF model: {path}") from exc
    with reader:
        return _gguf_witness_loaded(reader, witness, target_vocab_size=target_vocab_size)


def _gguf_witness_loaded(reader: Any, witness: str, *, target_vocab_size: int | None) -> Row:
    fields = reader.fields
    arch = (
        string(fields["general.architecture"].contents())
        if "general.architecture" in fields
        else ""
    )
    block_count = (
        integer(fields["dflash.block_count"].contents()) if "dflash.block_count" in fields else None
    )
    embedding_length = (
        integer(fields["dflash.embedding_length"].contents())
        if "dflash.embedding_length" in fields
        else None
    )
    if embedding_length is not None:
        require(embedding_length > 0, "dflash.embedding_length must be positive")
    w1ax: int | None = None
    if "dflash.w1ax.version" in fields:
        w1ax_field = fields["dflash.w1ax.version"]
        require(
            len(w1ax_field.types) == 1 and w1ax_field.types[0].name == "UINT32",
            "dflash.w1ax.version must be a scalar UINT32",
        )
        w1ax = integer(w1ax_field.contents())
    wsp: int | None = None
    if "dflash.wsp.version" in fields:
        wsp_field = fields["dflash.wsp.version"]
        require(
            len(wsp_field.types) == 1 and wsp_field.types[0].name == "UINT32",
            "dflash.wsp.version must be a scalar UINT32",
        )
        wsp = integer(wsp_field.contents())
    tensors_by_name = {t.name: t for t in reader.tensors}
    has_d2t = "d2t" in tensors_by_name
    has_d2t_meta = "dflash.d2t" in fields
    d2t_len: int | None = None
    if has_d2t:
        d2t_tensor = tensors_by_name["d2t"]
        require(
            d2t_tensor.tensor_type.name == "I64",
            f"d2t tensor must be I64, got {d2t_tensor.tensor_type.name}",
        )
        d2t_shape = tuple(int(dim) for dim in d2t_tensor.shape)
        require(
            len(d2t_shape) == 1 and d2t_shape[0] > 0,
            "d2t tensor must be a non-empty 1D mapping",
        )
        d2t_len = d2t_shape[0]
    tok_vocab_size: int | None = None
    if "tokenizer.ggml.tokens" in fields:
        tok_field = fields["tokenizer.ggml.tokens"]
        require(
            len(tok_field.types) == 2
            and tok_field.types[0].name == "ARRAY"
            and tok_field.types[1].name == "STRING",
            "tokenizer.ggml.tokens must be a STRING array",
        )
        tok_vocab_size = len(sequence(tok_field.contents()))
        require(tok_vocab_size > 0, "tokenizer.ggml.tokens cannot be empty")
    meta_vocab_size: int | None = None
    if "dflash.vocab_size" in fields:
        meta_vocab_size = integer(fields["dflash.vocab_size"].contents())
        require(meta_vocab_size > 0, "dflash.vocab_size must be positive")
    table_vocab_sizes: list[int] = []
    if "token_embd.weight" in tensors_by_name:
        te_shape = tuple(int(dim) for dim in tensors_by_name["token_embd.weight"].shape)
        require(
            len(te_shape) == 2 and te_shape[0] > 0 and te_shape[1] > 0,
            "token_embd.weight must be a non-empty 2D vocabulary table",
        )
        if embedding_length is not None:
            require(
                te_shape[0] == embedding_length,
                "token_embd.weight width differs from dflash.embedding_length",
            )
        table_vocab_sizes.append(te_shape[1])
    if "output.weight" in tensors_by_name:
        out_shape = tuple(int(dim) for dim in tensors_by_name["output.weight"].shape)
        require(
            len(out_shape) == 2 and out_shape[0] > 0 and out_shape[1] > 0,
            "output.weight must be a non-empty 2D vocabulary table",
        )
        if embedding_length is not None:
            require(
                out_shape[0] == embedding_length,
                "output.weight width differs from dflash.embedding_length",
            )
        if has_d2t:
            d2t_len = int(tensors_by_name["d2t"].shape[0])
            require(
                out_shape[1] == d2t_len,
                f"output.weight rows ({out_shape[1]}) disagree with d2t length ({d2t_len})",
            )
        else:
            table_vocab_sizes.append(out_shape[1])
    gguf_vocab_sources = [
        size for size in (tok_vocab_size, meta_vocab_size, *table_vocab_sizes) if size is not None
    ]
    if gguf_vocab_sources:
        require(
            len(set(gguf_vocab_sources)) == 1,
            "inconsistent GGUF vocabulary size across metadata and vocabulary tables",
        )
    gguf_vocab_size: int | None = gguf_vocab_sources[0] if gguf_vocab_sources else None
    vocab_size: int | None = gguf_vocab_size if gguf_vocab_size is not None else target_vocab_size
    if has_d2t:
        assert d2t_len is not None
        require(
            vocab_size is not None,
            "d2t GGUF requires a resolved full vocabulary size",
        )
        assert vocab_size is not None
        d2t_data: Any = tensors_by_name["d2t"].data
        d2t_raw: bytes = d2t_data.tobytes() if hasattr(d2t_data, "tobytes") else bytes(d2t_data)
        require(
            len(d2t_raw) == d2t_len * 8,
            "d2t tensor byte length disagrees with I64 shape",
        )
        d2t_vals = memoryview(d2t_raw).cast("q")
        require(
            min(d2t_vals) >= 0 and max(d2t_vals) < vocab_size,
            "d2t mapping contains out-of-range full-vocabulary token IDs",
        )
        require(
            len(set(d2t_vals)) == d2t_len,
            "d2t mapping contains duplicate token IDs",
        )
        if d2t_len != vocab_size:
            require(
                "output.weight" in tensors_by_name,
                "reduced d2t mapping requires an explicit output.weight head",
            )
    declared_shortlist_size = (
        integer(fields["dflash.vocab_shortlist.size"].contents())
        if "dflash.vocab_shortlist.size" in fields
        else None
    )
    has_embedded_shortlist = "dflash.vocab_shortlist" in fields
    shortlist_size: int | None = None
    if has_embedded_shortlist:
        sl_field = fields["dflash.vocab_shortlist"]
        require(
            len(sl_field.types) == 2
            and sl_field.types[0].name == "ARRAY"
            and sl_field.types[1].name == "INT32",
            "dflash.vocab_shortlist must be an INT32 array",
        )
        shortlist_ids = [integer(v) for v in sequence(sl_field.contents())]
        shortlist_size = len(shortlist_ids)
        require(shortlist_size > 0, "embedded dflash.vocab_shortlist array cannot be empty")
        if declared_shortlist_size is not None:
            require(
                declared_shortlist_size >= 0,
                "dflash.vocab_shortlist.size cannot be negative",
            )
            if declared_shortlist_size > 0:
                require(
                    shortlist_size <= declared_shortlist_size,
                    "embedded dflash.vocab_shortlist length exceeds dflash.vocab_shortlist.size",
                )
        require(
            len(set(shortlist_ids)) == shortlist_size,
            "embedded dflash.vocab_shortlist contains duplicate token IDs",
        )
        require(
            min(shortlist_ids) >= 0,
            "embedded dflash.vocab_shortlist contains negative token IDs",
        )
        if vocab_size is not None:
            require(
                max(shortlist_ids) < vocab_size,
                "embedded dflash.vocab_shortlist contains out-of-vocabulary token IDs",
            )
        require(
            not has_d2t and not has_d2t_meta,
            "shortlist GGUF cannot carry d2t reduced vocabulary mapping",
        )
    else:
        require(
            declared_shortlist_size is None,
            "dflash.vocab_shortlist.size set without dflash.vocab_shortlist array",
        )
    has_rows_only_key = "dflash.vocab_shortlist.rows_only" in fields
    rows_only = (
        boolean(fields["dflash.vocab_shortlist.rows_only"].contents())
        if has_rows_only_key
        else False
    )
    if has_rows_only_key:
        require(
            rows_only is True,
            "dflash.vocab_shortlist.rows_only must be true when present",
        )
    component_tied = (
        "dflash.component.tied" in fields
        and boolean(fields["dflash.component.tied"].contents()) is True
    )
    derived_shortlist_type: int | None = (
        integer(fields["dflash.vocab_shortlist.derived_type"].contents())
        if "dflash.vocab_shortlist.derived_type" in fields
        else None
    )
    has_shortlist_tensor = "token_embd.shortlist" in tensors_by_name
    if derived_shortlist_type is not None:
        require(
            rows_only and has_embedded_shortlist,
            "dflash.vocab_shortlist.derived_type requires rows_only and dflash.vocab_shortlist",
        )
        require(
            derived_shortlist_type in DERIVED_SHORTLIST_TYPES,
            f"invalid dflash.vocab_shortlist.derived_type: {derived_shortlist_type}",
        )
        require(
            component_tied,
            "derived shortlist GGUF requires dflash.component.tied == true",
        )
        require(
            not has_shortlist_tensor
            and "output.weight" not in tensors_by_name
            and "token_embd.weight" not in tensors_by_name,
            "derived shortlist GGUF cannot carry token_embd.shortlist or full vocabulary tables",
        )
    if rows_only:
        require(
            has_embedded_shortlist,
            "rows_only GGUF requires dflash.vocab_shortlist",
        )
        require(
            not has_d2t and not has_d2t_meta,
            "rows_only GGUF cannot carry d2t reduced vocabulary mapping",
        )
        if target_vocab_size is not None and gguf_vocab_size is not None:
            require(
                gguf_vocab_size == target_vocab_size,
                "rows_only GGUF vocabulary size differs from target vocabulary size",
            )
        require(
            "output.weight" not in tensors_by_name and "token_embd.weight" not in tensors_by_name,
            "rows_only GGUF cannot carry full vocabulary tables",
        )
        if derived_shortlist_type is None:
            require(
                has_shortlist_tensor,
                "rows_only GGUF requires token_embd.shortlist or dflash.vocab_shortlist.derived_type",
            )
    if has_shortlist_tensor:
        require(
            has_embedded_shortlist and shortlist_size is not None,
            "token_embd.shortlist requires dflash.vocab_shortlist",
        )
        require(
            derived_shortlist_type is None,
            "derived shortlist GGUF cannot carry token_embd.shortlist",
        )
        require(
            rows_only is True,
            "stored shortlist GGUF requires dflash.vocab_shortlist.rows_only == true",
        )
        require(
            "output.weight" not in tensors_by_name and "token_embd.weight" not in tensors_by_name,
            "stored shortlist GGUF cannot carry full vocabulary tables",
        )
        sl_tensor = tensors_by_name["token_embd.shortlist"]
        sl_shape = tuple(int(dim) for dim in sl_tensor.shape)
        require(
            len(sl_shape) == 2 and sl_shape[0] > 0 and sl_shape[1] == shortlist_size,
            "token_embd.shortlist row count differs from dflash.vocab_shortlist",
        )
        require(
            embedding_length is not None,
            "stored shortlist GGUF requires dflash.embedding_length",
        )
        require(
            sl_shape[0] == embedding_length,
            "token_embd.shortlist column width differs from dflash.embedding_length",
        )
        require(
            sl_tensor.tensor_type.value in DERIVED_SHORTLIST_TYPES,
            f"invalid token_embd.shortlist tensor type: {sl_tensor.tensor_type.name}",
        )
        require(
            component_tied,
            "stored shortlist GGUF requires dflash.component.tied == true",
        )
    elif component_tied and not rows_only:
        require(
            "output.weight" in tensors_by_name and "token_embd.weight" not in tensors_by_name,
            "tied full-table GGUF requires output.weight and must omit token_embd.weight",
        )
        if has_d2t and d2t_len is not None and vocab_size is not None:
            require(
                d2t_len == vocab_size,
                "tied head cannot use a reduced d2t vocabulary mapping",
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
            arch == "dflash" and w1ax in (1, 2) and wsp is None,
            "W1_M GGUF requires dflash.w1ax.version in {1, 2} without WSP marker",
        )
    else:
        require(
            arch == "dflash" and w1ax == 2 and wsp == 1,
            "WSP GGUF requires dflash.w1ax.version == 2 and dflash.wsp.version == 1",
        )
    ffn_weights = {
        t.name: t.tensor_type.name
        for t in reader.tensors
        if t.name.endswith((".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"))
    }
    if witness == "dflash":
        require(
            block_count is not None and block_count > 0,
            "standard DFlash GGUF requires positive dflash.block_count",
        )
        assert block_count is not None
        expected_ffn = {
            f"blk.{layer}.ffn_{proj}.weight"
            for layer in range(block_count)
            for proj in ("gate", "up", "down")
        }
        require(
            set(ffn_weights) == expected_ffn,
            "standard DFlash GGUF requires complete 3*n_layers FFN weight coverage",
        )
        require(
            not any(
                name.endswith((".w1a1_packed", ".w1a1_scale", ".w1ax_midpoint", ".w1ax_gain"))
                for name in tensors_by_name
            ),
            "standard DFlash GGUF cannot carry packed W1AX tensors",
        )
        proj_names = {"fc.weight"} | {
            f"blk.{layer}.attn_{proj}.weight"
            for layer in range(block_count)
            for proj in ("q", "k", "v", "output")
        }
        require(
            proj_names <= set(tensors_by_name),
            "standard DFlash GGUF missing required attention/fusion projection tensors",
        )
        require(
            not any(tensors_by_name[pname].tensor_type.name == "I8" for pname in proj_names),
            "standard DFlash GGUF cannot carry packed I8 WSP projections",
        )
    elif witness in ("w1m", "wsp"):
        require(
            block_count is not None and block_count > 0,
            "W1_M/WSP GGUF requires positive dflash.block_count",
        )
        assert block_count is not None
        require(
            not ffn_weights,
            "W1_M/WSP GGUF cannot carry unpacked standard .ffn_*.weight tensors",
        )
        require(
            not has_d2t and not has_d2t_meta,
            "W1_M/WSP GGUF cannot carry d2t reduced vocabulary mappings",
        )
        require(
            "markov_w1.weight" not in tensors_by_name
            and "selector_hidden.weight" not in tensors_by_name,
            "W1_M/WSP GGUF cannot carry markov_w1.weight or selector_hidden.weight",
        )
        if w1ax == 1:
            require(
                not any(
                    name.endswith((".w1ax_midpoint", ".w1ax_gain")) for name in tensors_by_name
                ),
                "W1_M version 1 GGUF cannot carry .w1ax_midpoint or .w1ax_gain tensors",
            )
            require(
                "output.weight" not in tensors_by_name,
                "W1_M version 1 GGUF cannot carry output.weight",
            )
        require(
            "dflash.w1ax.tensors" in fields,
            "W1_M/WSP GGUF requires dflash.w1ax.tensors metadata",
        )
        decl_field = fields["dflash.w1ax.tensors"]
        require(
            len(decl_field.types) == 2
            and decl_field.types[0].name == "ARRAY"
            and decl_field.types[1].name == "STRING",
            "dflash.w1ax.tensors must be a STRING array",
        )
        decl_names = [string(v) for v in sequence(decl_field.contents())]
        expected_decl = {
            f"blk.{layer}.ffn_{proj}.weight"
            for layer in range(block_count)
            for proj in ("gate", "up", "down")
        }
        require(
            len(decl_names) == len(expected_decl) and set(decl_names) == expected_decl,
            "dflash.w1ax.tensors must match exact 3*block_count FFN tensor names",
        )
        expected_packed: set[str] = set()
        for layer in range(block_count):
            for proj in ("gate", "up", "down"):
                stem = f"blk.{layer}.ffn_{proj}"
                expected_packed.add(f"{stem}.w1a1_packed")
                expected_packed.add(f"{stem}.w1a1_scale")
                if w1ax == 2:
                    expected_packed.add(f"{stem}.w1ax_midpoint")
                    if proj != "up":
                        expected_packed.add(f"{stem}.w1ax_gain")
        actual_packed = {
            name
            for name in tensors_by_name
            if name.endswith((".w1a1_packed", ".w1a1_scale", ".w1ax_midpoint", ".w1ax_gain"))
        }
        require(
            actual_packed == expected_packed,
            "packed W1AX tensor inventory does not match declared FFN coverage",
        )
        for layer in range(block_count):
            for proj in ("gate", "up", "down"):
                stem = f"blk.{layer}.ffn_{proj}"
                require(
                    tensors_by_name[f"{stem}.w1a1_packed"].tensor_type.name == "I32",
                    f"{stem}.w1a1_packed must be I32",
                )
                require(
                    tensors_by_name[f"{stem}.w1a1_scale"].tensor_type.name in {"F32", "F16"},
                    f"{stem}.w1a1_scale must be F32 or F16",
                )
        proj_names = {"fc.weight"} | {
            f"blk.{layer}.attn_{proj}.weight"
            for layer in range(block_count)
            for proj in ("q", "k", "v", "output")
        }
        require(
            proj_names <= set(tensors_by_name),
            "W1_M/WSP GGUF missing required attention/fusion projection tensors",
        )
        if witness == "w1m":
            require(
                not any(tensors_by_name[pname].tensor_type.name == "I8" for pname in proj_names),
                "W1_M GGUF cannot carry packed I8 WSP projection tensors without WSP marker",
            )
        else:
            require(
                all(tensors_by_name[pname].tensor_type.name == "I8" for pname in proj_names),
                "WSP GGUF requires all attention/fusion projection tensors to be packed I8",
            )
    if (
        witness != "none"
        and not rows_only
        and target_vocab_size is not None
        and gguf_vocab_size is not None
    ):
        require(
            gguf_vocab_size == target_vocab_size,
            "drafter GGUF vocabulary size differs from target vocabulary size",
        )
    return dict(
        architecture=arch,
        block_count=block_count,
        vocab_size=gguf_vocab_size,
        has_d2t=has_d2t,
        ffn_weights=ffn_weights,
        w1ax_version=w1ax,
        wsp_version=wsp,
        shortlist_size=shortlist_size,
        has_embedded_shortlist=has_embedded_shortlist,
        shortlist_rows_only=rows_only,
        has_shortlist_tensor=has_shortlist_tensor,
        shortlist_derived_type=(
            DERIVED_SHORTLIST_TYPES[derived_shortlist_type]
            if derived_shortlist_type is not None
            else None
        ),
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
        spec_device = string(spec.get("device", "cuda"))
        require(spec_device == "cuda", "sampler qualification requires cuda device")
        spec_trials = integer(spec["trials"])
        result = read_json(folder / "result.json")
        validate_sampler_result(result, spec_device, spec_trials)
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
    spec_path = folder / "specification.json"
    if spec_path.is_file():
        legacy_spec = read_json(spec_path)
        legacy_device = string(legacy_spec.get("device", "cuda"))
        require(legacy_device == "cuda", "sampler qualification requires cuda device")
        validate_sampler_result(result, legacy_device, integer(legacy_spec["trials"]))
    else:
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


def _verify_v15_log_witnesses(
    log: str,
    env: dict[str, str],
    width: int,
    draft: bool,
    expected_witness: str | None,
    *,
    has_greedy: bool = True,
) -> None:
    if env.get("BITDRAFT_GPU_TOP1") == "1":
        top1_matches = list(
            re.finditer(
                r"BITDRAFT_GPU_TOP1 summary enabled=(\d+)\b[^\n]*"
                r"\bcompact_batches=(\d+)\b[^\n]*"
                r"\bcompact_rows=(\d+)\b[^\n]*"
                r"\bfallback_nonfinite_batches=(\d+)\b[^\n]*"
                r"\bfallback_ineligible_batches=(\d+)\b[^\n]*"
                r"\bfallback_unsupported_batches=(\d+)\b",
                log,
            )
        )
        require(bool(top1_matches), "missing runtime-v15 BITDRAFT_GPU_TOP1 summary witness")
        for m in top1_matches:
            enabled = int(m.group(1))
            compact_batches = int(m.group(2))
            compact_rows = int(m.group(3))
            nonfinite = int(m.group(4))
            ineligible = int(m.group(5))
            unsupported = int(m.group(6))
            require(
                enabled == 1 and nonfinite == 0 and unsupported == 0,
                "runtime-v15 BITDRAFT_GPU_TOP1 disabled or encountered nonfinite/unsupported fallback",
            )
            if has_greedy:
                require(
                    compact_batches > 0 and compact_rows > 0,
                    "runtime-v15 BITDRAFT_GPU_TOP1 reported zero compact_batches or compact_rows",
                )
            else:
                require(
                    (compact_batches > 0 and compact_rows > 0)
                    or (compact_batches == 0 and compact_rows == 0 and ineligible > 0),
                    "runtime-v15 BITDRAFT_GPU_TOP1 reported zero compact and ineligible batches",
                )
    if env.get("BITDRAFT_PACK_FA_CONSISTENT") == "1":
        fa_matches = list(
            re.finditer(
                r"BITDRAFT_PACK_FA summary enabled=(\d+)\b[^\n]*\bnostreamk_calls=(\d+)\b",
                log,
            )
        )
        require(
            bool(fa_matches)
            and all(int(m.group(1)) == 1 and int(m.group(2)) > 0 for m in fa_matches),
            "missing, disabled, or unused runtime-v15 BITDRAFT_PACK_FA witness",
        )
    if expected_witness == "wsp" and env.get("BITDRAFT_PACK_WSP_CONSISTENT") == "1":
        wsp_matches = list(
            re.finditer(
                r"BITDRAFT_PACK_WSP summary consistent=(\d+)\b[^\n]*"
                r"\bfused_calls=(\d+)\b[^\n]*"
                r"\bconsistent_kept=(\d+)\b",
                log,
            )
        )
        require(
            bool(wsp_matches)
            and all(
                int(m.group(1)) == 1 and int(m.group(2)) > 0 and int(m.group(3)) > 0
                for m in wsp_matches
            ),
            "missing, non-consistent, or unused runtime-v15 BITDRAFT_PACK_WSP witness",
        )
    cuda_matches = list(re.finditer(r"BITDRAFT_CUDA_WITNESS\b[^\n]*\bfa_wide4=(\d+)\b", log))
    if cuda_matches:
        require(
            all(int(m.group(1)) == 0 for m in cuda_matches),
            "runtime-v15 BITDRAFT_CUDA_WITNESS reported nonzero fa_wide4",
        )
    if draft and width > 1:
        spec_matches = list(
            re.finditer(
                r"BITDRAFT_PACK_SPEC summary pack_process=(\d+)\b[^\n]*\bproc_calls=(\d+)\b",
                log,
            )
        )
        kv_matches = list(
            re.finditer(
                r"BITDRAFT_PACK_KV summary pack_draft=(\d+)\s+pack_process=(\d+)\b[^\n]*"
                r"\bdraft_equal_ubatches=(\d+)\b",
                log,
            )
        )
        require(
            bool(spec_matches)
            and all(int(m.group(1)) == 1 and int(m.group(2)) > 0 for m in spec_matches),
            "missing, disabled, or unused runtime-v15 BITDRAFT_PACK_SPEC concurrent packing witness",
        )
        require(
            bool(kv_matches)
            and all(
                int(m.group(1)) == 1 and int(m.group(2)) == 1 and int(m.group(3)) > 0
                for m in kv_matches
            ),
            "missing, disabled, or unused runtime-v15 BITDRAFT_PACK_KV concurrent packing witness",
        )
        require(
            bool(cuda_matches),
            "missing runtime-v15 BITDRAFT_CUDA_WITNESS fa_wide4=0 witness",
        )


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
    consistent_fa: bool = False,
) -> None:
    if runtime is None:
        ambient = fixed_slot_environment()
        require(ambient == ENV, "expected fixed slot environment")
        session_env = dict(ENV)
        extra_env: dict[str, str] | None = ambient
        lib_dir = root / BINS
    else:
        verify_runtime_files(runtime)
        use_consistent_fa = bool(consistent_fa and width == 1 and arm != "target")
        session_env = validate_runtime_env(
            qualified_runtime_env(
                width, speculative=arm != "target", consistent_fa=use_consistent_fa
            ),
            width,
            speculative=arm != "target",
            consistent_fa=use_consistent_fa,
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
    consistent_fa: bool = False,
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
    expected_env: dict[str, str] | None = None
    if runtime is not None:
        verify_runtime_files(runtime)
        raw_env = record(launch["env"])
        require(
            all(isinstance(v, str) for v in raw_env.values()),
            "invalid launch environment value",
        )
        use_consistent_fa = bool(consistent_fa and width == 1 and arm != "target")
        expected_env = validate_runtime_env(
            {k: str(v) for k, v in raw_env.items()},
            width,
            speculative=arm != "target",
            consistent_fa=use_consistent_fa,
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
    if runtime is not None and expected_env is not None:
        _verify_v15_log_witnesses(
            log,
            expected_env,
            width,
            draft,
            expected_witness,
            has_greedy=any(t.get("scenario") != "sampled" for t in tasks),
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
