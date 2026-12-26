import shutil
import subprocess
import tarfile
from pathlib import Path

from bitdraft.checkpoints.store import Store
from bitdraft.config import native_environment
from bitdraft.contracts import Record, integer, sequence, string
from bitdraft.data import Artifact
from bitdraft.identity import freeze_source, source_identity
from bitdraft.records import artifact, canonical, read, reference


def file_reference(path: Path) -> Record:
    return reference(Artifact.capture(path))


def repair_sampling(source: Path) -> None:
    owner = Store(source / "common")
    path = owner.root / "sampling.cpp"
    text = path.read_text()
    start = text.index("std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(")
    end = text.index("\nstd::vector<llama_token> common_sampler_sample_and_accept_n(", start)
    body = text[start:end]
    marker = "            result.push_back(draft[i]);\n            continue;"
    reserve = "    result.reserve(idxs.size());"
    if body.count(marker) != 1 or body.count(reserve) != 1:
        raise ValueError("sampled EOS repair does not match the pinned runtime")
    body = body.replace(
        reserve,
        reserve + "\n    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));",
    )
    body = body.replace(
        marker,
        "            result.push_back(draft[i]);\n            if (llama_vocab_is_eog(vocab, draft[i]) && i + 1 < draft.size()) break;\n            continue;",
    )
    owner.atomic(path, (text[:start] + body + text[end:]).encode())


def unpack_bundle(bundle: Path, destination: Path, maximum: int) -> None:
    seen: set[str] = set()
    total = 0
    with tarfile.open(bundle, "r|gz") as archive:
        for member in archive:
            relative = Path(member.name)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or not relative.parts
                or relative.parts[0] not in {"source", "compat-include"}
                or member.name in seen
                or not (member.isfile() or member.isdir())
            ):
                raise ValueError("native bundle must contain unique regular source/header files")
            seen.add(member.name)
            if member.isdir():
                continue
            total += member.size
            if total > maximum:
                raise ValueError("native source bundle exceeds unpacked budget")
            source = archive.extractfile(member)
            if source is None:
                raise ValueError("native source member unavailable")
            path = destination / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as output:
                shutil.copyfileobj(source, output, 1024 * 1024)
            path.chmod(0o755 if member.mode & 0o111 else 0o644)
    if not (destination / "source/CMakeLists.txt").is_file():
        raise ValueError("native bundle lacks the complete source root")


def local_runtime(root: Path, output: Path) -> Record:
    source = (root / "source").resolve(strict=True)
    build_root = (root / "build").resolve(strict=True)
    cache = build_root / "CMakeCache.txt"
    settings = cache.read_text().splitlines()
    if (
        f"CMAKE_HOME_DIRECTORY:INTERNAL={source}" not in settings
        or f"CMAKE_CACHEFILE_DIR:INTERNAL={build_root}" not in settings
    ):
        raise ValueError("CMake cache does not identify the local source and build")

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "--no-optional-locks", "-C", str(source), *args],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
            timeout=120,
        ).stdout.strip()

    if git("rev-parse", "--show-toplevel") != str(source) or git(
        "status", "--porcelain", "--untracked-files=all"
    ):
        raise ValueError("a clean runtime checkout is required")
    commit = git("rev-parse", "HEAD")
    binaries = build_root / "bin"
    server = binaries / "llama-server"
    libraries = sorted(binaries.glob("lib*.so*"))
    files = [path for path in libraries if path.is_file() and not path.is_symlink()]
    if server.is_symlink() or not files or any(path.resolve() not in files for path in libraries):
        raise ValueError("runtime libraries must resolve to local regular files")
    artifacts = [file_reference(path) for path in [server, *files]]
    output.mkdir(parents=True, exist_ok=False)
    store = Store(output)
    bundle = store.root / "source.tar.gz"
    git("archive", "--format=tar.gz", "--prefix=source/", "-o", str(bundle), commit)
    result: Record = {
        "status": "observed",
        "source_checkout": str(source),
        "source_commit": commit,
        "source_bundle": file_reference(bundle),
        "cmake_cache": file_reference(cache),
        "artifacts": artifacts,
        "qualification": "Existing binaries inventoried independently of source. Build provenance and serving behavior unverified.",
    }
    store.atomic(store.root / "runtime.json", canonical(result))
    return result


def build(specification: Path, output: Path) -> Record:
    raw = read(specification)
    if (
        set(raw) - {"verification_trace"}
        != {"schema", "bundle", "cuda_compiler", "architecture", "jobs", "unpacked_bytes"}
        or raw["schema"] != 1
    ):
        raise ValueError("unsupported native build specification")
    bundle = artifact(raw["bundle"], specification.resolve().parent)
    compiler = artifact(raw["cuda_compiler"], specification.resolve().parent)
    bundle.verify()
    compiler.verify()
    architecture = string(raw["architecture"])
    jobs, bound = integer(raw["jobs"]), integer(raw["unpacked_bytes"])
    if not architecture.isalnum() or not 1 <= jobs <= 8 or not 1 <= bound <= 1024**3:
        raise ValueError("native build bounds invalid")
    if output.exists():
        raise ValueError("native build output must be new; no reused objects")
    store = Store(output)
    code_root = Path(__file__).resolve().parents[1]
    code = source_identity(code_root)
    snapshot = freeze_source(code_root, store.root / "sources", code, 0)
    store.atomic(store.root / "specification.json", specification.read_bytes())
    unpack_bundle(bundle.path, store.root, bound)
    source, compiled = store.root / "source", store.root / "build"
    repair_sampling(source)
    diagnostic = raw.get("verification_trace", False)
    if type(diagnostic) is not bool:
        raise ValueError("verification_trace must be an explicit boolean")
    if diagnostic:
        server = Store(source / "tools/server")
        header = snapshot / "native/verifier-trace.hpp"
        server.atomic(server.root / header.name, header.read_bytes())
        path = server.root / "server-context.cpp"
        text = path.read_text()
        marker = "                // check for partial draft acceptance\n"
        if text.count(marker) != 1 or text.count('#include "server-context.h"') != 1:
            raise ValueError("diagnostic adapter does not match the pinned server source")
        text = text.replace(
            '#include "server-context.h"',
            '#include "server-context.h"\n#include "verifier-trace.hpp"',
        )
        text = text.replace(
            marker,
            "                binary_verifier_trace(slot.ctx_tgt, spec_i_batch, slot.spec_draft, accepted, slot.spec_is_replay, use_rejection, !(n_rollback > 0 && use_ckpt_tgt));\n\n"
            + marker,
        )
        server.atomic(path, text.encode())
    configure = [
        "cmake",
        "-S",
        str(source),
        "-B",
        str(compiled),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=ON",
        "-DCMAKE_CUDA_COMPILER=" + str(compiler.path),
        "-DCMAKE_CUDA_ARCHITECTURES=" + architecture,
        "-DCMAKE_CUDA_FLAGS=-I" + str(store.root / "compat-include"),
        "-DCMAKE_UNITY_BUILD=OFF",
        "-DLLAMA_CURL=OFF",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=ON",
        "-DLLAMA_USE_PREBUILT_UI=OFF",
        "-DGGML_CUDA_FA_ALL_QUANTS=OFF",
        "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16",
    ]
    commands = [
        configure,
        [
            "cmake",
            "--build",
            str(compiled),
            "--target",
            "llama-server",
            "llama-cli",
            "-j" + str(jobs),
        ],
    ]
    binaries = compiled / "bin"
    commands.extend(helper_commands(snapshot, source, binaries, binaries))
    store.atomic(store.root / "commands.json", canonical({"commands": commands}))
    try:
        for index, command in enumerate(commands):
            with (store.root / (str(index) + "-build.log")).open("wb") as log:
                subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=native_environment(binaries),
                    check=True,
                    timeout=3600,
                )
        files = [
            file_reference(path)
            for path in sorted(binaries.iterdir())
            if path.is_file() and not path.is_symlink()
        ]
        result: Record = {
            "status": "built",
            "source_bundle": reference(bundle),
            "code_sha256": code,
            "artifacts": files,
            "objects_reused": False,
            "verification_trace": diagnostic,
            "runtime_repairs": ["rejection_eog_boundary_v1"],
            "qualification": "build only; serving/capture must be exercised on this hardware",
        }
        store.atomic(store.root / "result.json", canonical(result))
        return result
    except BaseException as error:
        store.atomic(store.root / "failure.json", canonical({"error": str(error)}))
        raise


def helper_commands(
    snapshot: Path, source: Path, binaries: Path, libraries: Path
) -> list[list[str]]:
    commands: list[list[str]] = []
    for name, extra in (
        ("tokenize", ["-lllama", "-lllama-common"]),
        ("capture", ["-lllama", "-lggml", "-lggml-base", "-ldl"]),
        ("verifier-test", ["-lllama", "-lllama-common"]),
    ):
        commands.append(
            [
                "c++",
                "-O2",
                "-std=c++17",
                str(snapshot / "native" / (name + ".cpp")),
                "-I",
                str(source / "include"),
                "-I",
                str(source / "ggml/include"),
                "-I",
                str(source / "vendor"),
                "-I",
                str(source / "common"),
                "-L",
                str(libraries),
                *extra,
                "-Wl,-rpath," + str(libraries),
                "-o",
                str(binaries / ("binary-" + name)),
            ]
        )
    return commands


def helpers(specification: Path, output: Path) -> Record:
    raw = read(specification)
    if set(raw) != {"schema", "runtime"} or raw["schema"] != 1:
        raise ValueError("unsupported helper build specification")
    runtime = artifact(raw["runtime"], specification.resolve().parent)
    runtime.verify()
    previous = read(runtime.path)
    bundle = artifact(previous["source_bundle"], runtime.path.parent)
    bundle.verify()
    files = [artifact(value, runtime.path.parent) for value in sequence(previous["artifacts"])]
    for value in files:
        value.verify()
    servers = [value for value in files if value.path.name == "llama-server"]
    if len(servers) != 1 or output.exists():
        raise ValueError("one authenticated server and a new helper output required")
    store = Store(output)
    code_root = Path(__file__).resolve().parents[1]
    code = source_identity(code_root)
    snapshot = freeze_source(code_root, store.root / "sources", code, 0)
    store.atomic(store.root / "specification.json", canonical(raw))
    unpack_bundle(bundle.path, store.root, 1024**3)
    binaries = Store(store.root / "bin").root
    libraries = servers[0].path.parent
    commands = helper_commands(snapshot, store.root / "source", binaries, libraries)
    store.atomic(store.root / "commands.json", canonical({"commands": commands}))
    for index, command in enumerate(commands):
        with (store.root / (str(index) + "-build.log")).open("wb") as log:
            subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=native_environment(libraries),
                timeout=120,
                check=True,
            )
    outputs = [
        reference(value)
        for value in files
        if value.path.name not in {"binary-tokenize", "binary-capture", "binary-verifier-test"}
    ]
    outputs.extend(file_reference(path) for path in sorted(binaries.iterdir()) if path.is_file())
    result: Record = {
        "status": "built",
        "runtime": reference(runtime),
        "source_bundle": reference(bundle),
        "code_sha256": code,
        "artifacts": outputs,
        "verification_trace": previous.get("verification_trace", False),
        "runtime_repairs": previous.get("runtime_repairs", []),
        "qualification": "helper build only; template/capture matching requires execution",
    }
    store.atomic(store.root / "result.json", canonical(result))
    return result


def table_quantizer(specification: Path, output: Path) -> Record:
    raw = read(specification)
    if set(raw) != {"schema", "runtime"} or raw["schema"] != "table-quantizer-build-v1":
        raise ValueError("unsupported table quantizer build specification")
    runtime = artifact(raw["runtime"], specification.resolve().parent)
    runtime.verify()
    previous = read(runtime.path)
    bundle = artifact(previous["source_bundle"], runtime.path.parent)
    bundle.verify()
    files = [artifact(value, runtime.path.parent) for value in sequence(previous["artifacts"])]
    libraries = [value for value in files if value.path.name.startswith("libggml-base.so")]
    if len(libraries) != 1 or output.exists():
        raise ValueError("one authenticated ggml base library and a new output required")
    library = libraries[0]
    library.verify()
    compiler = shutil.which("c++")
    if compiler is None:
        raise ValueError("a C++ compiler is required")
    store = Store(output)
    code_root = Path(__file__).resolve().parents[1]
    code = source_identity(code_root)
    snapshot = freeze_source(code_root, store.root / "sources", code, 0)
    store.atomic(store.root / "specification.json", canonical(raw))
    unpack_bundle(bundle.path, store.root, 1024**3)
    binaries = Store(store.root / "bin").root
    directory = library.path.parent
    command = [
        "c++",
        "-O2",
        "-std=c++17",
        str(snapshot / "native" / "quantize-table.cpp"),
        "-I",
        str(store.root / "source" / "ggml" / "include"),
        "-L",
        str(directory),
        "-lggml-base",
        "-Wl,-rpath," + str(directory),
        "-o",
        str(binaries / "binary-quantize-table"),
    ]
    store.atomic(store.root / "commands.json", canonical({"commands": [command]}))
    with (store.root / "0-build.log").open("wb") as log:
        subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=native_environment(directory),
            timeout=300,
            check=True,
        )
    version = subprocess.run(
        ["c++", "--version"], capture_output=True, check=True, timeout=30
    ).stdout.decode()
    shutil.rmtree(store.root / "source")
    result: Record = {
        "status": "built",
        "runtime": reference(runtime),
        "source_bundle": reference(bundle),
        "code_sha256": code,
        "binary": file_reference(binaries / "binary-quantize-table"),
        "library": reference(library),
        "compiler": {
            "path": str(Path(compiler).resolve()),
            "version": version.splitlines()[0] if version else "",
        },
        "importance_matrix": None,
        "qualification": "build only; the variant command checks that it reproduces the export's Q4_K table",
    }
    store.atomic(store.root / "result.json", canonical(result))
    return result
