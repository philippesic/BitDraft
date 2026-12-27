import shutil
import subprocess
from pathlib import Path

from bitdraft.config import native_environment, project_root
from bitdraft.io import (
    Record,
    file_ref,
    read_json,
    record,
    resolve_ref,
    sequence,
    string,
    write_json,
)

HELPER_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("tokenize", ("include", "ggml/include", "vendor", "common"), ("-lllama", "-lllama-common")),
    (
        "capture",
        ("include", "ggml/include", "vendor", "common"),
        ("-lllama", "-lggml", "-lggml-base", "-ldl"),
    ),
    (
        "verifier-test",
        ("include", "ggml/include", "vendor", "common"),
        ("-lllama", "-lllama-common"),
    ),
    ("quantize-table", ("ggml/include",), ("-lggml-base",)),
)


def _git(source: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "--no-optional-locks", "-C", str(source), *args],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        timeout=120,
    ).stdout.strip()


def local_runtime(checkout: Path, build_dir: Path, output: Path) -> Record:
    source = checkout.resolve(strict=True)
    build_root = build_dir.resolve(strict=True)
    cache = build_root / "CMakeCache.txt"
    if not cache.is_file():
        raise ValueError("CMakeCache.txt missing from build directory")
    settings = cache.read_text(encoding="utf-8").splitlines()
    if (
        f"CMAKE_HOME_DIRECTORY:INTERNAL={source}" not in settings
        or f"CMAKE_CACHEFILE_DIR:INTERNAL={build_root}" not in settings
    ):
        raise ValueError("CMake cache does not identify the local source and build")
    if _git(source, "rev-parse", "--show-toplevel") != str(source) or _git(
        source, "status", "--porcelain", "--untracked-files=all"
    ):
        raise ValueError("a clean runtime checkout is required")
    commit = _git(source, "rev-parse", "HEAD")
    binaries = build_root / "bin"
    server = binaries / "llama-server"
    libraries = sorted(binaries.glob("lib*.so*"))
    files = [path for path in libraries if path.is_file() and not path.is_symlink()]
    if (
        not server.is_file()
        or server.is_symlink()
        or not files
        or any(path.resolve() not in files for path in libraries)
    ):
        raise ValueError("runtime libraries must resolve to local regular files")
    artifacts = [file_ref(path) for path in [server, *files]]
    if output.exists():
        raise ValueError("runtime inventory output must be new")
    output.mkdir(parents=True, exist_ok=False)
    bundle = output.resolve() / "source.tar.gz"
    _git(source, "archive", "--format=tar.gz", "--prefix=source/", "-o", str(bundle), commit)
    result: Record = {
        "status": "observed",
        "source_checkout": str(source),
        "build_dir": str(build_root),
        "source_commit": commit,
        "source_bundle": file_ref(bundle),
        "cmake_cache": file_ref(cache),
        "artifacts": artifacts,
        "qualification": "Existing binaries inventoried independently of source. Build provenance and serving behavior unverified.",
    }
    write_json(output / "runtime.json", result)
    return result


def _resolve_runtime_paths(runtime_dir: Path) -> tuple[Path, Path]:
    resolved = runtime_dir.resolve(strict=True)
    manifest_path = resolved if resolved.is_file() else resolved / "runtime.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        source = Path(string(manifest["source_checkout"])).resolve(strict=True)
        for entry in sequence(manifest["artifacts"]):
            item = record(entry)
            artifact_path = resolve_ref(item, manifest_path.parent, verify=True)
            if artifact_path.name == "llama-server":
                return source, artifact_path.parent
        raise ValueError("runtime manifest lacks an authenticated llama-server binary")
    source = (resolved / "source").resolve(strict=True)
    libraries = (resolved / "build" / "bin").resolve(strict=True)
    return source, libraries


def _helper_commands(
    native_dir: Path, source: Path, binaries: Path, libraries: Path
) -> list[tuple[str, list[str]]]:
    commands: list[tuple[str, list[str]]] = []
    for name, includes, link_flags in HELPER_SPECS:
        cpp = native_dir / f"{name}.cpp"
        if not cpp.is_file():
            raise ValueError(f"missing native helper source: {cpp}")
        cmd = ["c++", "-O2", "-std=c++17", str(cpp)]
        for include in includes:
            cmd.extend(["-I", str(source / include)])
        cmd.extend(["-L", str(libraries), *link_flags, f"-Wl,-rpath,{libraries}"])
        cmd.extend(["-o", str(binaries / f"binary-{name}")])
        commands.append((name, cmd))
    return commands


def build_helpers(runtime_dir: Path, output: Path) -> Record:
    source, libraries = _resolve_runtime_paths(runtime_dir)
    if not (source / "ggml/include/ggml.h").is_file() or not (source / "include/llama.h").is_file():
        raise ValueError("runtime checkout lacks required llama/ggml headers")
    if not list(libraries.glob("libggml-base.so*")) or not list(libraries.glob("libllama.so*")):
        raise ValueError("runtime library directory lacks libggml-base or libllama")
    compiler = shutil.which("c++")
    if compiler is None:
        raise ValueError("a C++ compiler is required")
    if output.exists():
        raise ValueError("helper build output must be new")
    native_dir = project_root() / "native"
    output.mkdir(parents=True, exist_ok=False)
    binaries = output / "bin"
    binaries.mkdir(parents=True, exist_ok=False)
    commands = _helper_commands(native_dir, source, binaries, libraries)
    write_json(output / "commands.json", {"commands": [cmd for _, cmd in commands]})
    env = native_environment(libraries, device="cpu")
    for index, (_, command) in enumerate(commands):
        with (output / f"{index}-build.log").open("wb") as log:
            subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=300,
                check=True,
            )
    version = subprocess.run(
        [compiler, "--version"], capture_output=True, text=True, check=True, timeout=30
    ).stdout
    helpers_map: Record = {name: file_ref(binaries / f"binary-{name}") for name, _ in commands}
    artifacts = [file_ref(binaries / f"binary-{name}") for name, _ in commands]
    result: Record = {
        "status": "built",
        "source_checkout": str(source),
        "libraries_dir": str(libraries),
        "compiler": {
            "path": str(Path(compiler).resolve()),
            "version": version.splitlines()[0] if version else "",
        },
        "helpers": helpers_map,
        "artifacts": artifacts,
        "qualification": "helper build only; template, capture, sampler and table parity require execution",
    }
    write_json(output / "result.json", result)
    return result
