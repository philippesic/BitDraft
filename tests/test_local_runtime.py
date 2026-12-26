import subprocess
from pathlib import Path

import pytest

from benchmarks.comparison import Comparison
from benchmarks.native import file_reference, local_runtime, unpack_bundle
from bitdraft.contracts import sequence
from bitdraft.records import artifact, canonical, read
from tests.test_references import evidence


def checkout(root: Path) -> None:
    source = root / "source"
    source.mkdir()
    (source / "CMakeLists.txt").write_text("original")
    subprocess.run(["git", "init", "-q"], cwd=source, check=True)
    subprocess.run(["git", "add", "."], cwd=source, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=source,
        check=True,
    )
    build = root / "build"
    binaries = build / "bin"
    binaries.mkdir(parents=True)
    (build / "CMakeCache.txt").write_text(
        f"CMAKE_HOME_DIRECTORY:INTERNAL={source}\nCMAKE_CACHEFILE_DIR:INTERNAL={build}\n"
    )
    (binaries / "llama-server").write_bytes(b"server")
    (binaries / "libggml-base.so.1").write_bytes(b"library")
    (binaries / "libggml-base.so").symlink_to("libggml-base.so.1")


def test_observed_runtime_pins_git_archive_and_existing_files(tmp_path: Path) -> None:
    checkout(tmp_path)
    output = tmp_path / "observed"
    result = local_runtime(tmp_path, output)
    assert result["status"] == "observed"
    bundle = artifact(result["source_bundle"], output)
    bundle.verify()
    unpack_bundle(bundle.path, output, 1024)
    assert (output / "source/CMakeLists.txt").read_text() == "original"
    server, library = sequence(result["artifacts"])
    path = evidence(tmp_path)
    spec = read(path)
    spec.update(source=file_reference(output / "runtime.json"), binary=server, libraries=[library])
    path.write_bytes(canonical(spec))
    comparison = Comparison.load(path)
    comparison.verify()
    comparison.libraries[0].path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact"):
        comparison.verify()


def test_local_runtime_rejects_dirty_checkout_and_unbound_build(tmp_path: Path) -> None:
    checkout(tmp_path)
    output = tmp_path / "observed"
    source = tmp_path / "source/CMakeLists.txt"
    source.write_text("changed")
    with pytest.raises(ValueError, match="clean"):
        local_runtime(tmp_path, output)
    source.write_text("original")
    (tmp_path / "build/bin/libother.so").symlink_to(source)
    with pytest.raises(ValueError, match="local regular"):
        local_runtime(tmp_path, output)
    (tmp_path / "build/CMakeCache.txt").write_text("")
    with pytest.raises(ValueError, match="CMake cache"):
        local_runtime(tmp_path, output)
    assert not output.exists()
