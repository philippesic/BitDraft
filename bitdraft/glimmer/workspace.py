from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from bitdraft.io import Record, sha256_file

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "glimmer"
PIN = "8e8332479f9704be3f8684328a873aeb5049174df66ff9faa6d758eaf2dc8c60"


@dataclass(frozen=True)
class Source:
    path: Path
    digest: str
    executable: bool

    def check(self, base: Path) -> bool:
        path = base / self.path
        if path.resolve() != base / self.path:
            raise ValueError(f"symlink in workflow path: {path}")
        if not path.exists():
            return False
        if not path.is_file() or sha256_file(path) != self.digest:
            raise ValueError(f"workflow conflict: {path}")
        if self.executable and not path.stat().st_mode & 0o100:
            raise ValueError(f"missing executable bit: {path}")
        return True


def sources() -> list[Source]:
    manifest = CATALOG / "workflows.sha256"
    if sha256_file(manifest) != PIN:
        raise ValueError("Glimmer workflow manifest changed")
    files = []
    for line in manifest.read_text().splitlines():
        digest, mode, name = line.split(" ", 2)
        source = Source(Path(name), digest, bool(int(mode)))
        if source.path.is_absolute() or ".." in source.path.parts:
            raise ValueError(f"invalid source path: {name}")
        if not source.check(CATALOG / "workflows"):
            raise ValueError(f"missing workflow: {name}")
        files.append(source)
    return files


def stage(destination: Path) -> Record:
    target = destination.absolute()
    if target.resolve() != target:
        raise ValueError("choose a real directory for workflow staging")
    files = sources()
    missing = [item for item in files if not item.check(target)]
    for item in missing:
        path = target / item.path
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
            tmp.write((CATALOG / "workflows" / item.path).read_bytes())
            tmp.flush()
            if sha256_file(Path(tmp.name)) != item.digest:
                raise ValueError(f"source changed: {item.path}")
            os.fchmod(tmp.fileno(), 0o755 if item.executable else 0o644)
            os.link(tmp.name, path)
    return {"directory": str(target), "created": len(missing), "verified": len(files)}


def verify_models(directory: Path) -> Record:
    index = CATALOG / "workflows/glimmer-production/SHA256SUMS"
    if sha256_file(index) != "508103cedf4a7f68884115d3908a276dcc905ca9de200b347efb7e4146fae2c9":
        raise ValueError("official model index changed")
    size = 0
    lines = index.read_text().splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        path = directory / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"missing or mismatched Glimmer asset: {path}")
        size += path.stat().st_size
    return {"verified": len(lines), "bytes": size}


def status() -> Record:
    files = sources()
    artifacts = ROOT / "artifacts"
    paths = {
        "target": "glimmer-production/Muse-Glimmer-1.5-30B-NVFP4/config.json",
        "runtime": "recovery/integrated/build/bin/llama-server",
        "control": "recovery/raw-head/v1/w1a8-Q4_K.gguf",
        "hybrid": "recovery/compact-down/w1a8-down-Q4_K.gguf",
        "replay": "recovery/selector-fast/fast",
    }
    return {
        "workflow_sources_verified": len(files),
        "staged_sources_verified": sum(item.check(artifacts) for item in files),
        "local_files_present": {key: (artifacts / name).is_file() for key, name in paths.items()},
    }


def audit() -> int:
    import subprocess

    installed = status()
    if installed["staged_sources_verified"] != installed["workflow_sources_verified"]:
        raise ValueError("stage the frozen workflow sources before auditing the local receipts")
    with tempfile.TemporaryDirectory(prefix="glimmer-audit-") as tmp:
        work = Path(tmp)
        for name in ("bitdraft", ".venv", "native", "tests"):
            (work / name).symlink_to(ROOT / name)
        (work / "uv.lock").symlink_to(CATALOG / "overnight.lock")
        (work / "pyproject.toml").symlink_to(CATALOG / "overnight.toml")
        for folder, branch in (
            ("artifacts", "recovery"),
            ("artifacts/recovery", "packed-cuda"),
            ("artifacts/recovery/packed-cuda", ""),
        ):
            directory = work / folder
            directory.mkdir()
            for item in (ROOT / folder).iterdir():
                if item.name != branch:
                    (directory / item.name).symlink_to(item)
        return subprocess.call(["artifacts/recovery/development/check"], cwd=work)
