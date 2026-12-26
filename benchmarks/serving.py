import os
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Iterator, cast

from benchmarks.comparison import Arm, Comparison
from benchmarks.measurement import now, pause, port_number, ready
from benchmarks.runtime_policy import DEFAULT_SPECULATION, arguments
from bitdraft.checkpoints.store import Store
from bitdraft.config import native_environment
from bitdraft.contracts import Record
from bitdraft.data import Artifact
from bitdraft.device import cuda_tool
from bitdraft.processes import ProcessIdentity
from bitdraft.records import canonical, reference


def server_arguments(spec: Comparison, arm: Arm, port: int) -> list[str]:
    return arguments(
        spec.binary.path,
        spec.target.path,
        arm.drafter.path if arm.drafter else None,
        spec.context,
        spec.depth_of(arm.name),
        port,
        speculation=spec.speculation_of(arm.name),
        shortlist=spec.shortlist_path(arm.name),
    )


@contextmanager
def session(
    spec: Comparison, arm: Arm, cell: Store, managed_group: bool = False, consistent: bool = True
) -> Iterator[int]:
    with native_server(
        spec.binary,
        spec.target,
        arm,
        spec.context,
        spec.depth_of(arm.name),
        cell,
        managed_group,
        consistent,
        speculation=spec.speculation_of(arm.name),
        shortlist=spec.shortlist_of(arm.name),
    ) as port:
        yield port


@contextmanager
def native_server(
    binary: Artifact,
    target: Artifact,
    arm: Arm | None,
    context: int,
    depth: int,
    cell: Store,
    managed_group: bool = False,
    consistent: bool = True,
    parallel: int = 1,
    speculation: str = DEFAULT_SPECULATION,
    shortlist: Artifact | None = None,
    unified_cache: bool = False,
    batch: int = 512,
    context_checkpoints: bool = True,
) -> Iterator[int]:
    port = port_number()
    drafter = arm.drafter if arm else None
    argv = arguments(
        binary.path,
        target.path,
        drafter.path if drafter else None,
        context,
        depth,
        port,
        parallel,
        speculation,
        shortlist.path if shortlist is not None else None,
        unified_cache,
        batch,
    )
    if not context_checkpoints:
        argv.extend(["--ctx-checkpoints", "0"])
    environment = native_environment(binary.path.parent)
    if not consistent:
        environment["GGML_CUDA_DECODE_CONSISTENT"] = "0"
    cell.atomic(
        cell.root / "command.json",
        canonical(
            {
                "argv": argv,
                "binary": reference(binary),
                "target": reference(target),
                "drafter": reference(drafter) if drafter else None,
                **({"shortlist": reference(shortlist)} if shortlist is not None else {}),
                "decode_consistent": environment["GGML_CUDA_DECODE_CONSISTENT"],
            }
        ),
    )
    with (cell.root / "server.log").open("wb") as log:
        process = subprocess.Popen(
            [sys.executable, "-B", "-m", "benchmarks.server_child", str(os.getpid()), *argv],
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=not managed_group,
        )
        try:
            deadline = now() + 180
            while not ready(port):
                if process.poll() is not None or now() >= deadline:
                    raise ValueError("native server startup failed; inspect server.log")
                pause(0.25)
            owner = ProcessIdentity.read(process.pid)
            cell.atomic(cell.root / "server-owner.json", canonical(cast(Record, asdict(owner))))
            cell.atomic(
                cell.root / "library-maps.txt", Path(f"/proc/{process.pid}/maps").read_bytes()
            )
            cell.atomic(
                cell.root / "resident-memory.txt",
                subprocess.run(
                    [cuda_tool(), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    check=True,
                    timeout=15,
                ).stdout,
            )
            yield port
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=15)
            cell.atomic(
                cell.root / "release.json",
                canonical({"returncode": process.returncode, "reaped": True}),
            )
