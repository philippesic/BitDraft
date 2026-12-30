import os
import shutil
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from http.client import HTTPResponse
from pathlib import Path
from typing import cast

from bitdraft.clock import now, pause
from bitdraft.config import native_environment, visible_cuda_device
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    canonical_json,
    integer,
    number,
    parse_json,
    record,
    string,
    write_json,
)

DEFAULT_SPECULATION: str = "draft-dflash"
SPECULATION_TYPES: frozenset[str] = frozenset({DEFAULT_SPECULATION, "draft-dspark", "draft-mtp"})
LIVE_TURNS: int = 16
LIVE_SECONDS: float = 120.0
MAX_RESPONSE_BYTES: int = 16 * 1024 * 1024
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def cuda_tool() -> str:
    found = shutil.which("nvidia-smi")
    if found is None:
        raise ValueError("nvidia-smi not found on PATH")
    return found


def _cuda_device_args() -> list[str]:
    device = visible_cuda_device()
    return ["-i", device] if device is not None else []


def parse_resident_memory(raw: str) -> float:
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty resident memory reading")
    return float(lines[0])


def resident_memory() -> float:
    raw = subprocess.run(
        [
            cuda_tool(),
            *_cuda_device_args(),
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    ).stdout
    return parse_resident_memory(raw)


def cuda_identity() -> str:
    return subprocess.run(
        [
            cuda_tool(),
            *_cuda_device_args(),
            "--query-gpu=name,driver_version,memory.total,uuid",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    ).stdout


def process_owner(pid: int) -> Record:
    stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    birth = stat[stat.rindex(")") + 2 :].split()[19]
    boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    return {"pid": pid, "boot": boot, "birth": birth}


def process_runtime_env(pid: int) -> dict[str, str]:
    raw = Path(f"/proc/{pid}/environ").read_bytes()
    observed: dict[str, str] = {}
    for entry in raw.split(b"\x00"):
        if b"=" not in entry:
            continue
        key_bytes, value_bytes = entry.split(b"=", 1)
        key = key_bytes.decode("utf-8", errors="replace")
        if key.startswith(("BITDRAFT_", "GGML_")):
            observed[key] = value_bytes.decode("utf-8", errors="replace")
    return observed


def port_number() -> int:
    with socket.socket() as stream:
        stream.bind(("127.0.0.1", 0))
        return cast(tuple[str, int], stream.getsockname())[1]


def request(port: int, endpoint: str, body: Record | None = None, timeout: float = 300.0) -> Record:
    route = endpoint.lstrip("/")
    query = urllib.request.Request(
        f"http://127.0.0.1:{port}/{route}",
        data=canonical_json(body) if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with cast(HTTPResponse, _LOCAL_OPENER.open(query, timeout=timeout)) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("native response exceeds 16 MiB; preserve attempt and inspect limits")
    return record(parse_json(raw.decode("utf-8")))


def ready(port: int) -> bool:
    try:
        return request(port, "health", timeout=5.0).get("status") == "ok"
    except (OSError, urllib.error.URLError, ValueError):
        return False


def completion_payload(
    prompt: list[int],
    max_tokens: int,
    seed: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
) -> Record:
    return {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "cache_prompt": False,
        "return_tokens": True,
    }


def verify_generation(
    response: Record, payload: Record, speculative: bool, speculation: str = DEFAULT_SPECULATION
) -> None:
    settings = record(response["generation_settings"])
    for key in ("seed", "top_k", "n_predict"):
        if integer(settings[key]) != integer(payload[key]):
            raise ValueError("native generation setting differs from request: " + key)
    for key in ("temperature", "top_p", "min_p"):
        if abs(number(settings[key]) - number(payload[key])) > 1e-6:
            raise ValueError("native sampling setting differs from request: " + key)
    if settings.get("ignore_eos") is not False or settings.get("grammar") != "":
        raise ValueError(
            "native stopping/grammar settings differ from the qualified request policy"
        )
    if any(
        number(settings[key]) != expected
        for key, expected in (
            ("repeat_penalty", 1.0),
            ("frequency_penalty", 0.0),
            ("presence_penalty", 0.0),
            ("dynatemp_range", 0.0),
        )
    ):
        raise ValueError("unrequested native penalty or dynamic temperature")
    modes = {mode.strip() for mode in string(settings["speculative.types"]).split(",")} - {"none"}
    if modes != ({speculation} if speculative else set()):
        raise ValueError("actual native speculative mode differs from the selected arm")


def native_counts(response: Record, speculative: bool) -> Record:
    timings = record(response["timings"])
    if ("draft_n" in timings) != ("draft_n_accepted" in timings):
        raise ValueError("incomplete native draft counters")
    proposed = integer(timings.get("draft_n", 0))
    accepted = integer(timings.get("draft_n_accepted", 0))
    if not 0 <= accepted <= proposed or (not speculative and proposed):
        raise ValueError("native draft counters inconsistent")
    return {
        "proposed": proposed,
        "accepted": accepted,
        "acceptance": accepted / proposed if proposed else None,
    }


def server_argv(
    binary: Path,
    target: Path,
    port: int,
    context: int,
    drafter: Path | None = None,
    depth: int = 3,
    speculation: str = DEFAULT_SPECULATION,
    shortlist: Path | None = None,
    slots: int = 1,
    batch: int = 512,
    unified_cache: bool = False,
    context_checkpoints: bool = True,
    cache_ram: int = 0,
) -> list[str]:
    if drafter is not None and speculation not in SPECULATION_TYPES:
        raise ValueError(f"unsupported speculative mode: {speculation}")
    argv = [
        str(binary),
        "-m",
        str(target),
        "-ngl",
        "99",
        "-c",
        str(context),
        "-np",
        str(slots),
        "-b",
        str(batch),
        "-ub",
        "512",
        "-t",
        "4",
        "-fa",
        "on",
        "--cache-type-k",
        "f16",
        "--cache-type-v",
        "f16",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--metrics",
        "--jinja",
        "--reasoning",
        "off",
        "--no-webui",
        "--no-warmup",
        "--cache-ram",
        str(cache_ram),
        "--spec-type",
        speculation if drafter is not None else "none",
        "-lv",
        "3",
    ]
    if unified_cache:
        argv.append("--kv-unified")
    if drafter is not None:
        argv.extend(
            [
                "-md",
                str(drafter),
                "-ngld",
                "99",
                "--cache-type-k-draft",
                "f16",
                "--cache-type-v-draft",
                "f16",
                "--spec-draft-n-max",
                str(depth),
                "--spec-draft-n-min",
                "0",
                "--spec-draft-p-min",
                "0",
                "--spec-draft-sampling",
                "greedy",
            ]
        )
        if shortlist is not None:
            argv.extend(["--spec-draft-shortlist", str(shortlist)])
    elif shortlist is not None:
        raise ValueError("a vocabulary shortlist needs a drafter")
    if not context_checkpoints:
        argv.extend(["--ctx-checkpoints", "0"])
    return argv


@contextmanager
def launch_server(
    argv: list[str],
    libraries: Path,
    log_path: Path,
    port: int,
    device: str = "cuda",
    consistent: int = 32,
    startup_timeout: float = 180.0,
    extra_env: Mapping[str, str] | None = None,
) -> Iterator[int]:
    environment = native_environment(
        libraries, device=device, consistent=consistent, extra_env=extra_env
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log:
        child_script = str(Path(__file__).resolve().with_name("child.py"))
        process: subprocess.Popen[bytes] = subprocess.Popen(
            [sys.executable, "-B", child_script, str(os.getpid()), *argv],
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = now() + startup_timeout
            while not ready(port):
                if process.poll() is not None or now() >= deadline:
                    raise ValueError(f"native server startup failed; inspect {log_path}")
                pause(0.25)
            write_json(log_path.parent / "server-owner.json", process_owner(process.pid))
            atomic_write_bytes(
                log_path.parent / "library-maps.txt",
                Path(f"/proc/{process.pid}/maps").read_bytes(),
            )
            if device == "cuda":
                raw_mem = subprocess.run(
                    [
                        cuda_tool(),
                        *_cuda_device_args(),
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=15,
                ).stdout
                mem_lines = [line.strip() for line in raw_mem.splitlines() if line.strip()]
                if not mem_lines:
                    raise ValueError("empty resident memory reading")
                atomic_write_bytes(
                    log_path.parent / "resident-memory.txt",
                    (mem_lines[0] + "\n").encode("utf-8"),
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
            write_json(
                log_path.parent / "release.json",
                {"returncode": process.returncode, "reaped": True},
            )
