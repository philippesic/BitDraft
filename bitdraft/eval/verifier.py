import subprocess
from pathlib import Path

from bitdraft.clock import now, pause
from bitdraft.config import native_environment
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    file_ref,
    integer,
    number,
    parse_json,
    read_json,
    record,
    resolve_ref,
    sequence,
    sha256_file,
    string,
    write_json,
)
from bitdraft.runtime.server import process_owner

SAMPLER_ALGORITHMS = ("rejection", "sample-and-match")
SAMPLER_TOLERANCE = 0.035 + 1e-7  # Allow float32 rounding at the native verifier boundary.
SAMPLER_CASES = (
    ((0.55, 0.35, 0.10), (0.10, 0.70, 0.20)),
    ((0.55, 0.35, 0.10), (1.00, 0.00, 0.00)),
    ((0.55, 0.35, 0.10), (0.55, 0.35, 0.10)),
    ((0.00, 0.60, 0.40), (0.50, 0.50, 0.00)),
)


def validate_sampler_result(result: Record, device: str, trials: int | None = None) -> None:
    eos = sequence(result.get("eos_returned_tokens", []))
    matched = sequence(result.get("match_eos_returned_tokens", []))
    if (
        result.get("status") != "passed"
        or result.get("process_reaped") is not True
        or integer(result.get("returncode", -1)) != 0
        or result.get("device") != device
        or result.get("eos_stopped") is not True
        or len(eos) != 1
        or len(matched) != 1
        or integer(eos[0]) < 0
        or integer(eos[0]) != integer(matched[0])
        or sorted(string(v) for v in sequence(result.get("functions_tested", [])))
        != list(SAMPLER_ALGORITHMS)
    ):
        raise ValueError("native sampler process, device or EOS check failed")
    remaining: set[tuple[str, tuple[float, ...], tuple[float, ...]]] = {
        (algorithm, p, q) for algorithm in SAMPLER_ALGORITHMS for p, q in SAMPLER_CASES
    }
    for value in sequence(result.get("distribution_cases", [])):
        case = record(value)
        algorithm = string(case.get("algorithm"))
        p = tuple(round(number(v), 6) for v in sequence(case.get("p")))
        q = tuple(round(number(v), 6) for v in sequence(case.get("q")))
        if (algorithm, p, q) not in remaining:
            raise ValueError("unexpected or duplicate native sampler case")
        remaining.remove((algorithm, p, q))
        count = integer(case.get("trials"))
        if trials is None:
            trials = count
        observed = [integer(v) for v in sequence(case.get("observed"))]
        accepted = integer(case.get("accepted"))
        expected = sum(
            min(a, b) if algorithm == "rejection" else a * b for a, b in zip(p, q, strict=True)
        )
        if (
            not 10000 <= count <= 100000
            or count != trials
            or len(observed) != len(p)
            or sum(observed) != count
            or min(observed) < 0
            or not 0 <= accepted <= count
            or abs(number(case.get("expected_acceptance")) - expected) > 1e-6
            or abs(accepted / count - expected) > SAMPLER_TOLERANCE
            or any(
                abs(n / count - prob) > SAMPLER_TOLERANCE
                for n, prob in zip(observed, p, strict=True)
            )
        ):
            raise ValueError("native sampler observations disagree with the distribution test")
    if remaining:
        raise ValueError("incomplete native sampler distribution tests")


def _resolve_sampler_inputs(
    binary: Path,
    target: Path | None,
    libraries: Path | None,
    trials: int,
    device: str,
    source: Path | None,
) -> tuple[Path, Path, list[Path], int, str, str, list[str], Record]:
    if target is None:
        raw = read_json(binary)
        if (
            set(raw) - {"device"} != {"schema", "source", "binary", "libraries", "target", "trials"}
            or raw["schema"] != 1
        ):
            raise ValueError("unsupported sampler qualification")
        root = binary.resolve().parent
        source_path = resolve_ref(raw["source"], root, verify=True)
        binary_path = resolve_ref(raw["binary"], root, verify=True)
        target_path = resolve_ref(raw["target"], root, verify=True)
        lib_paths = [resolve_ref(v, root, verify=True) for v in sequence(raw["libraries"])]
        run_trials = integer(raw["trials"])
        run_device = string(raw.get("device", "cuda"))
        argv = [
            str(binary_path),
            str(target_path),
            str(run_trials),
            *([run_device] if "device" in raw else []),
        ]
        return (
            binary_path,
            target_path,
            lib_paths,
            run_trials,
            run_device,
            sha256_file(source_path),
            argv,
            raw,
        )
    binary_path = binary.resolve(strict=True)
    target_path = target.resolve(strict=True)
    lib_dir = (libraries or binary_path.parent).resolve(strict=True)
    lib_paths = [
        path
        for path in sorted(lib_dir.glob("lib*.so*"))
        if path.is_file() and not path.is_symlink()
    ]
    source_path = source.resolve(strict=True) if source is not None else binary_path
    spec: Record = {
        "schema": 1,
        "source": file_ref(source_path),
        "binary": file_ref(binary_path),
        "libraries": [file_ref(path) for path in lib_paths],
        "target": file_ref(target_path),
        "trials": trials,
        "device": device,
    }
    argv = [str(binary_path), str(target_path), str(trials), device]
    return binary_path, target_path, lib_paths, trials, device, sha256_file(source_path), argv, spec


def mapped_files(maps: bytes) -> set[Path]:
    return {
        Path(fields[5].decode("utf-8"))
        for line in maps.splitlines()
        if len(fields := line.split(None, 5)) == 6 and fields[5].startswith(b"/")
    }


def verify_sampler(
    binary: Path,
    output_dir: Path,
    *,
    target: Path | None = None,
    libraries: Path | None = None,
    trials: int = 20000,
    device: str = "cuda",
    source: Path | None = None,
) -> Record:
    (
        binary_path,
        target_path,
        lib_paths,
        run_trials,
        run_device,
        source_sha,
        argv,
        spec,
    ) = _resolve_sampler_inputs(binary, target, libraries, trials, device, source)
    if not 10000 <= run_trials <= 100000 or not lib_paths or output_dir.exists():
        raise ValueError("bounded trials, authenticated libraries and a new output required")
    inputs = {path: sha256_file(path) for path in (binary_path, target_path, *lib_paths)}
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "specification.json", spec)
    with (
        (output_dir / "stdout.json").open("wb") as stdout,
        (output_dir / "stderr.log").open("wb") as stderr,
    ):
        process: subprocess.Popen[bytes] = subprocess.Popen(
            argv,
            stdout=stdout,
            stderr=stderr,
            env=native_environment(lib_paths[0].parent, run_device),
            start_new_session=True,
        )
        try:
            write_json(output_dir / "owner.json", process_owner(process.pid))
            deadline = now() + 30
            while process.poll() is None and now() < deadline:
                maps = Path(f"/proc/{process.pid}/maps").read_bytes()
                if set(lib_paths) <= mapped_files(maps):
                    atomic_write_bytes(output_dir / "library-maps.txt", maps)
                    break
                pause(0.05)
            process.wait(timeout=600)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=15)
    result = read_json(output_dir / "stdout.json")
    result.update(
        {
            "returncode": process.returncode,
            "process_reaped": True,
            "target_sha256": inputs[target_path],
            "library_sha256": {path.name: inputs[path] for path in lib_paths},
            "verifier_sha256": inputs[binary_path],
            "runtime_source_sha256": source_sha,
        }
    )
    if not (output_dir / "library-maps.txt").exists():
        raise ValueError("actual sampler library mappings were not established")
    try:
        if any(sha256_file(path) != digest for path, digest in inputs.items()):
            raise ValueError("native sampler inputs changed during qualification")
        result["functions_tested"] = sorted(
            {
                string(record(case).get("algorithm"))
                for case in sequence(result.get("distribution_cases"))
            }
        )
        validate_sampler_result(result, run_device, run_trials)
    except ValueError:
        write_json(output_dir / "result.json", result | {"status": "failed"})
        raise
    write_json(output_dir / "result.json", result)
    return result


def reduce_verifier_trace(lines: list[str]) -> Record:
    rounds = proposed_total = accepted_total = rolled_back = eog_rounds = 0
    for line in lines:
        marker = "BINARY_VERIFIER_TRACE "
        if marker not in line:
            continue
        raw = record(parse_json(line.split(marker, 1)[1]))
        proposed = [integer(v) for v in sequence(raw["proposed"])]
        targets = [integer(v) for v in sequence(raw["target_argmax"])]
        observed = [integer(v) for v in sequence(raw["accepted_tokens"])]
        eos = {integer(v) for v in sequence(raw["eog_ids"])}
        if raw["rejection"] is not False or len(targets) != len(proposed) + 1 or not proposed:
            raise ValueError(
                "trace must contain actual greedy verification and complete target argmax rows"
            )
        expected: list[int] = []
        for index, token in enumerate(proposed):
            expected.append(targets[index])
            if targets[index] != token or targets[index] in eos and index + 1 < len(proposed):
                break
        else:
            expected.append(targets[-1])
        if observed != expected:
            raise ValueError(
                "native accepted prefix/correction disagrees with independent target argmax oracle"
            )
        if type(raw["replay"]) is not bool or type(raw["committed"]) is not bool:
            raise ValueError("explicit replay and commit flags required")
        rounds += 1
        eog_rounds += any(token in eos for token in observed)
        proposed_total += 0 if raw["replay"] else len(proposed)
        if raw["committed"]:
            accepted = len(observed) - 1
            accepted_total += accepted - int(raw["replay"] is True and accepted > 0)
        else:
            rolled_back += 1
    if not rounds or not proposed_total:
        raise ValueError("no activated greedy verifier trace")
    return {
        "rounds": rounds,
        "proposed": proposed_total,
        "accepted": accepted_total,
        "rolled_back_rounds": rolled_back,
        "eog_rounds": eog_rounds,
        "scope": "independent greedy target-argmax prefix, correction/bonus and EOG oracle; verified-token counters can include work beyond the emitted cap",
    }


def verify_greedy(spec_path: Path, output_dir: Path) -> Record:
    raw = read_json(spec_path)
    if set(raw) != {"schema", "comparison", "logs"} or raw["schema"] != 1 or output_dir.exists():
        raise ValueError("explicit comparison, trace logs and a new output required")
    root = spec_path.resolve().parent
    comparison_path = resolve_ref(raw["comparison"], root, verify=True)
    result = read_json(comparison_path)
    if (
        result.get("diagnostic") is not True
        or result["status"] != "complete"
        or result.get("sampled") is not False
    ):
        raise ValueError("greedy oracle requires a complete diagnostic comparison")
    summaries = record(result["summary"])
    logs = record(raw["logs"])
    expected_arms = set(summaries) - {"target"}
    baseline = record(summaries.get("target", {}))
    if (
        baseline.get("correct") is not True
        or integer(baseline.get("proposed"))
        or integer(baseline.get("accepted"))
    ):
        raise ValueError("greedy oracle requires a correct target-only reference")
    if not expected_arms or set(logs) != expected_arms:
        raise ValueError("trace logs must cover every speculative arm")
    verified: Record = {}
    for name, value in logs.items():
        log_path = resolve_ref(value, root, verify=True)
        trace = reduce_verifier_trace(log_path.read_text(encoding="utf-8").splitlines())
        summary = record(summaries[name])
        if (
            summary["correct"] is not True
            or trace["rounds"] == trace["rolled_back_rounds"]
            or (trace["proposed"], trace["accepted"])
            != (integer(summary["proposed"]), integer(summary["accepted"]))
        ):
            raise ValueError("oracle counters and native comparison disagree")
        verified[name] = trace
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "specification.json", raw)
    final: Record = {"status": "passed", "arms": verified, "comparison": raw["comparison"]}
    write_json(output_dir / "result.json", final)
    return final
