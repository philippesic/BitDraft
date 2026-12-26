import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import cast

from benchmarks.measurement import now, pause
from benchmarks.native import file_reference
from benchmarks.token_streams import shard_binding, verified_shard
from bitdraft.checkpoints.store import Store
from bitdraft.contracts import Record, integer, record, sequence, string
from bitdraft.device import device_lease
from bitdraft.identity import source_identity
from bitdraft.lifecycle import Journal
from bitdraft.processes import ProcessIdentity
from bitdraft.records import artifact, canonical, identity, read, reference

FIELDS = {
    "schema",
    "writer",
    "replay",
    "fuse",
    "intent",
    "first_row",
    "stage_rows",
    "stages",
    "updates_per_stage",
    "scope",
}
PYTHON = ("uv", "run", "--locked", "--no-sync", "--offline", "python")
FEATURE_SUFFIXES = (".f16", ".f32")
ATTEMPT_SECONDS = 6 * 3600


def completed(path: Path, field: str, value: object) -> bool:
    return path.exists() and read(path, 64 * 1024 * 1024).get(field) == value


def wait_for_gpu(log: Path, limit: float = 6 * 3600, delay: float = 30) -> None:
    began = now()
    while True:
        try:
            with device_lease("cuda"):
                return
        except ValueError as error:
            if now() - began > limit:
                raise ValueError("the GPU stayed busy; inspect its processes") from error
            with log.open("a") as sink:
                sink.write("waiting for the GPU: " + str(error) + "\n")
            pause(delay)


def is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def refusal_detail(text: str) -> str | None:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            parsed = record(cast(object, json.loads(stripped)))
        except (json.JSONDecodeError, ValueError):
            continue
        detail = parsed.get("detail")
        if parsed.get("outcome") == "refused" and isinstance(detail, str):
            return detail
    return None


def has_live_attempt(train: Path) -> bool:
    if not (train / "events.jsonl").exists():
        return False
    events = Journal(train).events()
    terminals = {row["attempt"] for row in events if row.get("kind") == "terminal"}
    for started in events:
        if started.get("kind") != "started" or started["attempt"] in terminals:
            continue
        owners = [
            record(row["owner"])
            for row in events
            if row.get("kind") == "process" and row["attempt"] == started["attempt"]
        ]
        for value in [record(started["controller"]), *owners]:
            if ProcessIdentity(
                integer(value["pid"]), string(value["boot"]), string(value["birth"])
            ).alive():
                return True
    return False


def resume_wall_budget_refused(error: ValueError, train: Path) -> bool:
    if "cumulative wall budget exhausted" not in str(error):
        return False
    if has_live_attempt(train):
        return False
    if (train / "events.jsonl").exists():
        return Journal(train).report().get("operational") == "terminal"
    return True


def run(argv: list[str], log: Path, root: Path) -> None:
    wait_for_gpu(log)
    offset = log.stat().st_size if log.exists() else 0
    with log.open("a") as sink:
        status = subprocess.run(argv, cwd=root, stdout=sink, stderr=sink, check=False).returncode
    if status != 0:
        if status == 2 and log.exists():
            size = log.stat().st_size
            with log.open("rb") as source:
                source.seek(max(offset, size - 65536))
                detail = refusal_detail(source.read().decode("utf-8", "replace"))
            if detail is not None:
                raise ValueError(f"stage step refused ({detail}); inspect {log}")
        raise ValueError("stage step failed; inspect " + str(log))


def write_spec(store: Store, name: str, value: Record) -> Path:
    path = store.root / name
    if path.exists():
        if read(path, 64 * 1024 * 1024) != value:
            raise ValueError("stage specification changed; start a new staged root")
    else:
        store.atomic(path, canonical(value))
    return path


def latest_state(train: Path) -> Record:
    pointer = read(train / "states" / "latest.json")
    sha = string(pointer["sha256"])
    if not is_sha256(sha):
        raise ValueError("malformed state pointer: " + str(train / "states" / "latest.json"))
    return {
        "path": str(train / "states" / (sha + ".bin")),
        "sha256": sha,
        "bytes": integer(pointer["bytes"]),
    }


def trained_updates(train: Path) -> int:
    pointer = train / "states" / "latest.json"
    return integer(read(pointer)["updates"]) if pointer.exists() else 0


def exported_updates(train: Path, expected: str | None = None) -> int:
    pointer = train / "exports" / "latest.json"
    if not pointer.exists() or pointer.is_symlink():
        return 0
    value = read(pointer)
    sha = string(value["sha256"])
    if not is_sha256(sha):
        raise ValueError("malformed exported drafter pointer: " + str(pointer))
    if expected is not None and sha != expected:
        return 0
    path = train / "exports" / (sha + ".bin")
    if not path.exists() or path.is_symlink():
        return 0
    if path.stat().st_size != integer(value["bytes"]) or file_reference(path)["sha256"] != sha:
        raise ValueError("exported drafter differs from its pointer: " + str(path))
    return integer(value["updates"])


def files_present(corpus: Path) -> bool:
    for row in sequence(read(corpus, 1024 * 1024 * 1024)["records"]):
        for value in sequence(record(row)["files"]):
            ref = record(value)
            path = Path(string(ref["path"]))
            if not path.exists():
                return False
            if path.stat().st_size != integer(ref["bytes"]):
                raise ValueError("stage corpus file size differs from manifest: " + str(path))
    return True


def train_stage(
    intent: Path,
    stage: Path,
    train: Path,
    scope: str,
    log: Path,
    root: Path,
    runner: Callable[[list[str], Path, Path], None] = run,
) -> None:
    try:
        runner(training_argv(intent, train, scope), log, root)
    except ValueError as error:
        if intent.name == "intent.json" or not resume_wall_budget_refused(error, train):
            raise
        with log.open("a") as sink:
            sink.write("resume refused after an interruption: restarting the stage\n")
        set_aside(train)
        runner(training_argv(stage / "intent.json", train, scope), log, root)


def training_argv(intent: Path, train: Path, scope: str) -> list[str]:
    return [
        *PYTHON,
        "-m",
        "bitdraft",
        "run",
        str(intent),
        str(train),
        "--scope",
        scope,
        "--attempt-seconds",
        str(ATTEMPT_SECONDS),
    ]


def checked_state(train: Path, updates: int, expected: str | None = None) -> bool:
    pointer = train / "states" / "latest.json"
    if not pointer.exists() or pointer.is_symlink():
        return False
    value = read(pointer)
    sha = string(value["sha256"])
    if not is_sha256(sha) or (expected is not None and sha != expected):
        return False
    size = integer(value["bytes"])
    if size < 1 or integer(value["updates"]) != updates:
        return False
    sidecar = train / "states" / (sha + ".json")
    if sidecar.exists():
        if sidecar.is_symlink():
            return False
        meta = read(sidecar)
        if (
            meta.get("sha256") != sha
            or integer(meta["bytes"]) != size
            or integer(meta["updates"]) != updates
        ):
            return False
    path = train / "states" / (sha + ".bin")
    return (
        path.exists()
        and not path.is_symlink()
        and path.stat().st_size == size
        and file_reference(path)["sha256"] == sha
    )


def verified_state(train: Path, updates: int, expected: str | None = None) -> Record:
    if not checked_state(train, updates, expected):
        raise ValueError("the final stage's state is missing or differs from its pointer")
    return latest_state(train)


def restart_stage(root: Path, log: Path) -> None:
    if (root / "train").exists() and has_live_attempt(root / "train"):
        raise ValueError("prior stage attempt still owns live work")
    with log.open("a") as sink:
        sink.write("features missing after a restore: rebuilding the stage from its streams\n")
    for name in ("replay", "fused"):
        if (root / name).exists():
            shutil.rmtree(root / name)
    for path in [root / "fuse.json", *root.glob("intent*.json")]:
        path.unlink(missing_ok=True)
    if (root / "train").exists():
        set_aside(root / "train")


def wait_for_backup(root: Path, index: int, log: Path, limit: float = 12 * 3600) -> None:
    lag_path = root / "backup-lag"
    if not lag_path.exists():
        return
    lag = int(lag_path.read_text().strip())
    began = now()
    while True:
        ack = root / "backup-ack.json"
        acknowledged = integer(read(ack)["stage"]) if ack.exists() else -1
        if acknowledged >= index - 1 - lag:
            return
        if now() - began > limit:
            raise ValueError("home backups fell behind; inspect pull.sh")
        with log.open("a") as sink:
            sink.write(f"waiting for the home backup of stage {index - 1 - lag}\n")
        pause(60)


def retire_states(train: Path) -> int:
    freed = 0
    for path in sorted((train / "states").glob("*.bin")):
        freed += path.stat().st_size
        path.unlink()
    return freed


def set_aside(train: Path) -> None:
    index = 0
    while train.with_name(train.name + "-unstarted-" + str(index)).exists():
        index += 1
    train.rename(train.with_name(train.name + "-unstarted-" + str(index)))


def discard_features(root: Path) -> int:
    freed = 0
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in FEATURE_SUFFIXES:
            freed += path.stat().st_size
            path.unlink()
    return freed


def stage_ids(writer: Path) -> tuple[list[Record], list[str]]:
    result = read(writer / "result.json")
    expected = [string(value) for value in sequence(result["row_ids"])]
    if (
        result["schema"] not in {"bank-writing-result-v1", "bank-writing-result-v2"}
        or result["status"] != "complete"
        or result["rows_sha256"] != identity(expected)
        or not expected
    ):
        raise ValueError("missing or invalid bank slice receipt")
    specification = read(writer / "specification.json")
    code = string(result["code_sha256"])
    if len(expected) != integer(specification["count"]):
        raise ValueError("writer row count differs from stage")
    shards = sorted((writer / "shards").glob("streams-*.json"))
    references: list[Record] = []
    ids: list[str] = []
    for path, value in zip(shards, sequence(result["shards"]), strict=True):
        ref = artifact(value, writer)
        if ref.path != path.resolve():
            raise ValueError("recorded shard path differs from stage")
        ref.verify()
        references.append(reference(ref))
        shard = read(ref.path, 1024 * 1024 * 1024)
        if sequence(shard["skipped"]) or shard["code_sha256"] != result["code_sha256"]:
            raise ValueError("skipped rows or inconsistent writer")
        batch = [string(record(row)["id"]) for row in sequence(shard["records"])]
        if result["schema"] == "bank-writing-result-v2":
            if verified_shard(path, shard_binding(specification, code, batch)) != value:
                raise ValueError("writer receipt differs from recorded shard")
        ids.extend(batch)
    if len(set(ids)) != len(ids) or ids != expected:
        raise ValueError("written streams do not cover the stage's bank slice exactly")
    return references, ids


def verify_stage_journal(
    train: Path, target_updates: int, expected_state: str, expected_export: str
) -> None:
    if not (train / "events.jsonl").exists():
        return
    report = Journal(train).report()
    worker = record(report["worker"]) if report.get("worker") is not None else None
    if (
        report.get("operational") != "terminal"
        or worker is None
        or worker.get("state") != expected_state
        or worker.get("export") != expected_export
        or integer(worker["updates"]) != target_updates
    ):
        raise ValueError("stage training journal disagrees with latest state or export")


def verify_completed_stage(
    stage_root: Path,
    index: int,
    target_updates: int,
    parent_sha: str | None,
    require_state: bool,
) -> Record:
    done = read(stage_root / "complete.json")
    if (
        set(done) != {"stage", "updates", "export", "state", "parent"}
        or integer(done["stage"]) != index
        or integer(done["updates"]) != target_updates
        or done["parent"] != parent_sha
    ):
        raise ValueError("stage " + str(index) + " completion receipt or ancestry differs")
    expected_state = string(done["state"])
    expected_export = string(done["export"])
    if not is_sha256(expected_state) or not is_sha256(expected_export):
        raise ValueError("stage " + str(index) + " completion receipt has malformed digest")
    train = stage_root / "train"
    if exported_updates(train, expected_export) != target_updates:
        raise ValueError("stage " + str(index) + " export differs from its completion receipt")
    if (stage_root / "intent.json").exists():
        stage_intent = read(stage_root / "intent.json")
        if index == 0 and stage_intent.get("parent") is not None:
            raise ValueError("stage 0 intent unexpectedly names a parent")
        if index > 0 and record(stage_intent["parent"])["sha256"] != parent_sha:
            raise ValueError("stage " + str(index) + " intent ancestry differs from receipt")
    verify_stage_journal(train, target_updates, expected_state, expected_export)
    states_dir = train / "states"
    pointer_path = states_dir / "latest.json"
    if not pointer_path.exists() or pointer_path.is_symlink():
        raise ValueError("stage " + str(index) + " state pointer is missing")
    pointer = read(pointer_path)
    pointer_bytes = integer(pointer["bytes"])
    if (
        string(pointer["sha256"]) != expected_state
        or integer(pointer["updates"]) != target_updates
        or pointer_bytes < 1
    ):
        raise ValueError("stage " + str(index) + " state pointer differs from completion receipt")
    sidecar_path = states_dir / (expected_state + ".json")
    expected_config: object = None
    if sidecar_path.exists():
        if sidecar_path.is_symlink():
            raise ValueError("stage " + str(index) + " state sidecar is a symlink")
        sidecar = read(sidecar_path)
        if (
            sidecar.get("sha256") != expected_state
            or integer(sidecar["bytes"]) != pointer_bytes
            or integer(sidecar["updates"]) != target_updates
        ):
            raise ValueError("stage " + str(index) + " state sidecar differs from receipt")
        expected_config = sidecar.get("config")
    bins = sorted(states_dir.glob("*.bin")) if states_dir.exists() else []
    expected_bin = states_dir / (expected_state + ".bin")
    if require_state or bins:
        if (
            not expected_bin.exists()
            or expected_bin.is_symlink()
            or expected_bin.stat().st_size != pointer_bytes
            or file_reference(expected_bin)["sha256"] != expected_state
        ):
            raise ValueError(
                "stage " + str(index) + " surviving state is missing or differs from receipt"
            )
    for extra in bins:
        if extra == expected_bin:
            continue
        if extra.is_symlink() or not is_sha256(extra.stem):
            raise ValueError("stage " + str(index) + " contains foreign state binary")
        extra_meta_path = states_dir / (extra.stem + ".json")
        if not extra_meta_path.exists() or extra_meta_path.is_symlink():
            raise ValueError("stage " + str(index) + " contains unmanifested state binary")
        extra_meta = read(extra_meta_path)
        if (
            extra_meta.get("sha256") != extra.stem
            or integer(extra_meta["bytes"]) != extra.stat().st_size
            or not 0 <= integer(extra_meta["updates"]) <= target_updates
            or (expected_config is not None and extra_meta.get("config") != expected_config)
            or file_reference(extra)["sha256"] != extra.stem
        ):
            raise ValueError("stage " + str(index) + " surviving state differs from its manifest")
    return done


def staged_train(specification: Path, output: Path) -> Record:
    raw = read(specification)
    if set(raw) != FIELDS or raw["schema"] != "staged-training-v1":
        raise ValueError("unsupported staged training specification")
    root = Path(__file__).resolve().parents[1]
    stages, stage_rows = integer(raw["stages"]), integer(raw["stage_rows"])
    first_row, per_stage = integer(raw["first_row"]), integer(raw["updates_per_stage"])
    if stages < 1 or stage_rows < 1 or first_row < 0 or per_stage < 1:
        raise ValueError("positive stage counts required")
    template = record(raw["intent"])
    if template["mode"] != "fresh" or template["parent"] is not None:
        raise ValueError("the intent template describes the fresh first stage")
    store = Store(output)
    write_spec(store, "specification.json", raw)
    expected_source = store.root / "expected-source.txt"
    if expected_source.exists() and expected_source.read_text().strip() != source_identity(root):
        raise ValueError("executable source differs from expected-source.txt")
    completed_stages: list[tuple[int, Path]] = []
    for index in range(stages):
        stage_root = store.root / ("stage-" + str(index).zfill(4))
        if (stage_root / "complete.json").exists():
            if len(completed_stages) != index:
                raise ValueError("stage " + str(index) + " completed after an incomplete stage")
            completed_stages.append((index, stage_root))
    summary: list[Record] = []
    previous: Path | None = None
    parent_sha: str | None = None
    for position, (index, stage_root) in enumerate(completed_stages):
        target_updates = per_stage * (index + 1)
        done = verify_completed_stage(
            stage_root,
            index,
            target_updates,
            parent_sha,
            require_state=position == len(completed_stages) - 1,
        )
        previous, parent_sha = stage_root / "train", string(done["state"])
    for position, (index, stage_root) in enumerate(completed_stages):
        if position < len(completed_stages) - 1:
            retire_states(stage_root / "train")
        for aside in sorted(stage_root.glob("train-unstarted-*")):
            retire_states(aside)
        summary.append({"stage": index, "status": "trained", "updates": per_stage * (index + 1)})
    for index in range(len(completed_stages), stages):
        if index > 0 and (store.root / "hold").exists():
            held: Record = {
                "schema": "staged-training-result-v1",
                "status": "held",
                "held_before_stage": index,
                "stages": summary,
            }
            store.atomic(store.root / "held.json", canonical(held))
            return held
        target_updates = per_stage * (index + 1)
        if previous is not None and not checked_state(
            previous, target_updates - per_stage, parent_sha
        ):
            raise ValueError("the previous stage's state is missing; restore it before continuing")
        stage = Store(store.root / ("stage-" + str(index).zfill(4)))
        log = stage.root / "stage.log"
        writer, replay = stage.root / "writer", stage.root / "replay"
        fused, train = stage.root / "fused", stage.root / "train"
        receipt = stage.root / "complete.json"
        wait_for_gpu(log)
        wait_for_backup(store.root, index, log)
        writing = record(raw["writer"]) | {
            "schema": "bank-writing-v1",
            "first": first_row + index * stage_rows,
            "count": stage_rows,
        }
        path = write_spec(stage, "writer.json", writing)
        if not completed(writer / "result.json", "status", "complete"):
            run([*PYTHON, "-m", "benchmarks", "write-bank", str(path), str(writer)], log, root)
        if read(writer / "specification.json") != writing:
            raise ValueError("writer specification differs from stage")
        streams, ids = stage_ids(writer)
        replaying = record(raw["replay"]) | {
            "schema": "token-replay-v1",
            "streams": streams,
            "ids": ids,
        }
        path = write_spec(stage, "replay.json", replaying)
        lost = ((fused / "corpus.json").exists() and not files_present(fused / "corpus.json")) or (
            not (fused / "corpus.json").exists()
            and (replay / "progress.json").exists()
            and not files_present(replay / "progress.json")
        )
        if lost:
            restart_stage(stage.root, log)
        if not (fused / "corpus.json").exists():
            if not completed(replay / "result.json", "status", "complete"):
                run(
                    [*PYTHON, "-m", "benchmarks", "replay-tokens", str(path), str(replay)],
                    log,
                    root,
                )
            if (replay / "specification.json").exists() and read(
                replay / "specification.json"
            ) != replaying:
                raise ValueError("replay specification differs from stage")
            if fused.exists():
                shutil.rmtree(fused)
            fusing = record(raw["fuse"]) | {
                "schema": "fused-conversion-v1",
                "corpus": file_reference(replay / "corpus.json"),
                "corpus_format": "corpus-v1",
            }
            path = write_spec(stage, "fuse.json", fusing)
            run(
                [
                    ".venv/numerical-clean/bin/python",
                    "-B",
                    "-m",
                    "bitdraft.numerical.fusing",
                    str(path),
                    str(fused),
                ],
                log,
                root,
            )
        discard_features(replay)
        budget = record(template["budget"]) | {
            "updates": target_updates,
            "attempts": target_updates + per_stage + 1,
        }
        intent = template | {
            "corpus": file_reference(fused / "corpus.json"),
            "corpus_format": "fused-corpus-v1",
            "budget": budget,
            "code_sha256": source_identity(root),
        }
        if previous is not None:
            intent = {key: value for key, value in intent.items() if key != "calibration"}
            intent |= {"mode": "continue", "parent": latest_state(previous)}
        states_dir = train / "states"
        has_state_files = (states_dir / "latest.json").exists() or (
            states_dir.exists() and any(states_dir.glob("*.bin"))
        )
        if train.exists() and not has_state_files:
            if has_live_attempt(train):
                raise ValueError("prior stage attempt still owns live work")
            set_aside(train)
        if has_state_files:
            updates = trained_updates(train)
            if (
                not (stage.root / "intent.json").exists()
                or not target_updates - per_stage <= updates <= target_updates
                or not checked_state(train, updates)
            ):
                raise ValueError(
                    "incomplete stage state is missing, corrupt or outside stage bounds"
                )
            prior_intent = read(stage.root / "intent.json")
            if index == 0 and prior_intent.get("parent") is not None:
                raise ValueError("stage 0 intent unexpectedly names a parent")
            if index > 0 and record(prior_intent["parent"])["sha256"] != parent_sha:
                raise ValueError(
                    "stage " + str(index) + " intent parent differs from previous stage"
                )
            intent = prior_intent | {
                "mode": "resume",
                "parent": latest_state(train),
            }
            path = write_spec(stage, "intent-resume-" + str(updates) + ".json", intent)
        else:
            path = write_spec(stage, "intent.json", intent)
        train_stage(path, stage.root, train, string(raw["scope"]), log, root)
        if exported_updates(train) != target_updates or not checked_state(train, target_updates):
            raise ValueError("stage training stopped before a verified export and state")
        state = latest_state(train)
        export_sha = string(read(train / "exports" / "latest.json")["sha256"])
        stage_intent = read(stage.root / "intent.json")
        if index == 0 and stage_intent.get("parent") is not None:
            raise ValueError("stage 0 intent unexpectedly names a parent")
        if index > 0 and record(stage_intent["parent"])["sha256"] != parent_sha:
            raise ValueError("stage " + str(index) + " did not continue from the previous stage")
        verify_stage_journal(train, target_updates, string(state["sha256"]), export_sha)
        store_receipt: Record = {
            "stage": index,
            "updates": target_updates,
            "export": export_sha,
            "state": string(state["sha256"]),
            "parent": parent_sha,
        }
        stage.atomic(receipt, canonical(store_receipt))
        freed = discard_features(fused)
        if previous is not None:
            freed += retire_states(previous)
        for aside in sorted(stage.root.glob("train-unstarted-*")):
            freed += retire_states(aside)
        summary.append(
            {
                "stage": index,
                "status": "trained",
                "updates": target_updates,
                "records": len(ids),
                "skipped": [],
                "freed_feature_bytes": freed,
            }
        )
        previous, parent_sha = train, string(state["sha256"])
    result: Record = {
        "schema": "staged-training-result-v1",
        "stages": summary,
        "final_state": None
        if previous is None
        else verified_state(previous, per_stage * stages, parent_sha),
        "rule": "token streams, specifications, exports and the latest stage's training state are kept; features and earlier stages' states are discarded after use",
    }
    store.atomic(store.root / "result.json", canonical(result))
    return result
