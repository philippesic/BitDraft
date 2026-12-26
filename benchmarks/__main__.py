import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from benchmarks import (
    batched,
    calibration,
    capture,
    gate_verdict,
    lean,
    long_projects,
    native,
    panels,
    profiling,
    project_workflows,
    references,
    replay,
    runner,
    scenario_report,
    sessions,
    staged,
    suite,
    supplement,
    verifier,
    workflows,
)
from benchmarks.acceptance import reduce_rounds
from benchmarks.campaign import preflight
from benchmarks.comparison import Comparison
from benchmarks.reporting import report
from benchmarks.specification import Specification
from bitdraft.config import benchmark_environment, numerical_python
from bitdraft.contracts import Record, sequence
from bitdraft.identity import freeze_source, source_identity
from bitdraft.records import read
from bitdraft.storage import output_path, relocated


class Arguments(argparse.Namespace):
    command: str
    input: Path
    requested_output: Path | None
    frozen: bool


@dataclass(frozen=True)
class Command:
    run: Callable[[Path, Path], Record]
    category: str = "benchmarks"
    numerical: bool = False


def initialize(path: Path, output: Path) -> Record:
    from bitdraft.intent import Intent
    from bitdraft.numerical.entry import geometry
    from bitdraft.numerical.weights import prepare_initialization

    intent = Intent.load(path)
    return prepare_initialization(
        intent.source, intent.vocabulary, intent.memory_bytes, geometry(intent), output
    )


def admit_bank_command(path: Path, output: Path) -> Record:
    from benchmarks.bank_admission import admit

    return admit(path, output)


def campaign_command(path: Path, output: Path) -> Record:
    from benchmarks.resident import campaign

    return campaign(path, output)


def curate_command(path: Path, output: Path) -> Record:
    from benchmarks.bank import curate

    return curate(path, output)


def evaluate_command(path: Path, output: Path) -> Record:
    from bitdraft.numerical.evaluation import evaluate

    return evaluate(path, output)


def prepare_gate_command(path: Path, output: Path) -> Record:
    from benchmarks.release_gate import prepare_gate

    return prepare_gate(path, output)


def prepare_replays_command(path: Path, output: Path) -> Record:
    from benchmarks.replays import prepare

    return prepare(path, output)


def replay_agreement_command(path: Path, output: Path) -> Record:
    from bitdraft.numerical.agreement import agreement

    return agreement(path, output)


def select_expansion_command(path: Path, output: Path) -> Record:
    from benchmarks.expansion import expand

    return expand(path, output)


def select_retrain_command(path: Path, output: Path) -> Record:
    from benchmarks.retrain_bank import select_retrain

    return select_retrain(path, output)


def vocabulary_variants_command(path: Path, output: Path) -> Record:
    from bitdraft.numerical.vocabulary_variants import write_variants

    return write_variants(path, output)


def write_bank_command(path: Path, output: Path) -> Record:
    from benchmarks.bank_writer import write_bank

    return write_bank(path, output)


COMMANDS = {
    "admit-bank": Command(admit_bank_command, "bank", numerical=True),
    "build-table-quantizer": Command(native.table_quantizer, "native"),
    "calibrate-depth": Command(calibration.calibrate),
    "campaign": Command(campaign_command, "training", numerical=True),
    "capture": Command(capture.capture, "datasets", numerical=True),
    "compare": Command(runner.compare),
    "curate": Command(curate_command, "bank", numerical=True),
    "evaluate": Command(evaluate_command, numerical=True),
    "gate-verdict": Command(gate_verdict.gate_verdict),
    "generate-sessions": Command(sessions.generate, "datasets"),
    "live": Command(workflows.live),
    "native-build": Command(native.build, "native"),
    "native-helpers": Command(native.helpers, "native"),
    "plan-long-projects": Command(long_projects.plan, "datasets"),
    "prepare-checks": Command(lean.prepare),
    "prepare-gate": Command(prepare_gate_command, numerical=True),
    "prepare-initialization": Command(initialize, "models", numerical=True),
    "prepare-long-projects": Command(long_projects.prepare, "datasets", numerical=True),
    "prepare-panels": Command(panels.panels),
    "prepare-project-workflows": Command(project_workflows.prepare),
    "prepare-replays": Command(prepare_replays_command, numerical=True),
    "profile-native": Command(profiling.profile),
    "record-reference": Command(references.register, "benchmarks"),
    "replay-agreement": Command(replay_agreement_command, numerical=True),
    "replay-tokens": Command(replay.replay, "datasets", numerical=True),
    "scenario-report": Command(scenario_report.report),
    "select-expansion": Command(select_expansion_command, "bank", numerical=True),
    "select-retrain": Command(select_retrain_command, "bank", numerical=True),
    "select-supplement": Command(supplement.supplement, "bank"),
    "staged-train": Command(staged.staged_train, "training"),
    "suite": Command(suite.suite),
    "verify-greedy": Command(verifier.verify_greedy),
    "verify-sampler": Command(verifier.verify_sampler),
    "vocabulary-variants": Command(vocabulary_variants_command, "models", numerical=True),
    "write-bank": Command(write_bank_command, "datasets", numerical=True),
    "write-batched": Command(batched.write_batched, "datasets"),
}


def plan(path: Path, hashed: bool) -> Record:
    if read(path)["schema"] == "native-comparison-v1":
        native_spec = Comparison.load(path)
        if hashed:
            native_spec.verify()
        factor = native_spec.repeats * len(native_spec.arms) * len(native_spec.sampling.seeds)
        groups = native_spec.block_count()
        result = {
            "tier": native_spec.tier,
            "role": native_spec.role,
            "tasks": len(native_spec.tasks),
            "arms": [arm.name for arm in native_spec.arms],
            "historical_arms": [name for name, _ in native_spec.references],
            "measured_units": len(native_spec.tasks) * factor,
            "unit": "live episodes" if native_spec.tier == "live" else "native completion requests",
            "warmup_units": native_spec.warmups * groups * factor,
            "model_and_runtime_artifacts_hashed": hashed,
            "scope": "CPU input/coverage plan; hardware support, execution, performance and authority remain separate",
        }
    else:
        spec = Specification.load(path)
        result = spec.report()
        if hashed:
            if not spec.features:
                raise ValueError("no feature artifacts declared")
            for artifact in spec.features:
                artifact.verify()
            result["authenticated_artifacts"] = len(spec.features)
    return result


def launch(args: Arguments, output: Path | None, numerical: bool) -> int:
    root = Path(__file__).resolve().parents[1]
    snapshot = root
    inputs = [str(args.input)]
    if output is not None:
        snapshot = freeze_source(
            root, output.resolve().parent / "executed-sources", source_identity(root), 0
        )
        inputs.append(str(output.resolve()))
    python = numerical_python(root) if numerical else sys.executable
    return subprocess.run(
        [python, "-B", "-m", "benchmarks", "--frozen", args.command, *inputs],
        cwd=snapshot,
        env=benchmark_environment(root, snapshot),
        check=False,
    ).returncode


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m benchmarks")
    parser.add_argument("--frozen", action="store_true", help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in (
        "plan",
        "verify-inputs",
        "reduce-trace",
        "campaign-report",
        "campaign-preflight",
        *COMMANDS,
    ):
        command = commands.add_parser(name)
        command.add_argument("input", type=Path)
        if name in COMMANDS:
            command.add_argument("requested_output", metavar="OUTPUT", type=Path, nargs="?")
    args = parser.parse_args(namespace=Arguments())
    try:
        args.input = relocated(args.input).resolve()
        if args.command == "campaign-preflight":
            if not args.frozen:
                return launch(args, None, True)
            result = preflight(args.input)
        elif args.command == "campaign-report":
            result = report(args.input)
        elif args.command == "reduce-trace":
            result = reduce_rounds(sequence(read(args.input, 16 * 1024 * 1024)["rounds"]))
        elif args.command in {"plan", "verify-inputs"}:
            result = plan(args.input, args.command == "verify-inputs")
        else:
            selected = COMMANDS[args.command]
            if args.command == "record-reference" and args.requested_output is None:
                args.requested_output = Path("artifacts/benchmarks/references")
            output = output_path(args.requested_output, selected.category, args.input.stem)
            if not args.frozen and args.command != "staged-train":
                return launch(args, output, selected.numerical)
            result = selected.run(args.input, output)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError) as error:
        refusal: Record = {"outcome": "refused", "detail": str(error)}
        print(json.dumps(refusal))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
