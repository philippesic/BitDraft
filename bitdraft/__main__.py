import argparse
import json
import subprocess
from pathlib import Path

from bitdraft.config import cpu_environment, numerical_python
from bitdraft.contracts import Record, record
from bitdraft.lifecycle import Journal
from bitdraft.storage import output_path, relocated
from bitdraft.supervisor import execute


def human(report: Record) -> str:
    if report.get("kind") == "admission":
        exposure = record(report["exposure"])
        return (
            f"Starting {report['mode']} from {report['starting_name']}.\n"
            f"Mechanism: {report['mechanism']}.\n"
            f"Data: {exposure['sequences']} sequences, {exposure['distinct_positions']} distinct positions; "
            f"{exposure['label_exposures_upper_bound']} maximum planned label exposures, {exposure['mean_visits_upper_bound']} maximum mean additional visits.\n"
            f"Data history: {report['prior_use_warning']}\n"
            f"Limiting risk: {report['limiting_risk']}.\nStop: {report['stop_action']}.\n"
            f"Readiness: {report['readiness']}. Scientific: {report['scientific']}.\n"
            f"Scope: {report['evidence_scope']}."
        )
    if "latest" in report:
        failure = report.get("failure")
        cause = f"Confirmed failure record: {record(failure)}.\n" if failure is not None else ""
        latest = record(report["latest"]) if report.get("latest") is not None else {}
        worker = record(report["worker"]) if report.get("worker") is not None else {}
        admission = record(report["admission"]) if report.get("admission") is not None else {}
        return (
            cause
            + f"Operational: {report['operational']}; controller outcome {latest.get('outcome', 'unknown')}; "
            f"worker stop {worker.get('outcome', 'unknown')}.\n"
            f"Activation: {worker.get('activation', 'unknown; no completed worker evidence')}.\n"
            f"Starting state: {admission.get('starting_name', 'unknown')}; mechanism {admission.get('mechanism', 'unknown')}.\n"
            f"Limiting risk: {admission.get('limiting_risk', 'unknown; admission absent')}.\n"
            f"Cost: {report['attempts']} attempts, {report['cumulative_attempt_seconds']} cumulative seconds.\n"
            f"Scientific: {report['scientific']}.\nObjective: {report['objective']}.\n"
            f"Selection: {report['selection']}."
        )
    return json.dumps(report, indent=2, sort_keys=True)


class Arguments(argparse.Namespace):
    command: str
    as_json: bool
    intent: Path
    output: Path
    requested_output: Path | None
    scope: str
    attempt_seconds: float | None


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m bitdraft")
    parser.add_argument("--json", action="store_true", dest="as_json")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("intent", type=Path)
    run.add_argument("requested_output", metavar="OUTPUT", type=Path, nargs="?")
    run.add_argument("--scope", required=True)
    run.add_argument("--attempt-seconds", type=float, default=None)
    report_parser = commands.add_parser("report")
    report_parser.add_argument("output", type=Path)
    preflight = commands.add_parser("preflight")
    preflight.add_argument("intent", type=Path)
    for command in (run, report_parser, preflight):
        command.add_argument(
            "--json", action="store_true", dest="as_json", default=argparse.SUPPRESS
        )
    arguments = parser.parse_args(namespace=Arguments())
    try:
        if arguments.command == "run":
            arguments.intent = relocated(arguments.intent).resolve()
            arguments.output = output_path(
                arguments.requested_output, "training", arguments.intent.stem
            )
        if arguments.command == "preflight":
            arguments.intent = relocated(arguments.intent).resolve()
            result = subprocess.run(
                [
                    numerical_python(Path(__file__).resolve().parent.parent),
                    "-B",
                    "-m",
                    "bitdraft.numerical.entry",
                    "--preflight",
                    str(arguments.intent.resolve()),
                ],
                env=cpu_environment(),
                check=False,
            )
            return result.returncode
        if arguments.command == "run":

            def emit(value: Record) -> None:
                print(
                    json.dumps(value, sort_keys=True) if arguments.as_json else human(value),
                    flush=True,
                )

            report = execute(
                arguments.intent,
                arguments.output,
                arguments.scope,
                emit,
                maximum_seconds=arguments.attempt_seconds,
            )
        else:
            report = Journal(arguments.output).report(cache_events=False)
        print(json.dumps(report, sort_keys=True) if arguments.as_json else human(report))
        latest = report.get("latest")
        return (
            0
            if report["operational"] == "terminal"
            and latest is not None
            and record(latest).get("outcome") == "complete"
            else 1
        )
    except (OSError, ValueError, KeyError) as error:
        refusal: Record = {
            "outcome": "refused",
            "cause": type(error).__name__,
            "detail": str(error),
        }
        print(json.dumps(refusal))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
