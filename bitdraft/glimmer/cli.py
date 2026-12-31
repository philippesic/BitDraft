from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from bitdraft.glimmer.workspace import ROOT, audit, stage, status, verify_models
from bitdraft.io import Record


def configure(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("status", help="verify source pins and report local asset availability")
    commands.add_parser("audit", help="recheck saved runs against the original dependency lock")
    setup = commands.add_parser(
        "stage", help="install missing pinned workflow files without overwrites"
    )
    setup.add_argument("directory", nargs="?", type=Path, default=ROOT / "artifacts")
    models = commands.add_parser(
        "verify-models", help="check all 44 official files against tracked hashes"
    )
    models.add_argument(
        "directory", nargs="?", type=Path, default=ROOT / "artifacts/glimmer-production"
    )
    commands.add_parser("smoke", help="run CPU synthetic QAT, restart and GGUF checks")
    hybrid = commands.add_parser("hybrid", help="export mixed precision from matched controls")
    hybrid.add_argument("binary", type=Path)
    hybrid.add_argument("matched", type=Path)
    hybrid.add_argument("output", type=Path)
    hybrid.add_argument("--part", choices=("down", "up_down", "last"), default="down")
    score = commands.add_parser(
        "score", help="check paired selector walks and decompose prefix scores"
    )
    score.add_argument("directory", type=Path)
    for name, help_text in (
        ("data", "capture, corpus checks and replay"),
        ("runtime", "verify, prepare or build a native profile"),
        ("writer", "run the pinned official NVFP4 capture workflow"),
        ("candidate", "queue a compatible checkpoint replay through jobwatch"),
    ):
        task = commands.add_parser(name, help=help_text, description=help_text)
        task.add_argument("arguments", nargs=argparse.REMAINDER, help="arguments for " + name)


def run(args: argparse.Namespace) -> int:
    result: Record
    if args.action == "audit":
        return audit()
    if args.action == "stage":
        result = stage(args.directory)
    elif args.action == "status":
        result = status()
    elif args.action == "verify-models":
        result = verify_models(args.directory)
    elif args.action == "hybrid":
        from bitdraft.glimmer.hybrid import export_hybrid

        result = export_hybrid(args.binary, args.matched, args.output, args.part)
    elif args.action == "score":
        from bitdraft.glimmer.evaluation import evaluate

        result = evaluate(args.directory)
    elif args.action == "smoke":
        return subprocess.call(
            [sys.executable, "-m", "bitdraft.glimmer.trainer.smoke_verify", "--device", "cpu"]
        )
    elif args.action == "runtime":
        return subprocess.call([ROOT / "native/glimmer/runtime", *args.arguments])
    elif args.action in ("writer", "candidate"):
        folder = ROOT / "artifacts"
        stage(folder)
        script = "fast-writer/run" if args.action == "writer" else "candidate-replay/queue"
        return subprocess.call([folder / "recovery" / script, *args.arguments])
    else:
        raise ValueError("unknown Glimmer command")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0
