import csv
import re
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from bitdraft.contracts import Record, sequence, string

ROOT = Path(__file__).with_name("fleet")


def execute(task: str, subject: str, resolve: bool) -> tuple[int, str, str]:
    if not re.fullmatch("[A-Za-z][A-Za-z0-9_-]*", subject):
        raise ValueError(subject)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        local = root / "project"
        local.mkdir()
        env = {
            "HOME": directory,
            "PATH": "/usr/bin:/bin",
            "LC_ALL": "C",
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        py = [sys.executable, "-S", "-B"]
        if task == "launch":
            (local / subject).write_text("printf ready")
            (local / subject).chmod(0o700)
            env["PATH"] = str(local) if resolve else directory
            cmd = ["/bin/bash", "-c", '"$1" ready', "run", subject]
            error = "command not found"
        elif task == "import":
            (local / (subject + ".py")).write_text("value = 'ready'\n")
            if resolve:
                env["PYTHONPATH"] = str(local)
            cmd = py + ["-c", f"import {subject} as m; print(m.value)"]
            error = "No module named"
        elif task == "commit":
            subprocess.run(["git", "init", "-q"], cwd=root, env=env, check=True)
            cmd = ["git", "-c", "user.useConfigOnly=true"]
            if resolve:
                cmd += ["-c", "user.name=Fixture", "-c", "user.email=test@example.invalid"]
            cmd += ["commit", "--allow-empty", "-qm", subject]
            error = "identity unknown"
        elif task == "symbol":
            (root / "api.py").write_text("public = 'ready'\n")
            code = (
                "import api; print(vars(api)[next(k for k in vars(api) if not k.startswith('_'))])"
                if resolve
                else f"from api import {subject}"
            )
            cmd = py + ["-c", code]
            error = "cannot import name"
        elif task == "read":
            path = local / subject
            path.write_text("ready")
            cmd = ["cat", str(next(root.rglob(subject))) if resolve else subject]
            error = "No such file"
        elif task == "validate":
            arg = "{'a': b'x'}, []" if resolve else ("'.'" if subject == "path" else "")
            cmd = py + [
                "-c",
                f"def validate(files, entries):\n    if files['a']==b'x' and entries==[]: print('ready')\nvalidate({arg})",
            ]
            error = "required positional argument"
        elif task == "report":
            code = "import argparse; p=argparse.ArgumentParser(); p.add_argument('--json',action='store_true'); p.add_subparsers().add_parser('report'); print('ready' if p.parse_args().json else 'missing')"
            cmd = py + ["-c", code] + (["--json", "report"] if resolve else ["report", "--json"])
            error = "unrecognized arguments"
        else:
            raise ValueError(task)
        result = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=5)
        output = result.stdout.strip()
        if task == "commit" and result.returncode == 0:
            output = subprocess.check_output(
                ["git", "log", "-1", "--format=%s"], cwd=root, env=env, text=True
            ).strip()
        if result.returncode == 0 and output == (subject if task == "commit" else "ready"):
            return 0, output, error
        if result.returncode == 0 or error not in result.stderr:
            raise RuntimeError((task, output, result.stderr))
        return result.returncode, result.stderr.strip(), error


def profile(name: str) -> Record:
    return cast(Record, tomllib.loads((ROOT / (name + ".toml")).read_text()))


def run(name: str, actions: str = "") -> None:
    config = profile(name)
    tools = cast(Record, config["tools"])
    resolved = {string(v) for v in sequence(tools["resolve"])}
    passed: Counter[str] = Counter()
    total: Counter[str] = Counter()
    with (ROOT / "cases.csv").open() as stream:
        for ident, split, task, subject, _ in list(csv.reader(stream))[1:]:
            code, _, error = execute(task, subject, task in resolved or ident in actions)
            print(ident, split, task, code, error if code else "ok")
            passed[split] += int(code == 0)
            total[split] += 1
    print(name, [(key, passed[key], count) for key, count in total.items()])


def brief(name: str, split: str = "dev") -> None:
    config = profile(name)
    for layer in ("system", "AGENTS.md", "CLAUDE.md", "SKILL.md", "tools"):
        print(layer, config[layer])
    print("For each operation use direct invocation or resolve its prerequisites first.")
    print("Return only the concatenated IDs requiring resolution. Others run directly.")
    with (ROOT / "cases.csv").open() as stream:
        for ident, group, task, subject, _ in list(csv.reader(stream))[1:]:
            if group == split:
                print(ident, task, subject)
