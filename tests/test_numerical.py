import ast
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from bitdraft.config import cpu_environment, numerical_python
from tools.contracts import sequence, string
from tools.repo_files import read_toml


def numerical_classes() -> dict[str, set[str]]:
    classes: dict[str, set[str]] = {}
    for path in sorted(Path("tests/numerical").glob("test*.py")):
        module = ".".join(path.with_suffix("").parts)
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.ClassDef):
                tests = {
                    f"{module}.{node.name}.{item.name}"
                    for item in node.body
                    if isinstance(item, ast.FunctionDef) and item.name.startswith("test")
                }
                if tests:
                    classes[f"{module}.{node.name}"] = tests
    return classes


def run_class(name: str, environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [numerical_python(Path.cwd()), "-B", "-m", "unittest", "-b", "-v", name],
        env=environment,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=60,
    )


def supervisor_first(name: str) -> bool:
    return not name.startswith("tests.numerical.test_supervisor.")


def test_numerical_profile() -> None:
    classes = numerical_classes()
    assert classes
    environment = cpu_environment()
    with tempfile.TemporaryDirectory(dir=environment["TMPDIR"]) as cache:
        subprocess.run(
            [
                numerical_python(Path.cwd()),
                "-I",
                "-X",
                f"pycache_prefix={cache}",
                "-c",
                "import torch; torch.optim.AdamW([torch.empty(0)])",
            ],
            env=environment,
            check=False,
            timeout=60,
        )
        environment["PYTHONPYCACHEPREFIX"] = cache
        order = sorted(classes, key=supervisor_first)
        with ThreadPoolExecutor(max_workers=16) as pool:
            results = dict(zip(order, pool.map(partial(run_class, environment=environment), order)))
    completed: set[str] = set()
    for name in classes:
        result = results[name]
        assert result.returncode == 0 and "OK" in result.stdout, result.stdout
        assert not any(
            word in result.stdout.lower() for word in ("skipped", "expected failures", "unexpected")
        ), result.stdout
        completed |= {
            line.split(" (", 1)[1].split(")", 1)[0]
            for line in result.stdout.splitlines()
            if line.endswith(" ... ok")
        }
    discovered = set().union(*classes.values())
    assert completed == discovered, sorted(completed ^ discovered)
    required = {
        string(v) for v in sequence(read_toml(Path("policy/numerical.toml"))["required_tests"])
    }
    names = {name.rsplit(".", 1)[1] for name in completed}
    assert required and required <= names, sorted(required - names)
