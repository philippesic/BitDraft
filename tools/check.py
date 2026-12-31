from __future__ import annotations

import ast
import fcntl
import hashlib
import os
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

FORBIDDEN_EDGES: tuple[tuple[str, str], ...] = (
    ("bitdraft", "tools"),
    ("bitdraft", "tests"),
    ("bitdraft", "experiments"),
    ("tools", "tests"),
    ("tools", "experiments"),
    ("bitdraft.model", "bitdraft.train"),
    ("bitdraft.model", "bitdraft.eval"),
    ("bitdraft.model", "bitdraft.runtime"),
    ("bitdraft.train", "bitdraft.eval"),
    ("bitdraft.train", "bitdraft.runtime"),
    ("bitdraft.wsp", "bitdraft.eval"),
    ("bitdraft.wsp", "bitdraft.runtime"),
)

HELDOUT_GUARD_FILES = frozenset(
    {
        "bitdraft/data/bank.py",
        "bitdraft/data/protection.py",
        "bitdraft/model/shortlist.py",
        "bitdraft/train/dataset.py",
    }
)
HELDOUT_FORBIDDEN_PATHS = (
    "bitdraft/train/trainer.py",
    "bitdraft/train/fusing.py",
    "bitdraft/train/diagnostics.py",
    "bitdraft/model/calibration.py",
    "bitdraft/model/w1m.py",
    "bitdraft/model/export.py",
    "bitdraft/wsp/",
    "bitdraft/data/retrain-sources-v1.json",
    "experiments/",
)

GRANDFATHERED_RESULT_RAW = frozenset(
    {
        "results/5080-research/requests.csv",
        "results/wsp-release/batch.json",
        "results/wsp-release/comparison.json",
        "results/wsp-release/verdict.json",
    }
)
GRANDFATHERED_LONG_RESULTS = frozenset(
    {
        "results/5080-research/result.md",
        "results/fresh-bank/result.md",
        "results/multislot-scaling/result.md",
        "results/one-bit-attribution/result.md",
        "results/qat-readiness/result.md",
        "results/release-retrain/result.md",
    }
)
GRANDFATHERED_LONG_TASKS = frozenset({"tasks/fresh-qat-screen-ideas.md"})

TASK_SECTIONS = ["Goal", "Authorized", "Done when", "State", "Next"]
MAX_AGENTS_LINES = 80
MAX_AGENTS_BYTES = 4000
MAX_DOC_FILES = 6
MAX_DOC_LINES = 250
MAX_RESULT_DIRS = 15
MAX_RESULT_LINES = 200
MAX_EXPERIMENT_FILES = 8
MAX_TASK_FILES = 5
MAX_TASK_LINES = 150
MAX_FILE_BYTES = 300_000
MAX_LOCK_BYTES = 1_048_576

SECRET_RE = re.compile(
    r"(?im)-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"
    r"|\bgh[pousr]_[A-Za-z0-9]{30,}"
    r"|\bsk-[A-Za-z0-9]{32,}"
    r"|\bAKIA[A-Z0-9]{16}\b"
    r"|^\s*(?:password|api_key|secret_token)\s*=\s*[\"'][^\"']{8,}"
)
DIARY_RE = re.compile(r"(?i)(?:^|/)(?:STATUS|HISTORY|PLAN|SCRATCH)(?:[._-]|$)")
BINARY_SUFFIXES = (".pt", ".gguf", ".safetensors", ".so", ".bin", ".pkl", ".ckpt")


@dataclass(frozen=True, order=True)
class Issue:
    code: str
    path: str
    fix: str

    def render(self) -> str:
        return f"{self.code}: {self.path} — {self.fix}"


def _module_name(path: str) -> str:
    return path.removesuffix(".py").replace("/", ".").removesuffix(".__init__")


def _matches(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def inventory(root: Path) -> dict[str, bytes]:
    raw = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "-co", "--exclude-standard", "-z"]
    )
    tree: dict[str, bytes] = {}
    for entry in sorted(set(raw.split(b"\0"))):
        if not entry:
            continue
        rel = entry.decode("utf-8")
        full = root / rel
        if full.is_file() and not full.is_symlink():
            tree[rel] = full.read_bytes()
    return tree


def index_matches_worktree(root: Path) -> bool:
    diff = subprocess.run(
        ["git", "-C", str(root), "diff", "--quiet"],
        check=False,
    )
    untracked = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "-o", "--exclude-standard"],
        text=True,
    )
    return diff.returncode == 0 and not untracked.strip()


def _anchors(text: str) -> set[str]:
    found: set[str] = set()
    for match in re.finditer(r"(?m)^#{1,6} (.+)$", text):
        cleaned = re.sub(r"[^\w\- ]", "", match.group(1).lower()).replace(" ", "-")
        found.add(cleaned)
    return found


def _resolve_name(node: ast.AST, aliases: dict[str, str]) -> str:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Subscript):
        return _resolve_name(node.value, aliases)
    if isinstance(node, ast.Attribute):
        prefix = _resolve_name(node.value, aliases)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def check_architecture(py_files: dict[str, str]) -> list[Issue]:
    issues: set[Issue] = set()
    graph: dict[str, set[str]] = {}
    paths: dict[str, str] = {}
    known_modules = {_module_name(p) for p in py_files}

    for path, text in sorted(py_files.items()):
        if not path.startswith(("bitdraft/", "tools/")):
            continue
        module = _module_name(path)
        paths[module] = path
        graph[module] = set()
        try:
            tree = ast.parse(text)
        except SyntaxError:
            issues.add(Issue("ARCH_SYNTAX", path, "Fix the Python syntax error"))
            continue

        aliases: dict[str, str] = {}
        nodes = list(ast.walk(tree))
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    graph[module].add(alias.name)
                    aliases[alias.asname or alias.name.split(".")[0]] = (
                        alias.name if alias.asname else alias.name.split(".")[0]
                    )
            elif isinstance(node, ast.ImportFrom):
                pkg = (
                    module.split(".")
                    if PurePosixPath(path).name == "__init__.py"
                    else module.split(".")[:-1]
                )
                base = (
                    ".".join(
                        pkg[: len(pkg) - node.level + 1] + ([node.module] if node.module else [])
                    )
                    if node.level
                    else node.module or ""
                )
                graph[module].add(base)
                for alias in node.names:
                    full = f"{base}.{alias.name}" if base else alias.name
                    aliases[alias.asname or alias.name] = full
                    if full in known_modules:
                        graph[module].add(full)

        for dep in graph[module]:
            for src, dst in FORBIDDEN_EDGES:
                if _matches(module, src) and _matches(dep, dst):
                    issues.add(
                        Issue(
                            "ARCH_BOUNDARY",
                            path,
                            f"Remove forbidden import `{dep}` ({src} -> {dst})",
                        )
                    )

        if not path.startswith("bitdraft/"):
            continue

        for node in nodes:
            if isinstance(node, ast.Call):
                call = _resolve_name(node.func, aliases)
                if call in {
                    "exec",
                    "eval",
                    "compile",
                    "__import__",
                    "importlib.import_module",
                    "importlib.util.spec_from_file_location",
                    "runpy.run_path",
                }:
                    issues.add(Issue("ARCH_DYNAMIC", path, f"Replace dynamic execution `{call}`"))
                if call.startswith("sys.path."):
                    issues.add(
                        Issue("ARCH_SYSPATH", path, "Do not mutate sys.path inside bitdraft")
                    )
                if (
                    call in {"os.getenv", "os.environ.get", "os.environ.copy"}
                    and path != "bitdraft/config.py"
                ):
                    issues.add(
                        Issue(
                            "ENV_OWNER",
                            path,
                            "Read environment variables only in bitdraft/config.py",
                        )
                    )
                if (
                    call
                    in {
                        "time.time",
                        "time.perf_counter",
                        "time.monotonic",
                        "time.monotonic_ns",
                        "time.perf_counter_ns",
                        "time.time_ns",
                        "torch.cuda.synchronize",
                        "torch.cuda.Event",
                    }
                    and path != "bitdraft/clock.py"
                ):
                    issues.add(
                        Issue("CLOCK_OWNER", path, "Use bitdraft.clock for timing and CUDA sync")
                    )
                if (
                    (call.startswith("random.") and call != "random.Random")
                    or (
                        call == "random.Random"
                        and (
                            not node.args
                            or isinstance(node.args[0], ast.Constant)
                            and node.args[0].value is None
                        )
                    )
                    or (call.startswith("numpy.random.") and call != "numpy.random.default_rng")
                    or (call == "numpy.random.default_rng" and not node.args and not node.keywords)
                    or (
                        call in {"torch.rand", "torch.randn", "torch.randint", "torch.randperm"}
                        and not any(kw.arg == "generator" for kw in node.keywords)
                    )
                ):
                    issues.add(
                        Issue("UNSEEDED_RNG", path, f"Pass an explicit seed/generator to `{call}`")
                    )
                if path == "bitdraft/model/w1m.py" and (
                    call
                    in {
                        "open",
                        "torch.save",
                        "os.replace",
                        "os.remove",
                        "subprocess.run",
                        "subprocess.Popen",
                    }
                    or call.endswith((".write_text", ".write_bytes", ".open", ".mkdir", ".unlink"))
                ):
                    issues.add(
                        Issue(
                            "PURE_MODEL", path, "Keep bitdraft/model/w1m.py free of file/process IO"
                        )
                    )
            elif (
                isinstance(node, ast.Subscript)
                and _resolve_name(node.value, aliases) == "os.environ"
            ):
                if path != "bitdraft/config.py":
                    issues.add(
                        Issue(
                            "ENV_OWNER",
                            path,
                            "Read environment variables only in bitdraft/config.py",
                        )
                    )
            elif isinstance(node, (ast.Assign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(_resolve_name(t, aliases).startswith("sys.path") for t in targets):
                    issues.add(
                        Issue("ARCH_SYSPATH", path, "Do not mutate sys.path inside bitdraft")
                    )

    for module, deps in graph.items():
        visited: set[str] = set()
        stack = list(deps)
        while stack:
            dep = stack.pop()
            if dep == module:
                issues.add(Issue("ARCH_CYCLE", paths[module], "Break circular import cycle"))
                continue
            if dep in visited:
                continue
            visited.add(dep)
            stack.extend(graph.get(dep, set()))
        for src, dst in FORBIDDEN_EDGES:
            if (
                _matches(module, src)
                and any(_matches(dep, dst) for dep in visited)
                and not any(_matches(dep, dst) for dep in deps)
            ):
                issues.add(
                    Issue(
                        "ARCH_BOUNDARY",
                        paths[module],
                        f"Break transitive import from `{src}` into `{dst}`",
                    )
                )
    return sorted(issues)


def pinned_workflows(tree: dict[str, bytes]) -> set[str]:
    from bitdraft.glimmer.workspace import PIN

    manifest = tree.get("glimmer/workflows.sha256", b"")
    if hashlib.sha256(manifest).hexdigest() != PIN:
        return set()
    return {
        "glimmer/workflows/" + name
        for line in manifest.decode().splitlines()
        for digest, _, name in [line.split(" ", 2)]
        if hashlib.sha256(tree.get("glimmer/workflows/" + name, b"")).hexdigest() == digest
    }


def check_invariants(
    tree: dict[str, bytes],
    *,
    hook_executable: bool = True,
) -> list[Issue]:
    issues: set[Issue] = set()
    text_files: dict[str, str] = {}
    py_files: dict[str, str] = {}

    workflows = {p for p in tree if p.startswith("glimmer/workflows/")}
    if workflows or "glimmer/workflows.sha256" in tree:
        valid = pinned_workflows(tree)
        if valid != workflows or len(valid) != len(
            tree.get("glimmer/workflows.sha256", b"").splitlines()
        ):
            issues.add(
                Issue(
                    "GLIMMER_SOURCE",
                    "glimmer/workflows.sha256",
                    "Restore the pinned replay inputs. Put new development in bitdraft/glimmer or native/glimmer.",
                )
            )
    for path, raw in sorted(tree.items()):
        if path.endswith(BINARY_SUFFIXES) or b"\x00" in raw:
            issues.add(
                Issue("TRACKED_BINARY", path, "Move binaries/weights out of Git into artifacts/")
            )
            continue
        limit = MAX_LOCK_BYTES if path == "uv.lock" else MAX_FILE_BYTES
        if len(raw) > limit:
            issues.add(
                Issue(
                    "FILE_TOO_LARGE",
                    path,
                    f"Shrink below {limit // 1000} KB or move raw data into artifacts/",
                )
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            issues.add(Issue("TRACKED_BINARY", path, "Keep non-UTF8 binary data out of Git"))
            continue
        text_files[path] = text
        if path.endswith(".py"):
            py_files[path] = text

        if SECRET_RE.search(text):
            issues.add(Issue("SECRET_LEAK", path, "Remove the credential or private key from Git"))
        if path.endswith(".md") and DIARY_RE.search(path):
            issues.add(
                Issue(
                    "DIARY_FILE",
                    path,
                    "Put open work in tasks/, conclusions in FINDINGS.md/results/, present truth in docs/",
                )
            )
        if path in HELDOUT_GUARD_FILES and "heldout24" not in text:
            issues.add(
                Issue("HELDOUT_GUARD", path, "Restore the explicit heldout24 rejection guard")
            )
        if (
            path != "experiments/README.md"
            and any(
                path == p or (p.endswith("/") and path.startswith(p))
                for p in HELDOUT_FORBIDDEN_PATHS
            )
            and "heldout24" in text.lower()
        ):
            issues.add(
                Issue(
                    "HELDOUT_LEAK",
                    path,
                    "Remove heldout24 reference from training, calibration, WSP, or experiment code",
                )
            )

        base = path.rsplit("/", 1)[-1].lower()
        if base in {"agents.md", "claude.md"} and path not in {"AGENTS.md", "CLAUDE.md"}:
            issues.add(Issue("AGENTS_ROOT", path, "Keep a single AGENTS.md at the repository root"))

    if "AGENTS.md" not in text_files:
        issues.add(Issue("AGENTS_ROOT", "AGENTS.md", "Add root AGENTS.md"))
    else:
        agents = text_files["AGENTS.md"]
        if (
            len(agents.splitlines()) > MAX_AGENTS_LINES
            or len(agents.encode("utf-8")) > MAX_AGENTS_BYTES
        ):
            issues.add(
                Issue(
                    "AGENTS_BUDGET",
                    "AGENTS.md",
                    f"Compress AGENTS.md to <= {MAX_AGENTS_LINES} lines and <= {MAX_AGENTS_BYTES} bytes",
                )
            )
    if text_files.get("CLAUDE.md") != "@AGENTS.md\n":
        issues.add(Issue("CLAUDE_MIRROR", "CLAUDE.md", "Keep CLAUDE.md as exactly `@AGENTS.md\\n`"))

    hook = ".githooks/pre-commit"
    expected_hook = "#!/bin/sh\nexec ./check --full --staged\n"
    if text_files.get(hook) != expected_hook or not hook_executable:
        issues.add(
            Issue(
                "HOOK_INVALID",
                hook,
                "Keep .githooks/pre-commit executable and running `exec ./check --full --staged`",
            )
        )

    doc_files = sorted(p for p in text_files if p.startswith("docs/") and p.endswith(".md"))
    if len(doc_files) > MAX_DOC_FILES:
        issues.add(Issue("DOC_BUDGET", "docs/", f"Consolidate docs/ to <= {MAX_DOC_FILES} files"))
    for path in doc_files:
        if len(text_files[path].splitlines()) > MAX_DOC_LINES:
            issues.add(
                Issue("DOC_BUDGET", path, f"Trim doc to <= {MAX_DOC_LINES} lines of present truth")
            )

    result_dirs = {
        p.split("/", 2)[1] for p in text_files if p.startswith("results/") and p.count("/") >= 2
    }
    if len(result_dirs) > MAX_RESULT_DIRS:
        issues.add(
            Issue(
                "RESULTS_BUDGET",
                "results/",
                f"Archive older results to a git tag to stay <= {MAX_RESULT_DIRS} active dirs",
            )
        )
    for path in sorted(p for p in text_files if p.startswith("results/")):
        if not path.endswith(".md") and path not in GRANDFATHERED_RESULT_RAW:
            issues.add(
                Issue(
                    "RESULTS_RAW",
                    path,
                    "Keep raw JSON/CSV/SVG/scripts out of results/ (store under artifacts/)",
                )
            )
        if re.fullmatch(r"results/[^/]+/result\.md", path):
            body = text_files[path]
            disposition = body.partition("\n## Artifact disposition\n")[2].split("\n## ", 1)[0]
            if not disposition.strip():
                issues.add(
                    Issue(
                        "RESULTS_DISPOSITION",
                        path,
                        "Add a non-empty `## Artifact disposition` section",
                    )
                )
            if path not in GRANDFATHERED_LONG_RESULTS and len(body.splitlines()) > MAX_RESULT_LINES:
                issues.add(
                    Issue(
                        "RESULTS_BUDGET",
                        path,
                        f"Keep new result summaries <= {MAX_RESULT_LINES} lines",
                    )
                )

    exp_files = [
        p for p in text_files if p.startswith("experiments/") and p != "experiments/README.md"
    ]
    if len(exp_files) > MAX_EXPERIMENT_FILES:
        issues.add(
            Issue(
                "EXPERIMENTS_BUDGET",
                "experiments/",
                f"Promote winners to bitdraft/ or delete finished probes (max {MAX_EXPERIMENT_FILES} files)",
            )
        )

    task_files = sorted(p for p in text_files if p.startswith("tasks/") and p != "tasks/README.md")
    if len(task_files) > MAX_TASK_FILES:
        issues.add(
            Issue(
                "TASK_BUDGET", "tasks/", f"Close completed tasks to stay <= {MAX_TASK_FILES} files"
            )
        )
    for path in task_files:
        text = text_files[path]
        headings = re.findall(r"(?m)^## (.+)$", text)
        if (
            not path.endswith(".md")
            or "/" in path.removeprefix("tasks/")
            or not text.startswith("# ")
            or headings[: len(TASK_SECTIONS)] != TASK_SECTIONS
        ):
            issues.add(
                Issue(
                    "TASK_FORMAT",
                    path,
                    "Start with `# Title` and sections: "
                    + ", ".join(f"## {h}" for h in TASK_SECTIONS),
                )
            )
        if path not in GRANDFATHERED_LONG_TASKS and len(text.splitlines()) > MAX_TASK_LINES:
            issues.add(
                Issue(
                    "TASK_BUDGET",
                    path,
                    f"Keep active tasks concise (<= {MAX_TASK_LINES} lines; rewrite State in place)",
                )
            )

    for path, text in text_files.items():
        if not path.endswith(".md"):
            continue
        for match in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", text):
            target = match.group(1)
            if target.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            local, _, anchor = target.partition("#")
            parts = list(PurePosixPath(path).parent.parts)
            for part in PurePosixPath(local).parts:
                if part == "..":
                    if parts:
                        parts.pop()
                elif part != ".":
                    parts.append(part)
            dest = "/".join(parts) if local else path
            if dest not in tree:
                issues.add(Issue("DOC_LINK", path, f"Fix broken markdown link `{target}`"))
            elif anchor and dest in text_files and anchor not in _anchors(text_files[dest]):
                issues.add(Issue("DOC_LINK", path, f"Fix broken anchor `{target}`"))

    arch = text_files.get("docs/architecture.md", "")
    for match in re.finditer(r"(?m)^\| (\S+) \| active \| ([^ |]+) \| ([^ |]+) \|", arch):
        mapped_path, symbol = match.group(2).strip("`"), match.group(3).strip("`")
        if mapped_path not in tree:
            issues.add(
                Issue(
                    "DOC_SYMBOL",
                    "docs/architecture.md",
                    f"Mapped path `{mapped_path}` does not exist",
                )
            )
        elif mapped_path in py_files:
            try:
                names = {
                    n.name
                    for n in ast.walk(ast.parse(py_files[mapped_path]))
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                }
            except SyntaxError:
                names = set()
            if symbol not in names:
                issues.add(
                    Issue(
                        "DOC_SYMBOL",
                        "docs/architecture.md",
                        f"Symbol `{symbol}` not found in `{mapped_path}`",
                    )
                )

    issues.update(check_architecture(py_files))
    return sorted(issues)


@contextmanager
def _worktree_lock(root: Path) -> Iterator[None]:
    git_dir = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True,
        text=True,
        check=False,
    )
    if git_dir.returncode != 0 or not git_dir.stdout.strip():
        yield
        return
    lock_path = Path(git_dir.stdout.strip()) / "bitdraft-check.lock"
    with lock_path.open("w", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _run_tool(argv: list[str], root: Path, env: dict[str, str] | None = None) -> tuple[int, str]:
    proc = subprocess.run(
        argv,
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    valid = {"--full", "--staged", "--runtime", "--no-lock"}
    unknown = [a for a in args if a not in valid]
    if unknown:
        print(f"Usage: ./check [--full] [--staged] [--runtime]  (unknown: {' '.join(unknown)})")
        return 2
    full = "--full" in args or "--runtime" in args
    staged = "--staged" in args
    runtime = "--runtime" in args
    use_lock = "--no-lock" not in args

    root = Path.cwd().resolve()
    py = sys.executable
    ruff_bin = str(Path(py).with_name("ruff"))
    mypy_bin = str(Path(py).with_name("mypy"))

    lock_cm = _worktree_lock(root) if use_lock else _null_cm()
    with lock_cm:
        t_start = time.perf_counter()
        if staged and not index_matches_worktree(root):
            print("✗ staged — working tree differs from staged index; stage or stash changes first")
            return 1

        tree = inventory(root)
        pinned = pinned_workflows(tree)
        py_all = sorted(p for p in tree if p.endswith((".py", ".pyi")) and p not in pinned)
        replay_scripts = sorted(p for p in pinned if p.endswith(".py"))
        py_typed = [p for p in py_all if not p.startswith("experiments/")]

        failed = False

        t0 = time.perf_counter()
        rc_fmt, out_fmt = _run_tool([ruff_bin, "format", "--check", *py_typed], root)
        rc_lint, out_lint = _run_tool([ruff_bin, "check", *py_all], root)
        if replay_scripts:
            rc_replay, out_replay = _run_tool(
                [ruff_bin, "check", "--select", "E9,F63,F7", *replay_scripts], root
            )
            if rc_replay:
                rc_lint = rc_replay
                out_lint += out_replay
        dt = time.perf_counter() - t0
        if rc_fmt or rc_lint:
            failed = True
            print(f"✗ ruff ({dt:.2f}s)")
            if out_fmt.strip():
                print(out_fmt.rstrip())
                print("Fix: .venv/bin/ruff format <files>")
            if out_lint.strip():
                print(out_lint.rstrip())
        else:
            print(f"✓ ruff ({dt:.2f}s)")

        t0 = time.perf_counter()
        mypy_cmd = [mypy_bin, "--show-error-codes"]
        if full:
            mypy_cmd.extend(["--no-incremental", "--cache-dir=/dev/null"])
        mypy_cmd.extend(py_typed)
        rc_mypy, out_mypy = _run_tool(mypy_cmd, root)
        dt = time.perf_counter() - t0
        if rc_mypy:
            failed = True
            print(f"✗ mypy ({dt:.2f}s)")
            print(out_mypy.rstrip())
        else:
            print(f"✓ mypy ({dt:.2f}s)")

        t0 = time.perf_counter()
        hook_ok = os.access(root / ".githooks/pre-commit", os.X_OK)
        inv_issues = check_invariants(tree, hook_executable=hook_ok)
        dt = time.perf_counter() - t0
        if inv_issues:
            failed = True
            print(f"✗ invariants ({dt:.2f}s, {len(inv_issues)} issues)")
            for issue in inv_issues:
                print("  " + issue.render())
        else:
            print(f"✓ invariants ({dt:.2f}s)")

        t0 = time.perf_counter()
        test_env = dict(os.environ)
        test_env["CUDA_VISIBLE_DEVICES"] = ""
        test_env["PYTHONDONTWRITEBYTECODE"] = "1"
        marker = "not runtime" if full else "not numerical and not runtime"
        pytest_cmd = [
            py,
            "-m",
            "pytest",
            "-q",
            "--strict-config",
            "--strict-markers",
            "-W",
            "error",
            "-m",
            marker,
            "tests",
        ]
        rc_pt, out_pt = _run_tool(pytest_cmd, root, env=test_env)
        dt = time.perf_counter() - t0
        summary_line = next(
            (line.strip() for line in reversed(out_pt.splitlines()) if line.strip()), ""
        )
        if rc_pt:
            failed = True
            print(f"✗ pytest ({dt:.2f}s)")
            print(out_pt.rstrip())
        else:
            print(f"✓ pytest ({dt:.2f}s, {summary_line})")

        if runtime:
            t0 = time.perf_counter()
            rc_rt, out_rt = _run_tool(
                [
                    py,
                    "-m",
                    "pytest",
                    "-q",
                    "--strict-config",
                    "--strict-markers",
                    "-W",
                    "error",
                    "-m",
                    "runtime",
                    "tests",
                ],
                root,
                env=test_env,
            )
            dt = time.perf_counter() - t0
            rt_summary = next(
                (line.strip() for line in reversed(out_rt.splitlines()) if line.strip()), ""
            )
            if rc_rt:
                failed = True
                print(f"✗ runtime ({dt:.2f}s)")
                print(out_rt.rstrip())
            else:
                print(f"✓ runtime ({dt:.2f}s, {rt_summary})")

        total = time.perf_counter() - t_start
        if failed:
            print(f"FAIL ({total:.2f}s)")
            return 1
        if full:
            label = "PASS (runtime)" if runtime else "PASS"
            print(f"{label} ({total:.2f}s)")
        else:
            print(f"PARTIAL PASS ({total:.2f}s) — commit gate is ./check --full")
        return 0


@contextmanager
def _null_cm() -> Iterator[None]:
    yield


if __name__ == "__main__":
    raise SystemExit(main())
