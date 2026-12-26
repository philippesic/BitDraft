from pathlib import Path

from tools.boundaries import inspect_tree
from tools.contracts import Diagnostic
from tools.repo_files import inventory


def test_actual_tool_graph() -> None:
    files, _ = inventory(Path.cwd())
    assert inspect_tree(files) == []


def test_transitive_and_cycle() -> None:
    assert Diagnostic("ARCH_TRANSITIVE", "tools/a.py") in inspect_tree(
        {"tools/a.py": "import bridge\n", "bridge.py": "import tests\n"}
    )
    assert {d.code for d in inspect_tree({"a.py": "import b\n", "b.py": "import a\n"})} == {
        "ARCH_CYCLE"
    }


def test_import_default_and_class_effects() -> None:
    for text in [
        "from pathlib import Path\ndef f(x=Path('x').mkdir()):\n    pass\n",
        "from pathlib import Path\nclass A:\n    x = Path('x').mkdir()\n",
    ]:
        assert inspect_tree({"a.py": text}) == [Diagnostic("ARCH_IMPORT_EFFECT", "a.py")]
    assert Diagnostic("ARCH_IMPORT_EFFECT", "a.py") in inspect_tree(
        {"a.py": "import torch\nvalue=torch.tensor([1],device='cuda')\n"}
    )
    for text in [
        "import numpy as np\ndef f():\n    return np.random.rand(1)\n",
        "import torch\ndef f():\n    return torch.randn(1)\n",
    ]:
        assert inspect_tree({"a.py": text}) == [Diagnostic("SEEDED_RANDOM", "a.py")]


def test_alias_and_relative_imports() -> None:
    assert Diagnostic("ARCH_SYSPATH", "a.py") in inspect_tree(
        {"a.py": "import sys\nsys.path[:0] = ['external']\n"}
    )
    assert Diagnostic("ARCH_DYNAMIC", "a.py") in inspect_tree(
        {"a.py": "import importlib.util\nimportlib.util.spec_from_file_location('x', 'x.py')\n"}
    )
    assert (
        inspect_tree(
            {"bitdraft/clock.py": "import time\ndef now():\n    return time.monotonic_ns()\n"}
        )
        == []
    )
    assert Diagnostic("TIMING_OWNER", "a.py") in inspect_tree(
        {"a.py": "import time\ndef now():\n    return time.monotonic_ns()\n"}
    )
    assert inspect_tree(
        {"a.py": "import os as system\ndef f():\n    return system.getenv('X')\n"}
    ) == [Diagnostic("ENV_OWNER", "a.py")]
    assert Diagnostic("ARCH_CYCLE", "p/a.py") in inspect_tree(
        {"p/a.py": "from . import b\n", "p/b.py": "from . import a\n"}
    )


def test_reserved_writer_and_discovery() -> None:
    assert (
        inspect_tree({"bitdraft/checkpoints/store.py": "def f():\n    open('best.json', 'w')\n"})
        == []
    )
    assert inspect_tree({"model.py": "def f():\n    open('best.json', 'w')\n"}) == [
        Diagnostic("OWNER_PATH", "model.py")
    ]
    assert inspect_tree({"a.py": "def f(adapter):\n    return adapter.run()\n"}) == []


def test_late_alias_and_nested_discovery_ids() -> None:
    assert inspect_tree({"a.py": "env['X']\nfrom os import environ as env\n"}) == [
        Diagnostic("ENV_OWNER", "a.py")
    ]
    for text in [
        "if ready:\n    send(adapter_id)\n",
        "match dataset_id:\n    case _:\n        pass\n",
        "data = {'key': [workload_ｉd]}\n",
    ]:
        assert inspect_tree({"a.py": text}) == [Diagnostic("DISCOVERY_BRANCH", "a.py")]
        assert inspect_tree({"p/discovery.py": text}) == []
    assert inspect_tree({"a.py": "send(adapter_id)\nif ready:\n    pass\n"}) == []


def test_owner_rule_uses_module_not_filename_words() -> None:
    assert inspect_tree({"helper.py": "def f():\n    open('best_effort.log', 'w')\n"}) == []
    for text in [
        "import torch\ndef f(value, destination):\n    torch.save(value, destination)\n",
        "import os\ndef f(a,b):\n    os.replace(a,b)\n",
    ]:
        assert Diagnostic("OWNER_PATH", "bitdraft/model.py") in inspect_tree(
            {"bitdraft/model.py": text}
        )
    assert Diagnostic("ARCH_IMPORT_EFFECT", "a.py") in inspect_tree(
        {"a.py": "import shutil\nshutil.rmtree('scratch')\n"}
    )
