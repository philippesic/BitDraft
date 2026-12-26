from collections import Counter
from pathlib import Path

import pytest

SCREEN = Counter(
    {
        ("code", 0): 9,
        ("code", 1): 3,
        ("code", 2): 3,
        ("conversation", 1): 8,
        ("conversation", 2): 2,
        ("documents", 0): 6,
        ("documents", 2): 3,
        ("documents", 3): 3,
        ("reasoning", 0): 10,
        ("structured", 1): 7,
        ("structured", 2): 1,
        ("writing", 0): 5,
    }
)


def comparison_spec(tmp_path: Path, role: str, tier: str) -> Path:
    from benchmarks.native import file_reference
    from bitdraft.records import canonical

    files = {}
    for name in ("server", "library.so", "target.gguf", "drafter.gguf", "build.json"):
        path = tmp_path / name
        path.write_bytes(name.encode())
        files[name] = file_reference(path)
    tasks = []
    for (category, band), count in SCREEN.items():
        for index in range(count):
            tasks.append(
                {
                    "id": f"{category}-{band}-{index}",
                    "group": f"{category}-{band}-{index}",
                    "role": role,
                    "category": category,
                    "messages": [{"role": "user", "content": "x"}],
                    "output_cap": 128,
                    "ancestry": {"input_tokens": (100, 1000, 4000, 10000)[band]},
                }
            )
    workload = tmp_path / "workload.json"
    workload.write_bytes(canonical({"schema": 1, "tasks": tasks}))
    spec = tmp_path / f"{role}-{tier}.json"
    spec.write_bytes(
        canonical(
            {
                "schema": "native-comparison-v1",
                "source": files["build.json"],
                "binary": files["server"],
                "libraries": [files["library.so"]],
                "target": files["target.gguf"],
                "arms": [
                    {"name": "target", "drafter": None},
                    {"name": "baseline", "drafter": files["drafter.gguf"]},
                ],
                "workload": file_reference(workload),
                "repeats": 1,
                "warmups": 1,
                "context": 32768,
                "depth": 3,
                "role": role,
                "tier": tier,
            }
        )
    )
    return spec


def test_train_role_is_opt_in_for_fresh_screen_shaped_comparisons(tmp_path: Path) -> None:
    from benchmarks.comparison import Comparison

    assert Comparison.load(comparison_spec(tmp_path, "dev", "screen")).role == "dev"
    assert Comparison.load(comparison_spec(tmp_path, "train", "screen")).role == "train"
    with pytest.raises(ValueError, match="TRAIN"):
        Comparison.load(comparison_spec(tmp_path, "train", "comparison"))
    with pytest.raises(ValueError, match="role"):
        Comparison.load(comparison_spec(tmp_path, "heldout", "screen"))
