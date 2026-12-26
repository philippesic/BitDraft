import hashlib
from pathlib import Path

import pytest

from bitdraft.contracts import Record
from bitdraft.data import Artifact
from bitdraft.numerical.labels import label_frequencies
from bitdraft.records import canonical, reference


def authenticated(path: Path) -> Artifact:
    return Artifact(path, hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_size)


def write(path: Path, value: object) -> Artifact:
    path.write_bytes(canonical(value))
    return authenticated(path)


def request(prompt: list[int], answer: list[int]) -> Record:
    tokens = prompt + answer
    return {
        "input_tokens": tokens,
        "prompt_tokens": len(prompt),
        "logit_positions": list(range(len(prompt) - 1, len(tokens) - 1)),
        "greedy_ids": answer,
        "eog_ids": [9],
        "window_policy": "up-to-15",
    }


def mixture(root: Path, rows: list[tuple[str, str, str, Record]], role: str = "train") -> Artifact:
    records = []
    for identity, group, topic, metadata in rows:
        records.append(
            {
                "id": identity,
                "group": group,
                "topic": topic,
                "role": role,
                "metadata": reference(write(root / f"{identity}.json", metadata)),
                "files": [],
            }
        )
    corpus = write(root / "corpus.json", {"target_sha256": "t", "records": records})
    return write(
        root / "mixture.json",
        {
            "schema": "corpus-mixture-v1",
            "target_sha256": "t",
            "components": [{"kind": "corpus-v1", "source": reference(corpus)}],
        },
    )


def test_label_frequencies_count_overlapping_windows_once_and_refuse_dev(tmp_path: Path) -> None:
    data = [("x", "g", "code", request([1, 2], [6, 7, 6, 9]))]
    frequencies = label_frequencies(mixture(tmp_path, data))
    assert frequencies.labels == 4
    assert frequencies.ranked == (6, 7, 9)
    assert frequencies.counts == (2, 1, 1)
    assert frequencies.coverage(1) == 0.5
    with pytest.raises(ValueError, match="TRAIN"):
        label_frequencies(mixture(tmp_path, data, "dev"))
