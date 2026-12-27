from pathlib import Path

import pytest

from bitdraft.data.protection import canonical_identity
from bitdraft.data.replay import capture, locate_streams
from bitdraft.data.streams import publish_shard, replay_spans, token_stream, verified_shard
from bitdraft.data.writer import load_bank
from bitdraft.io import Record, canonical_json, file_ref, write_json
from bitdraft.model.shortlist import label_frequencies
from bitdraft.train.dataset import TAP_SEMANTICS, TAPS, TrainingCorpus, Window, capture_supervision

TARGET = "a" * 64


def _metadata() -> Record:
    return {
        "input_tokens": list(range(21)),
        "prompt_tokens": 2,
        "logit_positions": list(range(1, 21)),
        "greedy_ids": list(range(2, 22)),
        "eog_ids": [99],
        "taps": list(TAPS),
        "feature_semantics": TAP_SEMANTICS,
    }


def _row(tmp_path: Path, name: str) -> Record:
    return {
        "id": name,
        "source": "test",
        "role": "train",
        "group": name + "-group",
        "ancestry": "verified",
        "metadata": file_ref(write_json(tmp_path / f"{name}.json", _metadata())),
        "files": [],
    }


def _component(tmp_path: Path, name: str, rows: list[Record], blocked: list[str]) -> Path:
    return write_json(
        tmp_path / f"{name}.json",
        {"schema": 1, "target_sha256": TARGET, "records": rows, "protected": blocked},
    )


@pytest.mark.parametrize("location", ["root", "sibling", "prompt", "duplicate", "dev-copy"])
@pytest.mark.parametrize("consumer", ["trainer", "shortlist"])
def test_corpus_protection(tmp_path: Path, location: str, consumer: str) -> None:
    first, second = _row(tmp_path, "a"), _row(tmp_path, "b")
    digest = canonical_identity({"tokens": [0, 1]})
    if location == "dev-copy":
        second["role"] = "dev"
    rows = [first, second] if location in ("duplicate", "dev-copy") else [first]
    path = _component(tmp_path, "corpus", rows, [digest] if location == "prompt" else [])
    if location in ("root", "sibling"):
        parts = [path]
        if location == "sibling":
            parts.append(_component(tmp_path, "other", [], ["a-group"]))
        path = write_json(
            tmp_path / "mixture.json",
            {
                "schema": "corpus-mixture-v1",
                "target_sha256": TARGET,
                "protected": ["a-group"] if location == "root" else [],
                "components": [{"kind": "corpus-v1", "source": file_ref(p)} for p in parts],
            },
        )
    with pytest.raises(ValueError, match="protected|duplicate|TRAIN records only"):
        if consumer == "trainer":
            TrainingCorpus(path, verify=True)
        else:
            label_frequencies(path)


def test_replay_offsets_and_chain_boundaries() -> None:
    meta = _metadata() | {
        "supervised_spans": [[0, 1], [3, 4]],
        "logit_positions": [0, 1, 3, 4],
        "greedy_ids": [1, 2, 4, 5],
    }
    with pytest.raises(ValueError, match="prompt|spans"):
        replay_spans(meta)
    with pytest.raises(ValueError, match="prompt|spans"):
        capture_supervision("bad", meta, min_labels=1)


def test_direct_capture_stops_on_disagreement(tmp_path: Path) -> None:
    meta = _metadata() | {"greedy_ids": [2, 42, *range(4, 22)]}
    assert capture_supervision("r", meta, min_labels=1)[0] == Window(1, (2, 42))
    row = _row(tmp_path, "r")
    row["metadata"] = file_ref(write_json(tmp_path / "direct.json", meta))
    corpus = _component(tmp_path, "corpus", [row], [])
    assert label_frequencies(corpus) == [(i, 1) for i in range(4, 22)]


def test_replay_rejects_repeated_prompt_and_reverse_alias(tmp_path: Path) -> None:
    records = []
    for k in ("a", "b"):
        stream = token_stream(
            k,
            (1, 2, 3),
            ((1, 2),),
            2,
            TARGET,
            None,
            {"route": "bank-writing-v1", "stop_type": "limit", "output_cap": 1},
        )
        records.append(_row(tmp_path, k) | {"stream": stream})
    bank = {
        "schema": "token-stream-bank-v1",
        "target_sha256": TARGET,
        "protected": [],
        "records": records,
    }
    path = write_json(tmp_path / "bank.json", bank)
    assert set(locate_streams((), ("a",), (path,))[0]) == {"a"}
    with pytest.raises(ValueError, match="duplicate"):
        locate_streams((), ("a", "b"), (path,))
    records[1]["stream"] = token_stream(
        "b",
        (4, 5, 6),
        ((1, 2),),
        2,
        TARGET,
        None,
        {"route": "bank-writing-v1", "stop_type": "limit", "output_cap": 1},
    )
    write_json(path, bank)
    assert len(locate_streams((), ("a", "b"), (path,))[0]) == 2
    records[0]["aliases"] = ["b"]
    write_json(path, bank)
    with pytest.raises(ValueError, match="duplicate"):
        locate_streams((), ("a", "b"), (path,))


def test_capture_honors_bound_bank_exclusions(tmp_path: Path) -> None:
    deny = write_json(
        tmp_path / "deny.json",
        {"schema": "bank-protection-v1", "identities": ["heldout24", "a-group"]},
    )
    spec_exclusions = write_json(tmp_path / "empty.json", {"identities": []})
    row = _row(tmp_path, "a") | {
        "source_key": "source-a",
        "protection": file_ref(deny),
        "input_tokens": 2,
        "output_cap": 32,
        "token_sha256": "b" * 64,
    }
    bank = tmp_path / "bank.jsonl"
    bank.write_bytes(canonical_json(row))
    spec = write_json(
        tmp_path / "spec.json",
        {
            "schema": "native-hard-capture-v1",
            "target": file_ref(bank),
            "binary": file_ref(bank),
            "tokenizer": file_ref(bank),
            "bank": file_ref(bank),
            "ids": ["a"],
            "context": 1024,
            "feature_dtype": "float16",
            "window_policy": "full15",
            "capture_limit_bytes": 1,
            "exclusions": file_ref(spec_exclusions),
        },
    )
    with pytest.raises(ValueError, match="protected|protection"):
        capture(spec, tmp_path / "out")


def test_shard_receipt_requires_content_pin(tmp_path: Path) -> None:
    shard = tmp_path / "streams-00000.json"
    absolute = publish_shard(shard, b'{"records":[1]}', "binding")
    assert verified_shard(shard, "binding") == absolute
    write_json(shard.with_suffix(".receipt"), {"binding": "binding", "shard": absolute})
    assert verified_shard(shard, "binding") == absolute
    shard.write_bytes(b'{"records":[2]}')
    with pytest.raises(ValueError):
        verified_shard(shard, "binding")
    write_json(shard.with_suffix(".receipt"), {"binding": "binding", "shard": {"path": str(shard)}})
    with pytest.raises(ValueError):
        verified_shard(shard, "binding")


def test_train_bank_duplicate_tokenization(tmp_path: Path) -> None:
    rows = [
        _row(tmp_path, name) | {"source_key": name, "token_sha256": "c" * 64} for name in ("a", "b")
    ]
    bank = tmp_path / "bank.jsonl"
    bank.write_bytes(b"".join(canonical_json(r) for r in rows))
    with pytest.raises(ValueError, match="duplicate TRAIN prompt"):
        load_bank(bank, "train", 0)


def test_dev_bank_relocated_protection_must_match_digest(tmp_path: Path) -> None:
    exclusions = write_json(
        tmp_path / "bound.json",
        {
            "schema": "bank-protection-v1",
            "identities": ["heldout24", "a", "a-group", "source-a", "d" * 64],
        },
    )
    bank = tmp_path / "dev.jsonl"
    bank.write_bytes(
        canonical_json(
            _row(tmp_path, "a")
            | {
                "role": "dev",
                "source_key": "source-a",
                "token_sha256": "d" * 64,
                "protection": file_ref(exclusions) | {"path": "original.json"},
            }
        )
    )
    assert len(load_bank(bank, "dev", 0, exclusions=exclusions)[0]) == 1
    write_json(exclusions, {"schema": "bank-protection-v1", "identities": ["heldout24"]})
    with pytest.raises(ValueError):
        load_bank(bank, "dev", 0, exclusions=exclusions)
