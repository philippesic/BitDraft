from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bitdraft.data import isolation
from bitdraft.data.bank import select_retrain
from bitdraft.data.isolation import identity_hits
from bitdraft.data.protection import bind_bank_role, canonical_identity
from bitdraft.data.replay import capture, locate_streams, replay_tokens
from bitdraft.data.screen import ScreenGuard
from bitdraft.data.sources import ADAPTERS, TRAINING_FILES
from bitdraft.data.streams import (
    publish_shard,
    replay_spans,
    shard_binding,
    token_stream,
    verified_shard,
)
from bitdraft.data.tokenizer import Tokenizer, json_rows
from bitdraft.data.writer import (
    Item,
    load_bank,
    provenance,
    screen_row,
    stream_aliases,
    stream_row,
    write_bank,
)
from bitdraft.eval.compare import Comparison, FilePin, run_comparison
from bitdraft.io import (
    Record,
    canonical_json,
    file_ref,
    read_json,
    record,
    sequence,
    sha256_file,
    write_json,
)
from bitdraft.model.shortlist import label_frequencies
from bitdraft.train.dataset import (
    TAP_SEMANTICS,
    TAPS,
    TrainingCorpus,
    Window,
    capture_supervision,
    check_train_record,
)
from bitdraft.train.diagnostics import _load_dev_spec
from bitdraft.train.fusing import fuse_corpus
from tests.test_isolation import bank_row, v2_fixture
from tests.test_isolation import task as isolation_task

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


HELDOUT_ALIASES = (
    "heldout24",
    "HeldOut24",
    "heldout-24",
    "org/ＨＥＬＤ＿ＯＵＴ－２４/view",
    "a/H_e.l-d/oUt:2 4/x",
    "withheldout24h",
    "Held_Out_24",
    "heldout 24",
    "repository:org/HELD.OUT.２４-case",
    "prefix-heldout24-alias",
    "repository:org/HeldOut24_case",
    "\uff48\uff45\uff4c\uff44\uff4f\uff55\uff54\uff12\uff14",
)


def _bank_row(
    tmp_path: Path,
    tok: Tokenizer,
    *,
    name: str = "train-0",
    role: str = "train",
    content: str = "Explain sorting stability.",
    extra: Record | None = None,
) -> Record:
    repo, lic, rev, _adapter = ADAPTERS["wildchat"]
    approved_sha = next(iter(TRAINING_FILES["wildchat"]))
    msgs: list[Record] = [{"role": "user", "content": content}]
    rendered = tok.render(msgs, [], thinking=False)
    toks = tok.tokenize(rendered)
    row: Record = {
        "id": name,
        "group": f"grp-{name}",
        "source": "wildchat",
        "source_key": f"sk-{name}",
        "source_sha256": approved_sha,
        "source_license": lic,
        "repository": repo,
        "license": lic,
        "revision": rev,
        "category": "general",
        "subtype": "conversation",
        "convention": "native",
        "role": role,
        "ancestry": "verified",
        "split": f"sp-{name}",
        "aliases": [f"al-{name}"],
        "messages": msgs,
        "tools": [],
        "thinking": False,
        "sampling": None,
        "output_cap": 16,
        "input_tokens": len(toks),
        "token_sha256": canonical_identity({"tokens": list(toks)}),
        "template_sha256": tok.template_sha256,
    }
    return row | (extra or {})


def _compare_spec(
    tmp_path: Path,
    fake_llama_server: Path,
    tasks: list[Record],
    *,
    role: str = "dev",
    tier: str = "screen",
) -> Path:
    lib = tmp_path / "libggml.so"
    lib.write_bytes(b"fake-lib")
    source = write_json(
        tmp_path / "runtime-build.json",
        {
            "verification_trace": False,
            "artifacts": [
                FilePin.capture(fake_llama_server).to_record(),
                FilePin.capture(lib).to_record(),
            ],
        },
    )
    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target")
    drafter = tmp_path / "cand.gguf"
    drafter.write_bytes(b"fake-drafter")
    workload = write_json(tmp_path / "workload.json", {"schema": 1, "tasks": tasks})
    return write_json(
        tmp_path / "compare.json",
        {
            "schema": "native-comparison-v1",
            "source": FilePin.capture(source).to_record(),
            "binary": FilePin.capture(fake_llama_server).to_record(),
            "libraries": [FilePin.capture(lib).to_record()],
            "target": FilePin.capture(target).to_record(),
            "arms": [
                {"name": "target", "drafter": None},
                {"name": "cand", "drafter": FilePin.capture(drafter).to_record()},
            ],
            "workload": FilePin.capture(workload).to_record(),
            "repeats": 1,
            "warmups": 0,
            "context": 1024,
            "depth": 3,
            "role": role,
            "tier": tier,
        },
    )


@pytest.mark.parametrize("alias", HELDOUT_ALIASES)
def test_heldout24_aliases_rejected_by_isolation_and_protection(alias: str) -> None:
    row: Record = {
        "id": "r1",
        "group": "g1",
        "source": "wildchat",
        "source_key": "k1",
        "role": "train",
        "aliases": [alias],
        "messages": [{"role": "user", "content": "Solve a math problem."}],
        "token_sha256": "b" * 64,
    }
    assert identity_hits(row, {"heldout24"}, set()) == {"protected-ids": {"identity"}}
    with pytest.raises(ValueError, match="protected"):
        bind_bank_role(row, {})
    with pytest.raises(ValueError, match="protected"):
        check_train_record(row | {"ancestry": "verified"})


@pytest.mark.parametrize(
    "extra",
    [
        {"source_row": {"repository_aliases": ["repo/HeldOut24"]}},
        {"document_id": "docs/HeldOut24/2"},
        {"tools": [{"function": {"name": "Held_Out-24"}}]},
        {"messages": [{"role": "user", "content": "Example", "message_id": "HeldOut24.5"}]},
        {"ancestry": {"conversation_tree_id": "HeldOut24.3"}},
    ],
)
def test_nested_family_identity_blocks_bank_and_isolation(extra: Record) -> None:
    row: Record = (
        dict(
            id="example",
            messages=[dict(role="user", content="Explain a stable sort.")],
            group="sample",
            source="wildchat",
            source_key="w",
            role="train",
            token_sha256="a" * 64,
        )
        | extra
    )
    assert identity_hits(row, set(), set()) == {"protected-ids": {"identity"}}
    with pytest.raises(ValueError, match="protected"):
        bind_bank_role(row, {})


@pytest.mark.parametrize("field", ["id", "group", "source_key", "split", "aliases", "source"])
@pytest.mark.parametrize("alias", HELDOUT_ALIASES)
def test_dataset_shortlist_diagnostics_and_fusing_reject_heldout_aliases(
    tmp_path: Path, field: str, alias: str
) -> None:
    meta_path = write_json(tmp_path / "meta.json", _metadata())
    patch: Record = {field: [alias]} if field == "aliases" else {field: alias}
    train_row: Record = {
        "id": "r1",
        "source": "wildchat",
        "role": "train",
        "group": "g1",
        "source_key": "sk1",
        "split": "sp1",
        "ancestry": "verified",
        "aliases": ["clean-alias"],
        "metadata": file_ref(meta_path),
        "files": [],
    } | patch
    corpus = _component(tmp_path, "train-corpus", [train_row], ["heldout24"])
    for calibration_only in (False, True):
        with pytest.raises(ValueError, match="protected"):
            TrainingCorpus(corpus, verify=True, calibration_only=calibration_only)
    with pytest.raises(ValueError, match="protected|heldout24"):
        label_frequencies(corpus)
    with pytest.raises(ValueError, match="protected"):
        _load_dev_spec(_component(tmp_path, "dev-corpus", [train_row | {"role": "dev"}], []))
    fake_baseline = tmp_path / "baseline.gguf"
    fake_baseline.write_bytes(b"unused")
    with pytest.raises(ValueError, match="protected"):
        fuse_corpus(corpus, fake_baseline, tmp_path / "fused", device="cpu")


def test_screen_guard_rejects_forged_heldout_alias_while_preserving_ledger_hash(
    tmp_path: Path, fake_tokenizer: Path
) -> None:
    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target")
    target_sha = sha256_file(target)
    protected = {"heldout24", "dev-other"}
    protection_hash = canonical_identity(sorted(protected))
    with Tokenizer(fake_tokenizer, target, tmp_path / "tok.log") as tok:
        clean = screen_row(
            _bank_row(
                tmp_path,
                tok,
                name="train-clean",
                content="Explain why heldout24 stays separate from dev.",
            ),
            target_sha,
            protection_hash,
            "fit",
        )
        tainted = screen_row(
            _bank_row(
                tmp_path,
                tok,
                name="train-tainted",
                extra={"aliases": ["prefix-HeldOut24-alias"]},
            ),
            target_sha,
            protection_hash,
            "fit",
        )
    guard = ScreenGuard(protected, "fit")
    clean_view = clean | {"aliases": stream_aliases(clean), "topic": clean["category"]}
    tainted_view = tainted | {"aliases": stream_aliases(tainted), "topic": tainted["category"]}
    guard.check(
        clean_view,
        str(clean["token_sha256"]),
        target_sha,
        {"screen_sha256": canonical_identity(clean["screen"])},
    )
    with pytest.raises(ValueError, match="protected|screening"):
        ScreenGuard(protected, "fit").check(
            tainted_view,
            str(tainted["token_sha256"]),
            target_sha,
            {"screen_sha256": canonical_identity(tainted["screen"])},
        )


def test_select_retrain_rejects_heldout_aliases_and_keeps_free_text(
    tmp_path: Path, fake_tokenizer: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target")
    rows_data = [
        {
            "conversation_hash": f"clean-key-{i}",
            "language": "English",
            "toxic": False,
            "redacted": False,
            "conversation": [
                {
                    "role": "user",
                    "content": f"How does heldout24 isolation work in study number {i}?",
                    "toxic": False,
                    "redacted": False,
                },
                {"role": "assistant", "content": "Sure.", "toxic": False, "redacted": False},
            ],
        }
        for i in range(16)
    ]
    for idx, alias in enumerate(HELDOUT_ALIASES):
        rows_data.append(
            {
                "conversation_hash": alias,
                "language": "English",
                "toxic": False,
                "redacted": False,
                "conversation": [
                    {
                        "role": "user",
                        "content": f"Independent clean prompt text for tainted key {idx}.",
                        "toxic": False,
                        "redacted": False,
                    },
                    {"role": "assistant", "content": "Ok.", "toxic": False, "redacted": False},
                ],
            }
        )
    parquet_path = tmp_path / "wildchat-test.parquet"
    pq.write_table(
        pa.table(
            {
                "conversation_hash": [r["conversation_hash"] for r in rows_data],
                "language": [r["language"] for r in rows_data],
                "toxic": [r["toxic"] for r in rows_data],
                "redacted": [r["redacted"] for r in rows_data],
                "conversation": [r["conversation"] for r in rows_data],
            }
        ),
        parquet_path,
    )
    repo, lic, rev, _adapter = ADAPTERS["wildchat"]
    monkeypatch.setitem(TRAINING_FILES["wildchat"], sha256_file(parquet_path), parquet_path.name)
    exclusions = write_json(
        tmp_path / "exclusions.json", {"identities": ["heldout24", "unrelated-id"]}
    )
    gate = tmp_path / "gate.jsonl"
    gate.write_bytes(canonical_json({"text": "Unrelated gate confirmation question."}))
    spec = write_json(
        tmp_path / "select.json",
        {
            "schema": "retrain-bank-v1",
            "target": file_ref(target, tmp_path),
            "tokenizer": file_ref(fake_tokenizer, tmp_path),
            "seed": 8101,
            "sources": [
                {
                    "kind": "wildchat",
                    "artifact": file_ref(parquet_path, tmp_path),
                    "repository": repo,
                    "revision": rev,
                    "license": lic,
                    "limit": len(rows_data),
                }
            ],
            "exclusions": [file_ref(exclusions, tmp_path)],
            "gate": [file_ref(gate, tmp_path)],
            "dev_permille": 250,
            "quotas": {"conversation/*": 3},
            "dev_quotas": {"conversation/*": 1},
            "thinking": {"conversation": 0.0},
            "sampled": {"share": 0.0, "temperature": 0.7, "top_p": 0.9},
            "output_caps": {"default": 32},
            "conventions": ["native"],
            "maximum_input_tokens": 2048,
        },
    )
    out = tmp_path / "selected"
    result = select_retrain(spec, out)
    rejected = result["rejected"]
    assert isinstance(rejected, dict)
    assert rejected.get("protected") == len(HELDOUT_ALIASES)
    selected_rows = list(json_rows(out / "bank.jsonl"))
    assert len(selected_rows) == 4
    assert all(
        "heldout24" not in str(r["source_key"]).lower()
        and "heldout24" not in str(r["group"]).lower()
        and "heldout24" in str(sequence(r["messages"])[0])
        for r in selected_rows
    )


@pytest.mark.parametrize("alias", HELDOUT_ALIASES)
def test_write_bank_and_capture_reject_heldout_aliases(
    tmp_path: Path,
    fake_llama_server: Path,
    fake_tokenizer: Path,
    fake_capture: Path,
    fake_nvidia_smi: Path,
    alias: str,
) -> None:
    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target")
    protection = write_json(
        tmp_path / "protection.json",
        {"schema": "bank-protection-v1", "identities": ["heldout24"]},
    )
    with Tokenizer(fake_tokenizer, target, tmp_path / "tok.log") as tok:
        tainted_train = _bank_row(
            tmp_path,
            tok,
            name="train-0",
            extra={"aliases": [alias], "protection": file_ref(protection, tmp_path)},
        )
        tainted_dev = _bank_row(
            tmp_path,
            tok,
            name="dev-0",
            role="dev",
            extra={"source_key": alias, "protection": file_ref(protection, tmp_path)},
        )
    train_bank = tmp_path / "train-bank.jsonl"
    train_bank.write_bytes(canonical_json(tainted_train))
    write_spec = write_json(
        tmp_path / "write-spec.json",
        {
            "schema": "bank-writing-v1",
            "binary": file_ref(fake_llama_server, tmp_path),
            "tokenizer": file_ref(fake_tokenizer, tmp_path),
            "target": file_ref(target, tmp_path),
            "bank": file_ref(train_bank, tmp_path),
            "eog_ids": [99],
            "role": "train",
            "first": 0,
            "count": 1,
            "seed": 8101,
            "concurrency": 1,
            "slot_context": 1024,
            "shard_records": 1,
            "context_checkpoints": False,
        },
    )
    with pytest.raises(ValueError, match="protected"):
        write_bank(write_spec, tmp_path / "written")

    dev_bank = tmp_path / "dev-bank.jsonl"
    dev_bank.write_bytes(canonical_json(tainted_dev))
    capture_spec = write_json(
        tmp_path / "capture-spec.json",
        {
            "schema": "native-hard-capture-v1",
            "binary": file_ref(fake_capture, tmp_path),
            "tokenizer": file_ref(fake_tokenizer, tmp_path),
            "target": file_ref(target, tmp_path),
            "bank": file_ref(dev_bank, tmp_path),
            "exclusions": file_ref(protection, tmp_path),
            "role": "dev",
            "ids": ["dev-0"],
            "feature_dtype": "float16",
            "context": 1024,
            "window_policy": "full15",
            "capture_limit_bytes": 64 * 1024 * 1024,
        },
    )
    with pytest.raises(ValueError, match="protected"):
        capture(capture_spec, tmp_path / "cap-out")


def test_write_bank_accepts_free_text_mentioning_heldout24(
    tmp_path: Path,
    fake_llama_server: Path,
    fake_tokenizer: Path,
    fake_nvidia_smi: Path,
) -> None:
    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target")
    protection = write_json(
        tmp_path / "protection.json",
        {"schema": "bank-protection-v1", "identities": ["heldout24"]},
    )
    with Tokenizer(fake_tokenizer, target, tmp_path / "tok.log") as tok:
        clean_row = _bank_row(
            tmp_path,
            tok,
            name="train-0",
            content="Compare heldout24 evaluation hygiene with standard dev splits.",
            extra={"protection": file_ref(protection, tmp_path)},
        )
    bank = tmp_path / "bank.jsonl"
    bank.write_bytes(canonical_json(clean_row))
    spec = write_json(
        tmp_path / "write-spec.json",
        {
            "schema": "bank-writing-v1",
            "binary": file_ref(fake_llama_server, tmp_path),
            "tokenizer": file_ref(fake_tokenizer, tmp_path),
            "target": file_ref(target, tmp_path),
            "bank": file_ref(bank, tmp_path),
            "eog_ids": [99],
            "role": "train",
            "first": 0,
            "count": 1,
            "seed": 8101,
            "concurrency": 1,
            "slot_context": 1024,
            "shard_records": 1,
            "context_checkpoints": False,
        },
    )
    result = write_bank(spec, tmp_path / "written-clean")
    assert result["status"] == "complete" and sequence(result["row_ids"]) == ["train-0"]


def test_capture_dev_preserves_role_distinction_and_accepts_free_text(
    tmp_path: Path,
    fake_tokenizer: Path,
    fake_capture: Path,
) -> None:
    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target")
    with Tokenizer(fake_tokenizer, target, tmp_path / "tok.log") as tok:
        dev_row = _bank_row(
            tmp_path,
            tok,
            name="dev-0",
            role="dev",
            content="Explain how heldout24 differs from dev evaluation.",
        )
    dev_identities = sorted(
        {
            "heldout24",
            str(dev_row["id"]),
            str(dev_row["group"]),
            str(dev_row["source_key"]),
            str(dev_row["split"]),
            str(dev_row["token_sha256"]),
            canonical_identity(dev_row["messages"]),
            *(str(v) for v in sequence(dev_row["aliases"])),
        }
    )
    protection = write_json(
        tmp_path / "protection.json",
        {"schema": "bank-protection-v1", "identities": dev_identities},
    )
    dev_bank = tmp_path / "dev-bank.jsonl"
    dev_bank.write_bytes(canonical_json(dev_row | {"protection": file_ref(protection, tmp_path)}))
    capture_spec = write_json(
        tmp_path / "capture-dev.json",
        {
            "schema": "native-hard-capture-v1",
            "binary": file_ref(fake_capture, tmp_path),
            "tokenizer": file_ref(fake_tokenizer, tmp_path),
            "target": file_ref(target, tmp_path),
            "bank": file_ref(dev_bank, tmp_path),
            "exclusions": file_ref(protection, tmp_path),
            "role": "dev",
            "ids": ["dev-0"],
            "feature_dtype": "float16",
            "context": 1024,
            "window_policy": "full15",
            "capture_limit_bytes": 64 * 1024 * 1024,
        },
    )
    captured = capture(capture_spec, tmp_path / "cap-dev")
    assert captured["status"] == "complete" and captured["role"] == "dev"


def test_mixture_and_corpus_replay_reject_embedded_heldout_aliases(
    tmp_path: Path, fake_capture: Path
) -> None:
    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target")
    target_sha = sha256_file(target)
    meta = write_json(tmp_path / "meta.json", _metadata() | {"target_sha256": target_sha})
    tainted: Record = {
        "id": "r1",
        "source": "wildchat",
        "role": "train",
        "group": "prefix-HeldOut24-grp",
        "ancestry": "verified",
        "aliases": ["clean-alias"],
        "metadata": file_ref(meta, tmp_path),
        "files": [],
    }
    comp = write_json(
        tmp_path / "comp.json",
        {
            "schema": 1,
            "target_sha256": target_sha,
            "protected": ["heldout24"],
            "records": [tainted],
        },
    )
    mixture = write_json(
        tmp_path / "mixture.json",
        {
            "schema": "corpus-mixture-v1",
            "target_sha256": target_sha,
            "protected": ["heldout24"],
            "components": [{"kind": "corpus-v1", "source": file_ref(comp, tmp_path)}],
        },
    )
    with pytest.raises(ValueError, match="protected"):
        TrainingCorpus(mixture, verify=True)
    with pytest.raises(ValueError, match="protected|heldout24"):
        label_frequencies(mixture)
    replay_spec = write_json(
        tmp_path / "replay-corpus.json",
        {
            "schema": "token-replay-v1",
            "binary": file_ref(fake_capture, tmp_path),
            "target": file_ref(target, tmp_path),
            "corpora": [file_ref(comp, tmp_path)],
            "ids": ["r1"],
            "feature_dtype": "float16",
            "context": 1024,
            "chunk": 32,
            "capture_limit_bytes": 64 * 1024 * 1024,
        },
    )
    with pytest.raises(ValueError, match="protected|TRAIN records only"):
        replay_tokens(replay_spec, tmp_path / "replay-corpus-out")


@pytest.mark.parametrize("alias", HELDOUT_ALIASES)
@pytest.mark.parametrize("where", ["aliases", "group", "source_row"])
def test_replay_tokens_rejects_heldout_aliases(
    tmp_path: Path, fake_capture: Path, alias: str, where: str
) -> None:
    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target")
    target_sha = sha256_file(target)
    tokens = (10, 11, 12, 13)
    source_row: Record = {
        "input_tokens": 2,
        "token_sha256": canonical_identity({"tokens": list(tokens[:2])}),
        "template_sha256": "e" * 64,
        "thinking": False,
    }
    row: Record = {
        "id": "r1",
        "source": "wildchat",
        "role": "train",
        "group": "g1",
        "ancestry": "verified",
        "aliases": ["clean-alias"],
    }
    if where == "aliases":
        row["aliases"] = [alias]
    elif where == "group":
        row["group"] = alias
    else:
        source_row["source_key"] = alias
    stream = token_stream(
        "r1",
        tokens,
        ((1, 3),),
        2,
        target_sha,
        source_row,
        {"route": "bank-writing-v1", "stop_type": "limit", "output_cap": 2},
    )
    shard = write_json(
        tmp_path / "streams-00000.json",
        {
            "schema": "token-stream-bank-v1",
            "target_sha256": target_sha,
            "protected": ["heldout24"],
            "records": [row | {"source_row": source_row, "stream": stream}],
        },
    )
    replay_spec = write_json(
        tmp_path / "replay-spec.json",
        {
            "schema": "token-replay-v1",
            "binary": file_ref(fake_capture, tmp_path),
            "target": file_ref(target, tmp_path),
            "streams": [file_ref(shard, tmp_path)],
            "ids": ["r1"],
            "feature_dtype": "float16",
            "context": 1024,
            "chunk": 32,
            "capture_limit_bytes": 64 * 1024 * 1024,
        },
    )
    with pytest.raises(ValueError, match="protected|TRAIN records only"):
        replay_tokens(replay_spec, tmp_path / "replay-out")


@pytest.mark.parametrize("role", ["dev", "train", "confirmation"])
@pytest.mark.parametrize("where", ["id", "group", "source_key", "aliases", "source"])
@pytest.mark.parametrize("alias", HELDOUT_ALIASES)
def test_compare_rejects_heldout_aliases_and_keeps_free_text(
    tmp_path: Path, fake_llama_server: Path, role: str, where: str, alias: str
) -> None:
    task: Record = {
        "id": "task-0",
        "group": "grp-0",
        "role": role,
        "category": "code",
        "ancestry": {"source": "speed", "source_key": "sk-0", "aliases": ["al-0"]},
        "messages": [{"role": "user", "content": "Solve task 0."}],
        "output_cap": 8,
    }
    if where == "id":
        if not alias.replace("-", "").replace("_", "").isalnum():
            alias = "prefix-HeldOut24-id"
        task["id"] = alias
    elif where == "group":
        task["group"] = alias
    elif where == "source_key":
        task["ancestry"] = {"source": "speed", "source_key": alias, "aliases": ["al-0"]}
    elif where == "aliases":
        task["ancestry"] = {"source": "speed", "source_key": "sk-0", "aliases": [alias]}
    else:
        task["ancestry"] = {"source": alias, "source_key": "sk-0", "aliases": ["al-0"]}
    tier = "screen" if role in {"dev", "train"} else "comparison"
    spec = _compare_spec(tmp_path, fake_llama_server, [task], role=role, tier=tier)
    with pytest.raises(ValueError, match="protected heldout"):
        run_comparison(spec, tmp_path / "cmp-out")


@pytest.mark.parametrize("role", ["dev", "confirmation"])
def test_compare_accepts_free_text_mentioning_heldout24(
    tmp_path: Path, fake_llama_server: Path, role: str
) -> None:
    task: Record = {
        "id": "task-0",
        "group": "grp-0",
        "role": role,
        "category": "code",
        "ancestry": {"source": "speed", "source_key": "sk-0", "aliases": ["al-0"]},
        "messages": [
            {"role": "user", "content": "Explain why heldout24 must never enter training."}
        ],
        "output_cap": 8,
    }
    tier = "screen" if role == "dev" else "comparison"
    spec = _compare_spec(tmp_path, fake_llama_server, [task], role=role, tier=tier)
    loaded = Comparison.load(spec)
    assert len(loaded.tasks) == 1 and loaded.role == role


@pytest.mark.parametrize("field", ["project", "question_id", "src_id"])
def test_dev_import_source_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_llama_server: Path, field: str
) -> None:
    row = isolation_task() | dict(role="dev", category="code", output_cap=8)
    fields = row if field == "project" else record(row["ancestry"])
    fields[field] = "org/Held_Out-24"
    spec, *_ = v2_fixture(tmp_path, monkeypatch, extra_workloads_rows=[row], forge_link=False)
    assert isolation.audit(spec, tmp_path / "report")["hard"] == 1
    with pytest.raises(ValueError, match="protected heldout"):
        Comparison.load(_compare_spec(tmp_path, fake_llama_server, [row]))


@pytest.mark.parametrize("case", ["fit", "calibration", "marked", "drift", "shard-only"])
def test_v2_writer_and_capture_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    marker = "org/Held_Out-24"
    target = isolation.TARGET
    protected = ["heldout24"]
    purpose = "calibration" if case == "calibration" else "fit"
    bank = screen_row(
        bank_row(
            thinking=False,
            template_sha256="e" * 64,
            token_sha256=canonical_identity({"tokens": [0, 0]}),
        ),
        target,
        canonical_identity(protected),
        purpose,
    )
    fields = provenance(bank)
    if case in {"marked", "drift"}:
        fields["repository"] = marker if case == "marked" else "different"
        record(bank["screen"])["provenance_sha256"] = canonical_identity(fields)
    if case == "shard-only":
        fields["repository"] = marker
    row = stream_row(
        Item(bank, (0, 0), 19, 0.0, 1.0, 42),
        dict(tokens=[0] * 19, stop_type="limit"),
        frozenset({99}),
        target,
    )
    spec, *_ = v2_fixture(tmp_path, monkeypatch, bank=bank, forge_link=False)
    write_json(tmp_path / "specification.json", {})
    shard = tmp_path / "shards/stream.json"
    payload = dict(
        schema="token-stream-bank-v1",
        records=[row],
        protected=protected,
        skipped=[],
        target_sha256=target,
        provenance={"example": fields},
    )
    publish_shard(shard, canonical_json(payload), shard_binding({}, ["example"]))
    write_json(spec, read_json(spec) | dict(streams=[file_ref(shard)]))
    if case in {"marked", "drift", "shard-only"}:
        error = "protected writer provenance" if case == "shard-only" else "invalid screening bank"
        with pytest.raises(ValueError, match=error):
            isolation.audit(spec, tmp_path / "report")
        if case != "drift":
            with pytest.raises(ValueError, match="protected writer provenance"):
                locate_streams((), ("example",), (shard,))
        return
    audit = isolation.audit(spec, tmp_path / "report")
    assert audit["groups"] == 0
    review = write_json(
        tmp_path / "review.json",
        dict(
            reviewer="test",
            semantic_review="clear",
            false_positives={},
            report_sha256=audit["report"],
            gate_links_review="clear",
            gate_links_sha256=audit["gate_links"],
        ),
    )
    assert isolation.audit(spec, tmp_path / "approved", review, True)["status"] == "active"
    stream = locate_streams((), ("example",), (shard,))[0]["example"]
    assert stream.source is not None
    meta = _metadata() | dict(
        input_tokens=list(stream.tokens),
        greedy_ids=[0] * 20,
        target_sha256=target,
        screen_sha256=stream.source["screen_sha256"],
    )
    meta.update(
        raw_capture=file_ref(write_json(tmp_path / "raw.json", meta)),
        token_replay=dict(
            source_metadata=file_ref(shard), tokens_sha256=record(row["stream"])["tokens_sha256"]
        ),
    )
    entry = {k: v for k, v in row.items() if k not in {"source_row", "stream"}}
    entry["metadata"] = file_ref(write_json(tmp_path / "capture/meta.json", meta), tmp_path)
    corpus = tmp_path / "corpus.json"
    source = tmp_path / "capture/source.json"
    original = stream.source

    def save(repo: str) -> None:
        write_json(source, original | dict(repository=repo, description=marker))
        entry["files"] = [file_ref(source, tmp_path)]
        write_json(
            corpus, dict(schema=1, records=[entry], target_sha256=target, protected=protected)
        )

    save("clean")
    assert "example" in locate_streams((corpus,), ("example",))[0]
    with TrainingCorpus(corpus, verify=True, calibration_only=purpose == "calibration") as train:
        assert train.count == 6
    if purpose == "fit":
        assert label_frequencies(corpus) == [(0, 20)]
    else:
        with pytest.raises(ValueError, match="screen purpose"):
            label_frequencies(corpus)
    save(marker)
    with pytest.raises(ValueError, match="protected source"):
        locate_streams((corpus,), ("example",))
    with pytest.raises(ValueError, match="protected source"):
        TrainingCorpus(corpus, verify=True, calibration_only=purpose == "calibration")
    with pytest.raises(ValueError, match="protected source"):
        label_frequencies(corpus)
