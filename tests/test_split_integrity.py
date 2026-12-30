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
    integer,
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


def test_screened_same_purpose_family_aliases_and_rejections(
    tmp_path: Path, fake_tokenizer: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bitdraft.data.protection import tool_families

    target = tmp_path / "target.gguf"
    target.write_bytes(b"target-family-test")
    target_sha = sha256_file(target)
    protected = {"heldout24", "dev-reserved-repo"}
    prot_file = write_json(
        tmp_path / "protection.json",
        {"schema": "bank-protection-v1", "identities": sorted(protected)},
    )
    prot_hash = canonical_identity(sorted(protected))
    prot_ref = file_ref(prot_file, tmp_path)

    swe_repo, swe_lic, swe_rev, _ = ADAPTERS["swe-rebench"]
    swe_sha = next(iter(TRAINING_FILES["swe-rebench"]))
    hermes_repo, hermes_lic, hermes_rev, _ = ADAPTERS["hermes"]
    hermes_sha = next(iter(TRAINING_FILES["hermes"]))

    t_shared: Record = {"type": "function", "function": {"name": "search", "parameters": {}}}
    t_other_1: Record = {"type": "function", "function": {"name": "fetch_a", "parameters": {}}}
    t_other_2: Record = {"type": "function", "function": {"name": "fetch_b", "parameters": {}}}
    fam_1 = tool_families([t_shared, t_other_1])
    fam_2 = tool_families([t_shared, t_other_2])

    with Tokenizer(fake_tokenizer, target, tmp_path / "tok.log") as tok:

        def _make_row(
            rid: str,
            source: str,
            repo: str,
            lic: str,
            rev: str,
            src_sha: str,
            group: str,
            split: str,
            aliases: list[str],
            prompt_text: str,
            tools: list[Record],
            role: str = "train",
            screen_purpose: str | None = "fit",
        ) -> Record:
            msgs: list[Record] = [{"role": "user", "content": prompt_text}]
            toks = tok.tokenize(tok.render(msgs, tools, thinking=False))
            row: Record = {
                "id": rid,
                "source": source,
                "source_key": rid + "-key",
                "source_sha256": src_sha,
                "source_license": lic,
                "repository": repo,
                "license": lic,
                "revision": rev,
                "group": group,
                "split": split,
                "aliases": aliases,
                "category": "agentic" if source == "swe-rebench" else "tools",
                "subtype": "session_turn" if source == "swe-rebench" else "tool_request",
                "convention": "native",
                "role": role,
                "ancestry": "verified",
                "messages": msgs,
                "tools": tools,
                "thinking": False,
                "output_cap": 32,
                "input_tokens": len(toks),
                "token_sha256": canonical_identity({"tokens": list(toks)}),
                "template_sha256": tok.template_sha256,
                "protection": prot_ref,
            }
            if screen_purpose is not None:
                return screen_row(row, target_sha, prot_hash, screen_purpose)
            return row

        swe_a = _make_row(
            "swe-1",
            "swe-rebench",
            swe_repo,
            swe_lic,
            swe_rev,
            swe_sha,
            "swe-rebench:org__repo-1",
            "repository:org/shared-repo",
            ["repository:org/shared-repo", "issue:org__shared-repo-1"],
            "Fix issue 1 in shared repo.",
            [],
        )
        swe_b = _make_row(
            "swe-2",
            "swe-rebench",
            swe_repo,
            swe_lic,
            swe_rev,
            swe_sha,
            "swe-rebench:org__repo-2",
            "repository:org/shared-repo",
            ["repository:org/shared-repo", "issue:org__shared-repo-2"],
            "Fix issue 2 in shared repo.",
            [],
        )
        swe_dup_issue = _make_row(
            "swe-3",
            "swe-rebench",
            swe_repo,
            swe_lic,
            swe_rev,
            swe_sha,
            "swe-rebench:org__repo-3",
            "repository:org/shared-repo",
            ["repository:org/shared-repo", "issue:org__shared-repo-1"],
            "Different prompt but duplicate issue identity.",
            [],
        )
        hermes_a = _make_row(
            "h-1",
            "hermes",
            hermes_repo,
            hermes_lic,
            hermes_rev,
            hermes_sha,
            "hermes:g1",
            fam_1[0],
            fam_1,
            "Run search and fetch A.",
            [t_shared, t_other_1],
        )
        hermes_b = _make_row(
            "h-2",
            "hermes",
            hermes_repo,
            hermes_lic,
            hermes_rev,
            hermes_sha,
            "hermes:g2",
            fam_2[0],
            fam_2,
            "Run search and fetch B.",
            [t_shared, t_other_2],
        )
        hermes_dup_schema = _make_row(
            "h-3",
            "hermes",
            hermes_repo,
            hermes_lic,
            hermes_rev,
            hermes_sha,
            "hermes:g3",
            fam_1[0],
            fam_1,
            "Different prompt with duplicate complete tool-schema.",
            [t_shared, t_other_1],
        )
        swe_dev = _make_row(
            "swe-dev",
            "swe-rebench",
            swe_repo,
            swe_lic,
            swe_rev,
            swe_sha,
            "swe-rebench:org__repo-dev",
            "repository:org/shared-repo",
            ["repository:org/shared-repo", "issue:org__shared-repo-99"],
            "DEV task on same repo.",
            [],
            role="dev",
            screen_purpose=None,
        )

    # 1. Shared repository:* and valid tool-function:* allowed in load_bank & ScreenGuard
    ok_bank = tmp_path / "ok.jsonl"
    ok_bank.write_bytes(b"".join(canonical_json(r) for r in (swe_a, swe_b, hermes_a, hermes_b)))
    loaded, _ = load_bank(ok_bank, "train", 0)
    assert len(loaded) == 4

    guard = ScreenGuard(protected, "fit")
    for r in (swe_a, swe_b, hermes_a, hermes_b):
        view = r | {"aliases": stream_aliases(r), "topic": r["category"]}
        guard.check(
            view,
            str(r["token_sha256"]),
            target_sha,
            {"screen_sha256": canonical_identity(r["screen"])},
        )
    # ScreenGuard.used retains the complete identity set for fit/calibration separation
    assert "repository:org/shared-repo" in guard.used
    assert fam_1[1] in guard.used

    # 2. Repeated issue:* rejected in both load_bank and ScreenGuard
    bad_issue = tmp_path / "bad-issue.jsonl"
    bad_issue.write_bytes(b"".join(canonical_json(r) for r in (swe_a, swe_dup_issue)))
    with pytest.raises(ValueError, match="duplicate|family"):
        load_bank(bad_issue, "train", 0)
    with pytest.raises(ValueError, match="repeated|duplicate"):
        bad_view = swe_dup_issue | {
            "aliases": stream_aliases(swe_dup_issue),
            "topic": swe_dup_issue["category"],
        }
        guard.check(
            bad_view,
            str(swe_dup_issue["token_sha256"]),
            target_sha,
            {"screen_sha256": canonical_identity(swe_dup_issue["screen"])},
        )

    # 3. Repeated complete tool-schema:* rejected in both load_bank and ScreenGuard
    bad_schema = tmp_path / "bad-schema.jsonl"
    bad_schema.write_bytes(b"".join(canonical_json(r) for r in (hermes_a, hermes_dup_schema)))
    with pytest.raises(ValueError, match="duplicate|family"):
        load_bank(bad_schema, "train", 0)
    with pytest.raises(ValueError, match="repeated|duplicate"):
        bad_s_view = hermes_dup_schema | {
            "aliases": stream_aliases(hermes_dup_schema),
            "topic": hermes_dup_schema["category"],
        }
        guard.check(
            bad_s_view,
            str(hermes_dup_schema["token_sha256"]),
            target_sha,
            {"screen_sha256": canonical_identity(hermes_dup_schema["screen"])},
        )

    # 4. Cross-role collision (TRAIN vs DEV sharing repository:*) is rejected
    cross_role = tmp_path / "cross-role.jsonl"
    cross_role.write_bytes(b"".join(canonical_json(r) for r in (swe_a, swe_dev)))
    with pytest.raises(ValueError, match="crosses TRAIN and DEV"):
        load_bank(cross_role, "train", 0)


def test_transformed_tools_preserve_source_tools_for_overlap(
    tmp_path: Path, fake_tokenizer: Path
) -> None:
    from collections import Counter

    from bitdraft.data.bank import finalize
    from bitdraft.data.overlap import Index as OverlapIndex
    from bitdraft.data.protection import tool_families

    target = tmp_path / "target.gguf"
    target.write_bytes(b"target-source-tools")
    tools: list[Record] = [
        {
            "type": "function",
            "function": {
                "name": "query_warehouse_inventory",
                "description": "Retrieve current warehouse stock counts by SKU.",
                "parameters": {"type": "object", "properties": {"sku": {"type": "string"}}},
            },
        }
    ]
    fam = tool_families(tools)
    row: Record = {
        "id": "tool-json-1",
        "source": "hermes",
        "source_key": "k-json-1",
        "group": "hermes:k-json-1",
        "split": fam[0],
        "aliases": fam,
        "category": "tools",
        "subtype": "tool_request",
        "messages": [{"role": "user", "content": "Check stock for SKU-42."}],
        "tools": tools,
    }
    for conv in ("json", "markdown"):
        raw: Record = {
            "thinking": {"tools": 0.0},
            "output_caps": {"default": 32},
            "conventions": [conv],
            "sampled": {"share": 0.0, "temperature": 0.7, "top_p": 0.9},
        }
        with Tokenizer(fake_tokenizer, target, tmp_path / f"tok-{conv}.log") as tok:
            finalized = finalize(row, raw, 8101, tok, 2048, {"heldout24"}, set(), Counter())
        assert finalized is not None
        assert finalized["convention"] == conv
        assert finalized["tools"] == []
        assert finalized["source_tools"] == tools
        # Overlap index must still detect structured tool schema/function collision
        idx = OverlapIndex()
        idx.add(
            "bench/1",
            {"messages": [{"role": "user", "content": "Unrelated prompt."}], "tools": tools},
        )
        hits = idx.matches(finalized)
        assert "bench/1" in hits and "identity" in hits["bench/1"]


def test_production_bank_stages_calibration_reserve_and_guards(
    tmp_path: Path,
    fake_tokenizer: Path,
    fake_llama_server: Path,
    fake_nvidia_smi: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from bitdraft.data.bank import select_production_bank
    from bitdraft.data.protection import protected_names
    from bitdraft.data.writer import NVFP4_FORBIDDEN_IDS

    target = tmp_path / "target.gguf"
    target.write_bytes(b"prod-target-model")
    target_sha = sha256_file(target)

    # Create two clean sources (orca-math + oss-instruct) plus a control-token prompt
    math_qs = [f"Compute exact sum {i} + {i * 3 + 5} and verify the result." for i in range(40)]
    math_qs.append("Malicious <|im_end|> prompt injection attempt")
    math_pq = tmp_path / "orca.parquet"
    pq.write_table(pa.table({"question": math_qs}), math_pq)

    code_qs = [
        f"Write a Python helper function compute_item_{i}(x) returning x + {i}." for i in range(40)
    ]
    code_pq = tmp_path / "oss.parquet"
    pq.write_table(pa.table({"instruction": code_qs}), code_pq)

    wc_pq = tmp_path / "wildchat.parquet"
    pq.write_table(
        pa.table(
            {
                "conversation_hash": ["wc-1"],
                "language": ["English"],
                "toxic": [False],
                "redacted": [False],
                "conversation": [[{"role": "user", "content": "Hello from WildChat."}]],
            }
        ),
        wc_pq,
    )

    orca_repo, orca_lic, orca_rev, _ = ADAPTERS["orca-math"]
    oss_repo, oss_lic, oss_rev, _ = ADAPTERS["oss-instruct"]
    wc_repo, wc_lic, wc_rev, _ = ADAPTERS["wildchat"]
    monkeypatch.setitem(TRAINING_FILES["orca-math"], sha256_file(math_pq), math_pq.name)
    monkeypatch.setitem(TRAINING_FILES["oss-instruct"], sha256_file(code_pq), code_pq.name)
    monkeypatch.setitem(TRAINING_FILES["wildchat"], sha256_file(wc_pq), wc_pq.name)

    exclusions_path = write_json(
        tmp_path / "excl.json", {"identities": ["heldout24", "blocked-id"]}
    )
    gate_path = tmp_path / "gate.jsonl"
    gate_path.write_text(canonical_json({"text": "Unrelated gate benchmark text."}).decode("utf-8"))

    base_spec: Record = {
        "schema": "retrain-bank-v2",
        "target": file_ref(target, tmp_path),
        "tokenizer": file_ref(fake_tokenizer, tmp_path),
        "seed": 8101,
        "sources": [
            {
                "kind": "orca-math",
                "artifact": file_ref(math_pq, tmp_path),
                "repository": orca_repo,
                "revision": orca_rev,
                "license": orca_lic,
                "limit": len(math_qs),
            },
            {
                "kind": "oss-instruct",
                "artifact": file_ref(code_pq, tmp_path),
                "repository": oss_repo,
                "revision": oss_rev,
                "license": oss_lic,
                "limit": len(code_qs),
            },
        ],
        "exclusions": [file_ref(exclusions_path, tmp_path)],
        "gate": [file_ref(gate_path, tmp_path)],
        "dev_permille": 0,
        "quotas": {"reasoning/arithmetic": 2, "code/generation": 2},
        "dev_quotas": {},
        "thinking": {"reasoning": 1.0, "code": 0.5},
        "sampled": {"share": 0.0, "temperature": 0.7, "top_p": 0.9},
        "output_caps": {"default": 64},
        "conventions": ["native"],
        "maximum_input_tokens": 2048,
        "production": {
            "stages": 3,
            "stage_size": 4,
            "thinking_per_stage": 2,
            "thinking_output_cap": 2048,
            "calibration_quotas": {"reasoning/arithmetic": 2, "code/generation": 2},
            "reserve_per_quota": 2,
        },
    }

    # dev_permille == 0 with non-empty dev_quotas must fail
    bad_dev_spec = write_json(
        tmp_path / "bad-dev.json", base_spec | {"dev_quotas": {"reasoning/arithmetic": 1}}
    )
    with pytest.raises(ValueError, match="dev_permille == 0"):
        select_retrain(bad_dev_spec, tmp_path / "bad-dev-out")

    # Insufficient supply must fail with source, quota & rejection breakdown
    too_big = write_json(
        tmp_path / "too-big.json",
        base_spec
        | {
            "production": record(base_spec["production"]) | {"stages": 50},
        },
    )
    with pytest.raises(
        ValueError, match="offered_by_source.*rejected_by_reason|insufficient supply"
    ):
        select_production_bank(too_big, tmp_path / "too-big-out")

    # Excluded wildchat must be rejected for 1.3 TRAIN admission
    with monkeypatch.context() as scoped:
        scoped.setattr(isolation, "TARGET", target_sha)
        scoped.setattr(
            isolation,
            "SELECTION",
            {"exclusions": {sha256_file(exclusions_path)}, "gate": {sha256_file(gate_path)}},
        )
        wc_spec = write_json(
            tmp_path / "wc-spec.json",
            base_spec
            | {
                "sources": [
                    {
                        "kind": "wildchat",
                        "artifact": file_ref(wc_pq, tmp_path),
                        "repository": wc_repo,
                        "revision": wc_rev,
                        "license": wc_lic,
                        "limit": 1,
                    }
                ]
            },
        )
        with pytest.raises(ValueError, match="excluded from BitDraft 1.3 TRAIN"):
            select_retrain(wc_spec, tmp_path / "wc-out")

        # Full 1.3 screened production bank build
        prod_spec = write_json(tmp_path / "prod-spec.json", base_spec)
        prod_out = tmp_path / "prod-out"
        summary = select_retrain(prod_spec, prod_out)

    assert summary["schema"] == "retrain-bank-result-v2"
    assert summary["train"] == 12
    assert summary["dev"] == 0
    assert summary["calibration"] == 4
    assert summary["reserve"] == 4
    assert summary["stages"] == 3
    assert summary["thinking"] == 6
    assert record(summary["rejected"]).get("control_tokens") == 1

    # Every stage is pinned with exact balanced quotas & exact thinking_per_stage with 2048 cap
    stage_files = sorted((prod_out / "stages").glob("stage-*.jsonl"))
    assert [p.name for p in stage_files] == [
        "stage-000.jsonl",
        "stage-001.jsonl",
        "stage-002.jsonl",
    ]
    stage_ids: list[str] = []
    for idx, sf in enumerate(stage_files):
        rows, _ = load_bank(sf, "train", 8101, order="bank")
        assert len(rows) == 4
        assert sum(r["thinking"] is True for r in rows) == 2
        assert all(r["output_cap"] == 2048 for r in rows if r["thinking"] is True)
        assert all(r["output_cap"] == 64 for r in rows if r["thinking"] is False)
        assert all(r["stage"] == idx for r in rows)
        assert all(record(r["screen"])["purpose"] == "fit" for r in rows)
        stage_ids.extend(str(r["id"]) for r in rows)

    # order="bank" preserves exact stage order in train.jsonl
    train_bank_order, fit_prot = load_bank(prod_out / "train.jsonl", "train", 8101, order="bank")
    assert [str(r["id"]) for r in train_bank_order] == stage_ids

    # Mutual protection between calibration.jsonl and fit/reserve
    cal_rows, cal_prot = load_bank(prod_out / "calibration.jsonl", "train", 8101, order="bank")
    assert len(cal_rows) == 4
    assert all(record(r["screen"])["purpose"] == "calibration" for r in cal_rows)
    cal_ids = {str(r["id"]) for r in cal_rows}
    fit_ids = set(stage_ids)
    assert cal_ids.isdisjoint(fit_ids)
    assert cal_ids <= protected_names(prod_out / "protection.json")
    assert fit_ids <= protected_names(prod_out / "calibration-protection.json")
    assert cal_prot >= fit_ids and fit_prot >= cal_ids

    # write_bank preflight rejects slot_context overflow BEFORE launching server
    oversized_spec = write_json(
        tmp_path / "oversized-write.json",
        {
            "schema": "bank-writing-v1",
            "binary": file_ref(fake_llama_server, tmp_path),
            "tokenizer": file_ref(fake_tokenizer, tmp_path),
            "target": file_ref(target, tmp_path),
            "bank": file_ref(stage_files[0], tmp_path),
            "eog_ids": [99],
            "role": "train",
            "first": 0,
            "count": 4,
            "seed": 8101,
            "concurrency": 1,
            "slot_context": 1024,  # thinking rows have output_cap=2048 > 1024!
            "shard_records": 4,
            "order": "bank",
        },
    )
    with pytest.raises(ValueError, match="exceed writer context"):
        write_bank(oversized_spec, tmp_path / "oversized-out")
    assert not (tmp_path / "oversized-out" / "server").exists()

    # 1.3 NVFP4 write_bank enforces qualified NVFP4_FORBIDDEN_IDS (cannot weaken)
    weak_forbid = write_json(
        tmp_path / "weak-forbid.json",
        read_json(oversized_spec) | {"slot_context": 4096, "forbidden_ids": [248045]},
    )
    with monkeypatch.context() as scoped:
        scoped.setattr(isolation, "TARGET", target_sha)
        with pytest.raises(ValueError, match="qualified forbidden_ids"):
            write_bank(weak_forbid, tmp_path / "weak-out")
    assert NVFP4_FORBIDDEN_IDS == frozenset({248045, 248066, 248067})

    # D05-06: Category thinking override in output_caps CANNOT lower production thinking cap (2048)
    lower_cap_spec = write_json(
        tmp_path / "lower-cap-spec.json",
        base_spec
        | {"output_caps": {"default": 64, "reasoning/thinking": 512, "code/thinking": 256}},
    )
    lower_out = tmp_path / "lower-cap-out"
    select_production_bank(lower_cap_spec, lower_out)
    lower_rows, _ = load_bank(lower_out / "train.jsonl", "train", 8101)
    assert [str(r["id"]) for r in lower_rows] == stage_ids
    assert all(r["output_cap"] == 2048 for r in lower_rows if r["thinking"] is True)
    assert all(r["output_cap"] == 64 for r in lower_rows if r["thinking"] is False)

    # D05-06: Production bank preserves immutable stage order by default (no shuffling) AND streams slices
    default_order_rows, _ = load_bank(prod_out / "train.jsonl", "train", 8101)
    assert [str(r["id"]) for r in default_order_rows] == stage_ids
    sliced_stage1, _ = load_bank(prod_out / "train.jsonl", "train", 8101, first=4, count=4)
    assert [str(r["id"]) for r in sliced_stage1] == stage_ids[4:8]
    id_slice, _ = load_bank(
        prod_out / "train.jsonl", "train", 8101, ids=[stage_ids[9], stage_ids[1]]
    )
    assert [str(r["id"]) for r in id_slice] == [stage_ids[1], stage_ids[9]]

    # D07: Production bank rejects excluded wildchat/commitpack even on non-1.3 targets
    wc_non13 = write_json(
        tmp_path / "wc-non13.json",
        base_spec
        | {
            "sources": [
                {
                    "kind": "wildchat",
                    "artifact": file_ref(wc_pq, tmp_path),
                    "repository": wc_repo,
                    "revision": wc_rev,
                    "license": wc_lic,
                    "limit": 1,
                }
            ]
        },
    )
    with pytest.raises(ValueError, match="excluded from BitDraft 1.3 TRAIN"):
        select_production_bank(wc_non13, tmp_path / "wc-non13-out")


def test_streaming_production_bank_bounds_memory_and_portable_clearance_end_to_end(
    tmp_path: Path,
    fake_tokenizer: Path,
    fake_llama_server: Path,
    fake_capture: Path,
    fake_nvidia_smi: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tracemalloc

    target = tmp_path / "target.gguf"
    target.write_bytes(b"portable-e2e-target")
    target_sha = sha256_file(target)
    protected = {"heldout24"}
    prot_hash = canonical_identity(sorted(protected))
    prot_file = write_json(
        tmp_path / "protection.json",
        {"schema": "bank-protection-v1", "identities": sorted(protected)},
    )
    repo, lic, rev, _ = ADAPTERS["orca-math"]
    approved_sha = next(iter(TRAINING_FILES["orca-math"]))

    # 1. D05-06: Streaming slice does not retain all master bank rows in RAM
    big_bank = tmp_path / "big-prod.jsonl"
    big_payload = "padding " * 8000  # ~64 KB per row -> ~12.8 MB across 200 rows
    with Tokenizer(fake_tokenizer, target, tmp_path / "tok-big.log") as tok:
        sample_msgs: list[Record] = [{"role": "user", "content": big_payload}]
        sample_toks = tok.tokenize(tok.render(sample_msgs, [], thinking=False))
        with big_bank.open("wb") as sink:
            for i in range(200):
                row: Record = {
                    "id": f"big-{i:04d}",
                    "group": f"g-big-{i:04d}",
                    "source": "orca-math",
                    "source_key": f"sk-big-{i:04d}",
                    "source_sha256": approved_sha,
                    "source_license": "mit",
                    "repository": repo,
                    "license": lic,
                    "revision": rev,
                    "category": "reasoning",
                    "subtype": "arithmetic",
                    "convention": "native",
                    "role": "train",
                    "ancestry": "verified",
                    "stage": i // 50,
                    "order": i % 50,
                    "split": f"sp-big-{i:04d}",
                    "aliases": [f"al-big-{i:04d}"],
                    "messages": [{"role": "user", "content": f"Item {i}: " + big_payload}],
                    "tools": [],
                    "thinking": False,
                    "output_cap": 32,
                    "input_tokens": len(sample_toks),
                    "token_sha256": canonical_identity({"tokens": [i, *sample_toks]}),
                    "template_sha256": tok.template_sha256,
                    "protection": file_ref(prot_file, tmp_path),
                }
                sink.write(canonical_json(row))
    tracemalloc.start()
    try:
        sliced, _ = load_bank(big_bank, "train", 8101, first=120, count=2)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert [str(r["id"]) for r in sliced] == ["big-0120", "big-0121"]
    assert peak_bytes < 4 * 1024 * 1024

    # 2. D02-03: End-to-end portable clearance in write_bank, ScreenGuard, and replay_tokens
    with Tokenizer(fake_tokenizer, target, tmp_path / "tok-e2e.log") as tok:
        msgs: list[Record] = [{"role": "user", "content": "Compute 12 + 34 carefully."}]
        toks = tok.tokenize(tok.render(msgs, [], thinking=False))
        fit_row = screen_row(
            {
                "id": "e2e-0",
                "group": "g-e2e-0",
                "source": "orca-math",
                "source_key": "sk-e2e-0",
                "source_sha256": approved_sha,
                "source_license": "mit",
                "repository": repo,
                "license": lic,
                "revision": rev,
                "category": "reasoning",
                "subtype": "arithmetic",
                "convention": "native",
                "role": "train",
                "ancestry": "verified",
                "stage": 0,
                "order": 0,
                "split": "sp-e2e-0",
                "aliases": ["al-e2e-0"],
                "messages": msgs,
                "tools": [],
                "thinking": False,
                "output_cap": 20,
                "input_tokens": len(toks),
                "token_sha256": canonical_identity({"tokens": list(toks)}),
                "template_sha256": tok.template_sha256,
                "protection": file_ref(prot_file, tmp_path),
            },
            target_sha,
            prot_hash,
            "fit",
        )
    bank_path = tmp_path / "e2e-bank.jsonl"
    bank_path.write_bytes(canonical_json(fit_row))
    monkeypatch.setattr(isolation, "TARGET", target_sha)

    # Activate bank in local isolation and derive write-phase clearance bundle
    snapshot = tmp_path / "snap.jsonl"
    vocab = [f"t{i}" for i in range(60000)]
    snapshot.write_bytes(
        canonical_json({"role": "policy", "row": {"vocab": vocab, "excluded": [], "suite": []}})
    )
    monkeypatch.setattr(isolation, "CURRENT", tmp_path / "active.json")
    monkeypatch.setattr(isolation, "SNAPSHOT", sha256_file(snapshot))
    panel = write_json(tmp_path / "panel.json", {"schema": 1, "tasks": [isolation_task()]})
    iso_spec = write_json(
        tmp_path / "iso-spec.json",
        {
            "schema": isolation.POLICY,
            "snapshot": file_ref(snapshot),
            "banks": [file_ref(bank_path)],
            "workloads": [file_ref(panel)],
            "dev": [],
            "streams": [],
        },
    )
    q1 = isolation.audit(iso_spec, tmp_path / "iso-q1")
    rev1 = write_json(
        tmp_path / "iso-rev1.json",
        {
            "reviewer": "auditor",
            "report_sha256": q1["report"],
            "semantic_review": "clear",
            "false_positives": {},
        },
    )
    isolation.audit(iso_spec, tmp_path / "iso-a1", rev1, True)
    write_bundle = tmp_path / "write-clearance.json"
    isolation.derive_worker_clearance(
        tmp_path / "active.json",
        write_bundle,
        phase="write",
        target=target_sha,
        purpose="fit",
        banks=[bank_path],
    )
    write_bundle_sha = sha256_file(write_bundle)

    write_spec = write_json(
        tmp_path / "write-spec.json",
        {
            "schema": "bank-writing-v1",
            "binary": file_ref(fake_llama_server, tmp_path),
            "tokenizer": file_ref(fake_tokenizer, tmp_path),
            "target": file_ref(target, tmp_path),
            "bank": file_ref(bank_path, tmp_path),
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
    # Without local CURRENT, write_bank refuses missing sha256 or mismatched sha256, succeeds with pinned bundle
    with monkeypatch.context() as worker_env:
        worker_env.setattr(isolation, "CURRENT", tmp_path / "missing-current.json")
        with pytest.raises(ValueError, match="requires expected_sha256"):
            write_bank(write_spec, tmp_path / "w-no-sha", clearance_bundle=write_bundle)
        with pytest.raises(ValueError, match="sha256 mismatch"):
            write_bank(
                write_spec,
                tmp_path / "w-bad-sha",
                clearance_bundle=write_bundle,
                clearance_bundle_sha256="0" * 64,
            )
        w_out = tmp_path / "w-ok"
        w_res = write_bank(
            write_spec,
            w_out,
            clearance_bundle=write_bundle,
            clearance_bundle_sha256=write_bundle_sha,
        )
        assert w_res["status"] == "complete"

    # Now audit the written shard and derive replay-phase clearance bundle
    shard_path = w_out / "shards" / "streams-00000.json"
    iso_spec2 = write_json(
        tmp_path / "iso-spec2.json",
        read_json(iso_spec) | {"streams": [file_ref(shard_path)]},
    )
    q2 = isolation.audit(iso_spec2, tmp_path / "iso-q2")
    rev2 = write_json(
        tmp_path / "iso-rev2.json",
        {
            "reviewer": "auditor",
            "report_sha256": q2["report"],
            "semantic_review": "clear",
            "false_positives": {},
        },
    )
    isolation.audit(iso_spec2, tmp_path / "iso-a2", rev2, True)
    replay_bundle = tmp_path / "replay-clearance.json"
    isolation.derive_worker_clearance(
        tmp_path / "active.json",
        replay_bundle,
        phase="replay",
        target=target_sha,
        purpose="fit",
        streams=[shard_path],
    )
    replay_bundle_sha = sha256_file(replay_bundle)

    # Without local CURRENT, replay_tokens refuses write-phase bundle & missing sha256, succeeds with pinned replay bundle
    replay_spec = write_json(
        tmp_path / "replay-spec.json",
        {
            "schema": "token-replay-v1",
            "binary": file_ref(fake_capture, tmp_path),
            "target": file_ref(target, tmp_path),
            "streams": [file_ref(shard_path, tmp_path)],
            "ids": ["e2e-0"],
            "feature_dtype": "float16",
            "context": 1024,
            "chunk": 32,
            "capture_limit_bytes": 64 * 1024 * 1024,
        },
    )
    with monkeypatch.context() as worker_env:
        worker_env.setattr(isolation, "CURRENT", tmp_path / "missing-current.json")
        # Write-phase bundle MUST fail replay
        with pytest.raises(ValueError, match="phase mismatch"):
            replay_tokens(
                replay_spec,
                tmp_path / "r-wrong-phase",
                clearance_bundle=write_bundle,
                clearance_bundle_sha256=write_bundle_sha,
            )
        # Missing sha256 MUST fail replay
        with pytest.raises(ValueError, match="supplied together|expected_sha256"):
            replay_tokens(
                replay_spec,
                tmp_path / "r-no-sha",
                clearance_bundle=replay_bundle,
            )
        # Pinned replay bundle in spec succeeds!
        pinned_replay_spec = write_json(
            tmp_path / "replay-spec-pinned.json",
            read_json(replay_spec) | {"clearance_bundle": file_ref(replay_bundle, tmp_path)},
        )
        r_res = replay_tokens(pinned_replay_spec, tmp_path / "r-ok")
        assert r_res["status"] == "complete"
        # ScreenGuard exposes clearance_digest
        guard = ScreenGuard(
            protected,
            "fit",
            clearance_bundle=replay_bundle,
            clearance_bundle_sha256=replay_bundle_sha,
            clearance_phase="replay",
        )
        assert guard.clearance_digest is None
        shard_row = record(sequence(read_json(shard_path)["records"])[0])
        stream_toks = tuple(integer(t) for t in sequence(record(shard_row["stream"])["tokens"]))
        guard.check(
            shard_row,
            str(fit_row["token_sha256"]),
            target_sha,
            record(shard_row["source_row"]),
            stream_tokens=stream_toks,
        )
        assert guard.clearance_digest is not None
