import gzip
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import cast
from unittest.mock import Mock, patch

from benchmarks import bank_writer, retrain_bank, retrain_sources
from benchmarks.bank_writer import balanced
from benchmarks.conventions import apply
from benchmarks.long_projects import ProtectedCode
from benchmarks.protection import bind_bank_role, source_names, tool_families
from benchmarks.release_gate import object_types
from benchmarks.replay import located
from benchmarks.retrain_bank import matching_quota, normalized, text_fingerprints
from benchmarks.retrain_sources import chat_label, prompt_messages, tools_from_system
from benchmarks.sources import OASST2_AMBIGUOUS_PII, glaive
from benchmarks.staged import stage_ids
from benchmarks.token_streams import verified_shard
from benchmarks.training_files import TRAINING_FILES, verify_companion
from bitdraft.contracts import Record, record, sequence, string
from bitdraft.data import Artifact
from bitdraft.records import artifact, canonical, identity, read, reference

TOOLS: list[Record] = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Find a word",
            "parameters": {"type": "object", "properties": {"word": {"type": "string"}}},
        },
    }
]
HISTORY: list[Record] = [
    {"role": "user", "content": "Define cat"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"word": "cat"}'},
            }
        ],
    },
    {"role": "tool", "content": "a small feline", "tool_call_id": "1"},
]


class RetrainDataTest(unittest.TestCase):
    def test_native_convention_keeps_tools(self) -> None:
        messages, tools = apply("native", HISTORY, TOOLS)
        assert messages == HISTORY and tools == TOOLS

    def test_json_convention_serializes_calls_into_text(self) -> None:
        messages, tools = apply("json", HISTORY, TOOLS)
        assert tools == []
        assert messages[0]["role"] == "system" and "lookup" in str(messages[0]["content"])
        call = str(messages[2]["content"])
        payload = cast(object, json.loads(call.split("\n")[1]))
        assert call.startswith("<tool_call>")
        assert payload == {"name": "lookup", "arguments": {"word": "cat"}}
        assert "<tool_response>" in str(messages[-1]["content"])

    def test_markdown_and_react_conventions_differ(self) -> None:
        markdown, _ = apply("markdown", HISTORY, TOOLS)
        react, _ = apply("react", HISTORY, TOOLS)
        assert "```json" in str(markdown[2]["content"])
        assert str(react[2]["content"]).startswith("Action: lookup")
        assert str(react[-1]["content"]).endswith("Observation: a small feline")

    def test_markdown_accepts_tool_without_description(self) -> None:
        bare: list[Record] = [{"type": "function", "function": {"name": "ping", "description": ""}}]
        messages, tools = apply("markdown", [{"role": "user", "content": "hi"}], bare)
        assert "`ping`: " in str(messages[0]["content"]) and tools == []

    def test_prompt_messages_stop_at_first_user_turn(self) -> None:
        rows: list[Record] = [
            {"role": "system", "content": ""},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]
        assert prompt_messages(rows) == [{"role": "user", "content": "hello"}]
        assert prompt_messages([{"role": "assistant", "content": "x"}]) is None

    def test_tools_from_system_reads_tagged_and_bare_lists(self) -> None:
        tagged = '<tools> {"name": "a", "parameters": {}} {"name": "b", "parameters": {}} </tools>'
        names = [str(record(t["function"])["name"]) for t in tools_from_system(tagged)]
        assert names == ["a", "b"]
        prose = 'Signatures go in <tools> </tools> tags.\n<tools>[{"name": "d"}]</tools>'
        assert [str(record(t["function"])["name"]) for t in tools_from_system(prose)] == ["d"]
        bare = 'Use: [{"type": "function", "function": {"name": "c"}}]'
        assert len(tools_from_system(bare)) == 1
        assert len(tools_from_system(bare + ' Return {"name": "ignored"}')) == 1
        for broken in (
            '[{"name":"a"}, {"name":',
            '<tools>{"name":"a"} {"name":}</tools>',
            '<tools>[{"name":"a"}]',
            '[{"name":" "}]',
            '[{"name":"a","name":"b"}]',
            '[{"name":"a"},{"name":"a"}]',
            '[{"name":"nested","type":"object"}]',
            '{"parameters":[{"name":"nested"}]}',
            '[{"parameter_name":"param"}] Output [{"name":"nested","type":"object"}]',
        ):
            assert not tools_from_system(broken)

    def test_glaive_skips_a_nameless_function(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tools.json"
            definitions: list[Record] = [{"parameters": {}}, {"name": "valid", "parameters": {}}]
            rows = [
                {"system": json.dumps(function), "chat": "USER: Question\n\nASSISTANT: Response"}
                for function in definitions
            ]
            path.write_bytes(canonical(rows))
            self.assertEqual(len(list(glaive(path))), 2)
            selected = list(retrain_sources.glaive_training(path))
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected[0]["source_key"], "1")

    def test_bfcl_types_become_json_schema(self) -> None:
        converted = object_types(
            {"type": "dict", "properties": {"x": {"type": "float"}, "y": {"type": "tuple"}}}
        )
        assert converted == {
            "type": "object",
            "properties": {"x": {"type": "number"}, "y": {"type": "array"}},
        }

    def test_quota_matching_and_normalization(self) -> None:
        quotas = {"code/generation": 3, "reasoning/*": 2}
        assert matching_quota("code/generation", quotas) == "code/generation"
        assert matching_quota("reasoning/science", quotas) == "reasoning/*"
        assert matching_quota("writing/writing", quotas) is None
        assert normalized("Hello   World") == normalized("hello world")
        assert chat_label("x" * 7000) == ("documents", "pasted_document")


def bank_row(index: int, category: str, length: int) -> Record:
    return {
        "id": f"{category}-{index}",
        "category": category,
        "input_tokens": length,
        "output_cap": 0,
    }


class TestBankWriting(unittest.TestCase):
    def test_balanced_order_spreads_every_stratum_across_prefixes(self) -> None:
        rows = [bank_row(i, "code", 100) for i in range(600)]
        rows += [bank_row(i, "agentic", 9000) for i in range(60)]
        rows += [bank_row(i, "tools", 3000) for i in range(140)]
        ordered = balanced(rows, 9401)
        self.assertEqual(
            sorted(str(row["id"]) for row in ordered), sorted(str(row["id"]) for row in rows)
        )
        self.assertEqual(ordered, balanced(list(reversed(rows)), 9401))
        for start in range(0, 800, 100):
            chunk = ordered[start : start + 100]
            counts = {
                name: sum(row["category"] == name for row in chunk)
                for name in ("code", "agentic", "tools")
            }
            self.assertLessEqual(abs(counts["code"] - 75), 1)
            self.assertLessEqual(abs(counts["agentic"] - 7.5), 1)
            self.assertLessEqual(abs(counts["tools"] - 17.5), 1)

    def test_bank_checks_dev_names_before_filtering_to_train(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bank = Path(directory) / "bank.jsonl"
            train = {
                "id": "one",
                "source": "gsm8k",
                "source_key": "first-key",
                "ancestry": "verified",
                "group": "a",
                "aliases": ["repository:shared"],
                "role": "train",
                "token_sha256": "first",
            }
            dev = {
                "source_key": "second-key",
                "id": "two",
                "group": "b",
                "role": "dev",
                "token_sha256": "second",
            }
            for collision in (
                {"group": "a"},
                {"source_key": " first-key "},
                {"source_key": " repository:shared "},
                {"aliases": [" first-key "]},
                {"aliases": [" repository:shared "]},
                {"token_sha256": "first"},
                {"split": "heldout24"},
            ):
                bank.write_bytes(canonical(train) + b"\n" + canonical(dev | collision) + b"\n")
                with self.assertRaisesRegex(ValueError, "crosses|protected"):
                    bank_writer.bank_rows(Artifact.capture(bank), "train", 3)

    def test_training_aliases_checked_before_writing_shards(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bank = Path(directory) / "bank.jsonl"
            row = {
                "source": "toolace",
                "ancestry": "verified",
                "role": "train",
                "source_key": "original",
                "split": "tool-schema:" + "a" * 64,
                "aliases": ["tool-function:" + "f" * 64, "tool-schema:" + "a" * 64],
            }
            a = row | {"id": "a", "group": "one", "token_sha256": "one"}
            b = row | {"id": "b", "group": "two", "token_sha256": "two", "source_key": "new"}
            bank.write_bytes(canonical(a) + b"\n" + canonical(b) + b"\n")
            with self.assertRaisesRegex(ValueError, "duplicate training"):
                bank_writer.bank_rows(Artifact.capture(bank), "train", 3)
            b["split"] = "tool-schema:" + "b" * 64
            b["aliases"] = ["tool-function:" + "f" * 64, "tool-schema:" + "b" * 64]
            bank.write_bytes(canonical(a) + b"\n" + canonical(b) + b"\n")
            self.assertEqual(len(bank_writer.bank_rows(Artifact.capture(bank), "train", 3)), 2)

            invalid: tuple[Record, ...] = (
                {"aliases": []},
                {"aliases": [b["split"]]},
                {"split": a["split"]},
                {"prior_use": "historical_train"},
                {"role": "dev", "aliases": []},
            )
            for change in invalid:
                bank.write_bytes(canonical(b | change) + b"\n")
                with self.assertRaises(ValueError):
                    bank_writer.bank_rows(Artifact.capture(bank), "train", 3)
            tools: list[Record] = [{"type": "function", "function": {"name": "example"}}]
            expected = tool_families(tools)
            native = b | {"tools": tools, "convention": "native"}
            bank.write_bytes(canonical(native) + b"\n")
            with self.assertRaisesRegex(ValueError, "native tool"):
                bank_writer.bank_rows(Artifact.capture(bank), "train", 3)
            valid = native | {"split": expected[0], "aliases": expected}
            bank.write_bytes(canonical(valid) + b"\n")
            self.assertEqual(len(bank_writer.bank_rows(Artifact.capture(bank), "train", 3)), 1)

    def test_invalid_train_provenance_cannot_be_promoted(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(bank_writer, "Tokenizer") as tokenizer,
        ):
            bank = Path(directory) / "bank.jsonl"
            base: Record = {
                "id": "one",
                "source": "gsm8k",
                "group": "a",
                "role": "train",
                "token_sha256": "digest",
            }
            for fields in (
                {"source_key": "clean"},
                {"source_key": "clean", "ancestry": "unknown"},
                {"source_key": " heldout24 ", "ancestry": "verified"},
                {"ancestry": "verified"},
            ):
                row = base | fields
                bank.write_bytes(canonical(row) + b"\n")
                with self.subTest(fields=fields):
                    with self.assertRaises(ValueError):
                        bank_writer.bank_rows(Artifact.capture(bank), "train", 3)
                    with self.assertRaises(ValueError):
                        bank_writer.prepared(row, tokenizer.return_value, 3)
                    with self.assertRaises(ValueError):
                        bank_writer.stream_row(
                            bank_writer.Item(row, (1, 2), 3, 0.0, 1.0, 42),
                            {"stop_type": "eos", "tokens": [5, 6, 7]},
                            frozenset({7}),
                            "target",
                        )
            tokenizer.return_value.render.assert_not_called()

    def test_interrupted_writer_reuses_only_verified_shards(self) -> None:
        with (
            tempfile.TemporaryDirectory(prefix="bank-shard-") as directory,
            patch.object(bank_writer, "Tokenizer") as tokenizer,
            patch.object(bank_writer, "device_lease"),
            patch.object(bank_writer, "native_server") as server,
            patch.object(bank_writer, "request") as request,
        ):
            root = Path(directory)
            output = root / "writer"
            tokenizer.return_value.template_sha256 = "t"
            tokenizer.return_value.tokenize.return_value = (1, 2)
            bank = root / "bank.jsonl"
            protected = root / "protection.json"
            protected.write_bytes(
                canonical({"schema": "bank-protection-v1", "identities": ["heldout24", "reserved"]})
            )
            row = {
                "source": "gsm8k",
                "source_sha256": next(iter(TRAINING_FILES["gsm8k"])),
                "ancestry": "verified",
                "repository": "openai/gsm8k",
                "license": "mit",
                "revision": "740312add88f781978c0658806c59bc2815b9866",
                "role": "train",
                "category": "reasoning",
                "thinking": False,
                "messages": [],
                "protection": reference(Artifact.capture(protected)),
                "tools": [],
                "input_tokens": 2,
                "token_sha256": identity({"tokens": [1, 2]}),
                "template_sha256": "t",
                "output_cap": 4,
            }
            bank.write_bytes(
                b"".join(
                    canonical(row | {"id": name, "group": name, "source_key": name}) + b"\n"
                    for name in ("a", "b", "c", "d", "e")
                )
            )
            ref = reference(Artifact.capture(bank))
            spec = root / "spec.json"
            spec.write_bytes(
                canonical(
                    {
                        "schema": "bank-writing-v1",
                        "bank": ref,
                        "target": ref,
                        "tokenizer": ref,
                        "binary": ref,
                        "eog_ids": [7],
                        "role": "train",
                        "first": 0,
                        "count": 5,
                        "seed": 12,
                        "concurrency": 1,
                        "slot_context": 1024,
                        "context_checkpoints": False,
                        "shard_records": 1,
                    }
                )
            )
            settings = {
                "seed": 12,
                "top_k": 0,
                "n_predict": 4,
                "temperature": 0.0,
                "top_p": 1.0,
                "min_p": 0.0,
                "ignore_eos": False,
                "grammar": "",
                "repeat_penalty": 1.0,
                "frequency_penalty": 0.0,
                "presence_penalty": 0.0,
                "dynatemp_range": 0.0,
                "speculative.types": "none",
            }
            clean = {"tokens": [3, 7], "stop_type": "eos", "generation_settings": settings}
            wrong = clean | {"generation_settings": settings | {"seed": 13}}
            invalid = root / "invalid.json"
            for option in ("context_checkpoints", "unified_cache", "decode_consistent"):
                invalid.write_bytes(canonical(json.loads(spec.read_bytes()) | {option: "false"}))
                with self.assertRaisesRegex(ValueError, "boolean writer option"):
                    bank_writer.write_bank(invalid, output)
                server.assert_not_called()
            request.side_effect = [wrong, clean]
            with self.assertRaisesRegex(ValueError, "setting differs"):
                bank_writer.write_bank(spec, output)
            self.assertIs(server.call_args.kwargs["context_checkpoints"], False)
            self.assertEqual(request.call_count, 2)
            request.reset_mock()
            request.side_effect = [clean, clean | {"tokens": [4], "stop_type": "error"}, clean]
            with self.assertRaisesRegex(ValueError, "stop reason"):
                bank_writer.write_bank(spec, output)
            path = output / "shards" / "streams-00000.json"
            self.assertTrue(path.exists())
            self.assertFalse((output / "result.json").exists())
            with self.assertRaisesRegex(ValueError, "slice"):
                verified_shard(path, "different")
            self.assertEqual(request.call_count, 3)
            request.side_effect = [clean] * 4
            result = bank_writer.write_bank(spec, output)
            self.assertEqual(result, bank_writer.write_bank(spec, output))
            self.assertEqual(request.call_count, 7)
            self.assertEqual(stage_ids(output), (result["shards"], result["row_ids"]))
            shards, ids = stage_ids(output)
            bundle = tuple(artifact(entry, output) for entry in shards)
            self.assertEqual(located((), tuple(ids), bundle)[1], {"heldout24", "reserved"})
            writer_copy = output / "protection.json"
            saved = writer_copy.read_bytes()
            writer_copy.write_bytes(saved.replace(b"reserved", b"modified"))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                located((), tuple(ids), bundle)
            with self.assertRaisesRegex(ValueError, "protection"):
                bank_writer.write_bank(spec, output)
            writer_copy.write_bytes(saved)
            receipt = path.with_suffix(".receipt")
            original = receipt.read_bytes()
            receipt.unlink()
            with self.assertRaisesRegex(ValueError, "missing shard receipt"):
                stage_ids(output)
            receipt.write_bytes(original)
            path.write_bytes(path.read_bytes().replace(b"[1,2,3]", b"[1,2,4]"))
            with self.assertRaisesRegex(ValueError, "content mismatch"):
                bank_writer.write_bank(spec, output)
            with self.assertRaisesRegex(ValueError, "content mismatch"):
                stage_ids(output)
            path.with_suffix(".receipt").unlink()
            with self.assertRaisesRegex(ValueError, "missing shard receipt"):
                bank_writer.write_bank(spec, output)

    def test_preserves_repository_and_rejects_failed_answers(self) -> None:
        row: Record = {
            "id": "a",
            "source": "swe-rebench",
            "category": "agentic",
            "group": "a",
            "aliases": ["repository:one"],
            "source_key": "issue-1",
            "split": "repository:one",
            "ancestry": "verified",
            "role": "train",
            "thinking": False,
            "token_sha256": identity({"tokens": [1, 2]}),
            "template_sha256": "t",
        }
        item = bank_writer.Item(row, (1, 2), 3, 0.0, 1.0, 42)
        stream = bank_writer.stream_row(
            item, {"stop_type": "eos", "tokens": [5, 6, 7]}, frozenset({7}), "target"
        )
        self.assertEqual(stream["aliases"], ["repository:one", "issue-1"])
        self.assertEqual(record(stream["stream"])["supervised_spans"], [[1, 3]])
        with self.assertRaisesRegex(ValueError, "stop reason"):
            bank_writer.stream_row(
                item, {"stop_type": "error", "tokens": [5]}, frozenset({7}), "target"
            )

    def test_oasst_filters_the_entire_tree(self) -> None:
        self.assertFalse(
            retrain_sources.flagged_tree({"replies": [{"labels": {"pii": {"value": 0.0}}}]})
        )
        for flagged in (
            {"deleted": True},
            {"review_result": False},
            {"labels": {"pii": {"value": 1}}},
            {"labels": {"name": ["pii"], "value": [0.1]}},
            {"detoxify": {"toxicity": 0.8}},
        ):
            self.assertTrue(retrain_sources.flagged_tree({"replies": [{}, {"replies": [flagged]}]}))

    def test_oasst_null_pii_quarantines_only_affected_trees(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trees.jsonl.gz"
            labels = [
                {"pii": None},
                {"pii": {"value": None, "count": 0}},
                {"name": ["pii"], "value": [None]},
                {"name": ["pii"], "value": None},
                {"pii": 1},
                {"pii": 0},
            ]
            with gzip.open(path, "wt") as sink:
                for index, label in enumerate(labels):
                    prompt = {"lang": "en", "text": "Hello", "replies": [{"labels": label}]}
                    sink.write(json.dumps({"message_tree_id": str(index), "prompt": prompt}) + "\n")
            before = OASST2_AMBIGUOUS_PII.get()
            rows = list(retrain_sources.oasst2_trees(path))
            self.assertEqual([row["source_key"] for row in rows], ["5"])
            self.assertEqual(OASST2_AMBIGUOUS_PII.get() - before, 4)

    def test_audited_sources_and_book_lengths(self) -> None:
        source: Record = {
            "kind": "gsm8k",
            "repository": "openai/gsm8k",
            "license": "mit",
            "revision": "740312add88f781978c0658806c59bc2815b9866",
        }
        self.assertIs(retrain_sources.validate_source(source), retrain_sources.gsm8k)
        for key in ("kind", "repository", "license", "revision"):
            with self.assertRaisesRegex(ValueError, "unaudited"):
                retrain_sources.validate_source(source | {key: "invalid"})
        books = [{"text": "x" * 100000, "short_book_title": str(i)} for i in range(64)]
        with patch.object(retrain_sources, "parquet_rows", return_value=books):
            rows = list(retrain_sources.pg19(Path("books")))
            self.assertEqual(rows, list(retrain_sources.pg19(Path("books"))))
        self.assertEqual(len({row["group"] for row in rows}), len(books))
        self.assertEqual(
            {retrain_bank.text_of(row).count("x" * 1000) for row in rows}, {6, 16, 32, 48}
        )


class TestProtectedText(unittest.TestCase):
    def test_glaive_binds_tool_families_for_retraining(self) -> None:
        row: Record = {"source": "glaive", "tools": TOOLS, "messages": HISTORY}
        with patch.object(retrain_sources, "glaive", return_value=[row]):
            adapted = next(retrain_sources.glaive_training(Path("fixture")))
        self.assertEqual(adapted["aliases"], tool_families(TOOLS))
        roles: dict[str, str] = {}
        for role in ("train", "dev"):
            item = adapted | {
                "id": role,
                "group": role,
                "source_key": role,
                "token_sha256": role,
                "role": role,
                "messages": [{"role": "user", "content": role}],
            }
            if role == "train":
                bind_bank_role(item, roles)
            else:
                with self.assertRaisesRegex(ValueError, "crosses"):
                    bind_bank_role(item, roles)

    def test_protection_before_tool_and_thinking_changes(self) -> None:
        row: Record = {
            "id": "a",
            "group": "g",
            "source_key": "one",
            "category": "tools",
            "messages": HISTORY,
            "tools": TOOLS,
        }
        raw: Record = {
            "thinking": {"tools": 1.0},
            "output_caps": {"default": 16},
            "conventions": ["json"],
            "sampled": {"share": 0.0},
        }
        helper = Mock()
        helper.render.side_effect = lambda messages, tools, thinking: (
            "changed" if thinking else "original"
        )
        helper.tokenize.side_effect = lambda rendered: (1,) if rendered == "original" else (2,)
        for key in (
            identity(HISTORY),
            identity({"text": "original"}),
            identity({"tokens": [1]}),
            identity({"text": "changed"}),
        ):
            rejected: Counter[str] = Counter()
            self.assertIsNone(
                retrain_bank.finalize(row, raw, 0, helper, 32, {key}, set(), rejected)
            )
            self.assertEqual(rejected["protected"], 1)
        selected = retrain_bank.finalize(row, raw, 0, helper, 32, set(), set(), Counter())
        self.assertIsNotNone(selected)

    def test_sensitive_tool_definitions_and_arguments(self) -> None:
        rows: tuple[Record, ...] = (
            {"tools": [{"function": {"description": "test@example.org"}}], "messages": []},
            {
                "messages": [
                    {"role": "assistant", "tool_calls": [{"arguments": {"to": "test@example.org"}}]}
                ]
            },
        )
        for row in rows:
            self.assertTrue(retrain_bank.sensitive_text(row))

    def test_commitpack_reserves_transitive_repository_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "repos.jsonl"
            rows = [
                {
                    "repos": repo,
                    "old_contents": "text",
                    "commit": str(i),
                    "old_file": "x.py",
                    "message": "edit",
                    "license": "mit",
                }
                for i, repo in enumerate(("a/repo, B/repo", "b/repo,c/repo", "c/repo,d/repo"))
            ]
            path.write_bytes(b"".join(canonical(row) + b"\n" for row in rows))
            first, second, last = retrain_sources.edit_requests(path)
            self.assertEqual(first["split"], second["split"])
            self.assertEqual(first["aliases"], last["aliases"])
            self.assertEqual(first["aliases"], ["repository:" + name + "/repo" for name in "abcd"])
            for row in (first, second, last):
                for end in ("repository:a/repo", "repository:d/repo"):
                    self.assertIn(end, source_names(row))

    def test_tool_split_preserves_individual_functions(self) -> None:
        def bundle(names: str) -> Record:
            row: Record = {
                "system": json.dumps([{"name": name} for name in names]),
                "conversations": [{"from": "human", "value": names}],
            }
            return next(retrain_sources.sharegpt_tools("hermes", [row]))

        first, reordered, related, other = map(bundle, ("ab", "ba", "bc", "de"))
        self.assertEqual(first["split"], reordered["split"])
        self.assertIn(first["split"], source_names(first))
        self.assertEqual(len(source_names(first) & source_names(related)), 1)
        self.assertFalse(source_names(first) & source_names(other))

    def test_task_matching_ignores_scaffolding_and_retains_individual_turns(self) -> None:
        def texts(source: str, system: str, task: str) -> set[str]:
            return retrain_bank.comparison_texts(
                {
                    "source": source,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": task},
                        {"role": "assistant", "content": ""},
                    ],
                }
            )

        issue = " ".join(str(i) for i in range(60))
        prefix = " ".join(str(i) for i in range(100, 400))
        changed = issue.replace(" 36 ", " altered ")
        saved = ProtectedCode(list(texts("chat", prefix, issue)))
        self.assertTrue(any(saved.matches(t) for t in texts("chat", prefix[::-1], changed)))
        wrapper = prefix + "<issue_description>{}</issue_description>" + prefix
        trace = texts("swe-rebench", prefix, wrapper.format(issue))
        self.assertEqual(trace, {issue})
        saved = ProtectedCode([])
        saved.add(issue)
        self.assertTrue(saved.matches(changed))
        self.assertFalse(saved.matches(prefix))

    def test_fingerprints_cover_raw_and_whitespace_normalized_user_text(self) -> None:
        text = "  How many  apples\nare left? "
        row: Record = {
            "messages": [
                {"role": "system", "content": "ignore"},
                {"role": "user", "content": text},
                {"role": "assistant", "content": "four"},
            ]
        }
        prints = text_fingerprints(row)
        import hashlib

        self.assertIn(hashlib.sha256(text.encode()).hexdigest(), prints)
        self.assertIn(hashlib.sha256("How many apples are left?".encode()).hexdigest(), prints)
        self.assertNotIn(hashlib.sha256(b"ignore").hexdigest(), prints)
        self.assertNotIn(hashlib.sha256(b"four").hexdigest(), prints)

    def test_only_openhands_system_identity_is_exempt_from_contact_filter(self) -> None:
        address = "openhands@all-hands.dev"
        for source, role, text, reject in [
            ("swe-rebench", "system", address, False),
            ("swe-rebench", "system", address + " and another@example.com", True),
            ("swe-rebench", "tool", address, True),
            ("swe-rebench", "user", address, True),
            ("wildchat", "system", address, True),
        ]:
            row: Record = {"source": source, "messages": [{"role": role, "content": text}]}
            self.assertEqual(retrain_bank.sensitive_text(row), reject)

    def test_retrain_files_and_companions_are_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "train.parquet"
            source.write_bytes(b"unapproved test rows")
            repo, license_name, revision, _ = retrain_sources.ADAPTERS["gsm8k"]
            row = {
                "kind": "gsm8k",
                "repository": repo,
                "license": license_name,
                "revision": revision,
                "limit": 10,
                "artifact": reference(Artifact.capture(source)),
            }
            with self.assertRaisesRegex(ValueError, "unapproved training file"):
                list(retrain_bank.candidates({"sources": [row]}, root))
            (root / "tools.json").write_text("[]")
            for kind in ("swe-rebench", "oasst2-trees"):
                with self.assertRaisesRegex(ValueError, "unapproved training companion"):
                    verify_companion(kind, root)

    def test_selection_rejects_hidden_overlap_duplicate_tokens_and_shortages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def save(name: str, value: Record) -> Record:
                path = root / name
                path.write_bytes(canonical(value))
                return reference(Artifact.capture(path))

            gate = save("gate", {"text": "secret question"})
            exclusions = save("protected", {"identities": ["heldout24", "protected"]})
            source = {
                "kind": "nemotron",
                "artifact": gate,
                "limit": 10,
                "repository": "nvidia/Nemotron-Post-Training-Dataset-v2",
                "revision": "5c89e01dd720ae0f4058445ed49c5fb68a03c76e",
                "license": "cc-by-4.0/odc-by rows",
            }
            spec: Record = {
                "schema": "retrain-bank-v1",
                "target": gate,
                "tokenizer": gate,
                "seed": 0,
                "sources": [source],
                "exclusions": [exclusions],
                "gate": [gate],
                "dev_permille": 200,
                "quotas": {"reasoning/*": 1},
                "dev_quotas": {"reasoning/*": 1},
                "thinking": {},
                "sampled": {"share": 1.0, "temperature": 0.7, "top_p": 0.9},
                "output_caps": {"default": 64},
                "conventions": ["native"],
                "maximum_input_tokens": 1024,
            }

            def rows(dev: bool) -> list[str]:
                return [
                    str(i)
                    for i in range(100)
                    if (retrain_bank.bucket(["role", f"nemotron-stem:{i}"], 0) < 200) == dev
                ]

            train, dev = rows(False), rows(True)
            candidates = [
                {
                    "license": "cc-by-4.0",
                    "messages": [
                        {"role": "system", "content": key},
                        {"role": "user", "content": text},
                    ],
                    "category": "stem",
                    "uuid": key,
                }
                for key, text in (
                    (train[0], "SECRET  question"),
                    (train[1], "repeat"),
                    (dev[0], "REPEAT"),
                    (dev[1], "duplicate tokens"),
                    (dev[2], "unique"),
                )
            ]
            with (
                patch.dict(TRAINING_FILES, {"nemotron": {str(gate["sha256"]): "fixture"}}),
                patch.object(retrain_sources, "parquet_rows", return_value=candidates),
                patch.object(retrain_bank, "Tokenizer") as tokenizer,
            ):
                helper = tokenizer.return_value
                helper.template_sha256 = "t"
                helper.render.side_effect = lambda messages, tools, thinking: messages[-1][
                    "content"
                ]
                helper.tokenize.side_effect = lambda value: (1, 2) if value == "repeat" else (2, 3)
                save("select", spec)
                result = retrain_bank.select_retrain(root / "select", root / "out")
                self.assertEqual((result["train"], result["dev"]), (1, 1))
                selected = bank_writer.bank_rows(
                    Artifact.capture(root / "out" / "bank.jsonl"), "train", 0
                )
                self.assertEqual(len(selected), 1)
                protection = artifact(result["protection"], root)
                protection.verify()
                dev_rows = bank_writer.bank_rows(
                    Artifact.capture(root / "out" / "bank.jsonl"), "dev", 0
                )
                self.assertTrue(
                    source_names(dev_rows[0])
                    <= {string(v) for v in sequence(read(protection.path)["identities"])}
                )
                sample = record(selected[0]["sampling"])
                digest = identity({"value": ["sampling-seed", selected[0]["id"]], "seed": 0})
                self.assertEqual(sample["seed"], int(digest[:8], 16) & 0x7FFFFFFF)
                self.assertGreater(int(digest[:8], 16) & 0x7FFFFFFF, 999)
                rejected = record(result["rejected"])
                self.assertEqual(rejected["gate_overlap"], 1)
                self.assertEqual(rejected["duplicate_text"], 1)
                save("select", spec | {"dev_quotas": {"reasoning/*": 2}})
                with self.assertRaisesRegex(ValueError, "unfilled"):
                    retrain_bank.select_retrain(root / "select", root / "short")
                self.assertFalse((root / "short" / "bank.jsonl").exists())
