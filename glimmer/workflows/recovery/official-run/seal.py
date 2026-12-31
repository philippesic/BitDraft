from glimmer_writer.writer import canonical_identity
import json
from glimmer_writer.writer import write_glimmer_bank, WRITER_SCHEMA
from glimmer_writer.replay import locate_glimmer_streams
from bitdraft.io import file_ref, write_json, canonical_json, sha256_file


def seal(out, p, tok, item, answer):
    from glimmer_writer.spec import GLIMMER_EOG_IDS

    target = out / "official-nvfp4.json"
    target.write_bytes(
        canonical_json(
            [s for s in (p.parent / "SHA256SUMS").read_text().splitlines() if p.name + "/" in s]
        )[:-1]
    )
    assert sha256_file(target) == canonical_identity(json.loads(target.read_bytes()))
    protection = write_json(
        out / "exclude.json", dict(schema="bank-protection-v1", identities=["heldout24"])
    )
    row = item.row | dict(
        split="synthetic-42",
        category="general",
        subtype="general",
        aliases=[],
        tools=[],
        convention="native",
        thinking=False,
        reasoning_effort="low",
        source_sha256=canonical_identity(item.row["messages"]),
        source_license="apache-2.0",
        source_revision="synthetic-1",
        license="apache-2.0",
        repository="synthetic/glimmer-pilot",
        revision="synthetic-1",
        protection=file_ref(protection, out),
    )
    bank = out / "prompt.jsonl"
    bank.write_bytes(canonical_json(row))
    spec = write_json(
        out / "writer.json",
        dict(
            schema=WRITER_SCHEMA,
            target=file_ref(target, out),
            target_precision="nvfp4",
            bank=file_ref(bank, out),
            role="train",
            first=0,
            count=1,
            seed=item.seed,
            concurrency=1,
            slot_context=2048,
            shard_records=1,
            decode_consistent=False,
        ),
    )

    class Responses:
        calls = 0

        def tokenizer(self):
            return tok

        def complete(self, request):
            self.calls += 1
            assert (
                request.prompt == item.prompt
                and request.cap == item.cap
                and request.temperature == 0
            )
            return dict(
                tokens=answer,
                stop_type="eos" if answer[-1] in GLIMMER_EOG_IDS else "limit",
                timings={},
            )

    responses = Responses()
    for _ in range(2):
        assert write_glimmer_bank(spec, out / "writer", backend=responses)["status"] == "complete"
    assert responses.calls == 1
    shards = (out / "writer/shards/streams-00000.json",)
    found, _ = locate_glimmer_streams(
        shards, (row["id"],), expected_target_sha256=sha256_file(target)
    )
    stream = found[row["id"]]
    assert tuple(stream.tokens) == item.prompt + tuple(
        v for v in answer if v not in GLIMMER_EOG_IDS
    )
    print(
        "writer verified resume calls",
        responses.calls,
        "stream",
        len(stream.tokens),
        "prompt",
        stream.prompt_tokens,
    )
    return list(stream.tokens)


if __name__ == "__main__":
    from pilot import prepare, p, root
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(dir=root) as tmp:
        seal(Path(tmp), p, *prepare(), [1234, 200008])
