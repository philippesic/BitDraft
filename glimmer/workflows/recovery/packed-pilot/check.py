import json
import tempfile
from hashlib import sha256
from pathlib import Path

import live
import torch
from safetensors.torch import load

home = Path(__file__).resolve().parent
source = home.parent / "fast-writer/runs/pilot01"
assert __debug__ and not torch.cuda.is_initialized()
assert (
    live.sha256_file(Path(live.__file__))
    == "3fdb0eb7ebf6434d5d536be7a9607cf84a23e15cce1b8e452a2134291fb98753"
)


def checked(path, expected):
    b = path.read_bytes()
    assert sha256(b).hexdigest() == expected
    return b


d = json.loads(
    checked(
        home.parent / "pilot-review/diagnostic.json",
        "561e42a3e23ebacb0ecd02133552f0d92cb50ffd6831092e25c333c89854b991",
    )
)
assert d["training_approved"] is d["isolation_certified"] is d["synthetic"] is False
assert (
    d["plan"]["pins"]["complete"]
    == "f43d77fa7c050e281780ddc4b285b33ca8bcb6f70fad3c138905264620279489"
)
raw_total = packed_total = chunks = 0
with live.store.locked(source, False):
    seal = json.loads(checked(source / "complete.json", d["plan"]["pins"]["complete"]))
    for i, (ref, mode) in enumerate(
        zip(seal["rows"], ["greedy_prefix", "sampled_label_agreement"], strict=True)
    ):
        assert ref["index"] == i
        r, c = ref["files"]
        folder = source / "rows" / f"{i:05d}"
        record = checked(folder / "record.json", r["sha256"])
        meta = json.loads(record)
        assert meta["stream_row"]["stream"]["origin"]["synthetic"] is False
        labels = load(checked(folder / "capture.safetensors", c["sha256"]))
        raw = labels.pop("raw")
        assert raw.dtype == torch.bfloat16 and raw.shape == (
            meta["counts"]["embedding_rows"],
            33280,
        )
        assert sha256(live.capture.raw_bytes(raw)).hexdigest() == meta["raw_sha256"]
        (report,) = d["reports"][mode]
        assert report["meta"]["capture_sha256"] == c["sha256"]
        a = report["codec"]["raw_int8"]
        assert a == d["body"][mode][0]["codec"]["raw_int8"]
        with tempfile.TemporaryDirectory(dir=home) as tmp:
            stage = Path(tmp)
            blocks = live.write_payload(stage, meta, labels, raw)
            assert blocks == (len(raw) + 63) // 64
            assert live.names(stage) == {live.PACKED, live.RECORD, live.LABELS}
            assert (stage / live.RECORD).read_bytes() == record
            restored = load((stage / live.LABELS).read_bytes())
            assert restored.keys() == labels.keys()
            for name, value in labels.items():
                assert restored[name].dtype == value.dtype and torch.equal(restored[name], value)
            packed = checked(stage / live.PACKED, a["sha256"])
            assert len(packed) == a["bytes"] == 33800 * len(raw) + 133152
            restored_raw = live.codec.decode_fused_int8_g128(
                packed, expected_tokens=len(raw), expected_hidden=33280
            )
            assert torch.isfinite(restored_raw).all()
            diff = torch.linalg.vector_norm(
                restored_raw.bfloat16().float() - raw.float()
            ) / torch.linalg.vector_norm(raw.float())
            print(
                mode,
                "positions",
                len(raw),
                "blocks",
                blocks,
                "payload",
                len(packed),
                "relative_l2",
                float(diff),
                "reference",
                a["bf16_rel_l2"],
            )
            assert abs(float(diff) - a["bf16_rel_l2"]) < 1e-5
            raw_total += raw.nbytes
            packed_total += len(packed)
            chunks += blocks
assert not torch.cuda.is_initialized()
print("verified", chunks, raw_total, packed_total)
