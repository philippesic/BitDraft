import hashlib
import json
import os
import struct
import sys
from pathlib import Path

from bitdraft.io import sha256_file
from bitdraft.model.gguf_io import open_gguf

assert __debug__
HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "compact"
FIELDS = {"dflash.logit_scale": 0.19611613513818404, "dflash.final_logit_softcapping": 20.0}
PINS = {
    "matched-Q4_K": "6cba597f004e80a093780cfbddce3f9a9e928410793ccf41b1230eb62ca9bbfa",
    "w1a8-Q4_K": "5f6cae81ef23e5de3b08ca03c2b7c8cbeac4f9bf3c94cbeda3951638a80599d7",
    "w1a8-Q6_K": "000f13828d98ef34e59ef99b11a93596ac48a2dd995c3b7ae2da3b99ba48bbc3",
}


def derive(name, pin, out):
    source = BASE / (name + ".gguf")
    destination = out / source.name
    with open_gguf(source) as g, source.open("rb") as stream:
        header = stream.read(g.data_offset)
        modified = bytearray(header)
        for key, value in FIELDS.items():
            field = g.fields[key]
            end = field.offset + len(field.raw_kv)
            assert header[field.offset : end] == bytes(field.raw_kv)
            assert header[end - 4 : end] == struct.pack("<f", value)
            modified[end - 4 : end] = struct.pack("<f", 0)
        count = len(g.tensors)
        assert count == (81 if name.startswith("matched") else 121)
        old, new, payload = hashlib.sha256(header), hashlib.sha256(modified), hashlib.sha256()
        with destination.open("xb") as dst:
            dst.write(modified)
            while chunk := stream.read(8 << 20):
                old.update(chunk)
                new.update(chunk)
                payload.update(chunk)
                dst.write(chunk)
            dst.flush()
            os.fsync(dst.fileno())
    assert old.hexdigest() == pin
    assert sha256_file(destination) == new.hexdigest()
    with open_gguf(destination) as g:
        assert len(g.tensors) == count and g.data_offset == len(header)
        assert all(g.fields[k].contents() == 0.0 for k in FIELDS)
        assert g.fields["dflash.selector_softcap_after_correction"].contents() is False
    return dict(
        source=pin,
        sha256=new.hexdigest(),
        bytes=destination.stat().st_size,
        payload=payload.hexdigest(),
        tensors=count,
        header_bytes=len(header),
    )


if __name__ == "__main__":
    out = HERE / sys.argv[1]
    assert out.resolve().parent == HERE
    out.mkdir()
    files = {k: derive(k, v, out) for k, v in PINS.items()}
    (out / "manifest.json").write_text(json.dumps(files, indent=2) + "\n")
    print(json.dumps(files, indent=2))
