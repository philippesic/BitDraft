from pathlib import Path

root = Path(__file__).resolve().parent
src = root.parent / "synthetic-step1.gguf"
with src.open("rb") as f:
    header = f.read(14 << 20)
for label, pin in (
    ("tables", b"b26a7d6ae2f24b054c6abb73b943d22213a49a634392e4c089d488bd3ad9395f"),
    ("source", b"04dbe552e48b72f8039b7ef84b02493a2f58b89ef75f9b8467e3544e80792f71"),
):
    assert header.count(pin) == 1
    with (root / (label + ".gguf")).open("xb") as f:
        f.write(header.replace(pin, b"0" * 64))
        f.truncate(src.stat().st_size)
