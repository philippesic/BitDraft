import json
import sys
from hashlib import sha256
from pathlib import Path

folder = Path(__file__).resolve().parent
writer = folder.parent / "fast-writer"
run = writer / "runs/pilot01"
seal = (run / "complete.json").read_bytes()
pin = sha256(seal).hexdigest()
receipt = json.loads(seal)
rows = []
for k in sys.argv[1:]:
    path = folder / "verify.log" if k == "v" else writer / f"fw-pilot01{k}.log"
    lines = path.read_text().splitlines()
    assert lines[-1] == "writer complete"

    def entries(prefix, lines=lines):
        return [json.loads(s.split(" ", 1)[1]) for s in lines if s.startswith(prefix + " {")]

    current = entries("record")
    assert [r["status"] for r in current] == {
        "a": ["generated"],
        "b": ["verified", "generated"],
        "v": ["verified", "verified"],
        "c": ["replayed", "replayed"],
    }[k]
    for i, r in enumerate(current):
        assert r["index"] == i and r["prompt"] == [699, 323][i]
        assert r["sampled"] == bool(i) and not r["thinking"]
        kept = r["kept"]
        decisions = kept + int(r["terminal"] is not None)
        assert 0 < kept <= 512 and decisions <= 512
        assert r["counts"] == dict(
            a4=156 * (kept + 1), embedding_rows=r["prompt"] + kept, fc=0, lm_head=decisions
        )
        assert r["dispatch"] == dict(
            fast_pack=156 * (kept + 1), deferred=0, restored=0, tiled_head=decisions
        )
        if i == len(rows):
            rows.append((kept, decisions))
        assert rows[i] == (kept, decisions)
    (session,) = entries("session")
    assert session["sealed"] == (k != "a")
    if k != "a":
        (check,) = entries("verified")
        assert check["complete_sha256"] == pin
        assert check["rows"] == len(receipt["rows"]) == 2
        for j, key in enumerate(["stored", "decisions"]):
            assert check[key] == receipt[key] == sum(row[j] for row in rows)
    print(k, session, rows)
print("complete", pin)
