import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / "screen-audit"))
import audit

targets = [
    (
        "PolarSeeker/OpenSeeker-v1-Data",
        "5970e581dc1548f37d846a1955cb8b651d2b657e",
        "openseeker_v1_data.jsonl",
        "trajectory",
    ),
    (
        "yzxjb/HyWe-Search-SFT-Data",
        "d1300061f10aa0d095211cc65e5bb0e6d8ff74a8",
        "train_aquila_v2_multiturn_128k.jsonl",
        "messages",
    ),
]
out = {}
for repo, rev, file, field in targets:
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}"
    limit = 8 * 1024 * 1024
    with urlopen(Request(url, headers={"Range": f"bytes=0-{limit - 1}"}), timeout=20) as f:
        assert f.status == 206 and f.headers["Content-Range"].startswith(f"bytes 0-{limit - 1}/")
        data = f.read(limit)
        assert len(data) == limit
    spans = Counter()
    openings = Counter()
    for line in data.split(b"\n")[:-1]:
        head = line[:65536].decode("utf-8", "ignore")
        start = re.search(r'"' + field + r'"\s*:\s*\[\s*', head)
        assert start
        first, _ = json.JSONDecoder().raw_decode(head, start.end())
        assert first["role"] == "system"
        content = first["content"]
        words = audit.words(content)
        assert len(words) >= 24
        spans[audit.digest(" ".join(words[:24]))] += 1
        openings[audit.digest(content)] += 1
    out[repo] = dict(
        revision=rev,
        file=file,
        bytes=limit,
        range_sha256=hashlib.sha256(data).hexdigest(),
        rows=spans.total(),
        distinct_systems=len(openings),
        initial_24=spans,
    )
print(out)
p = D / "openings.json"
if p.exists():
    assert json.loads(p.read_bytes()) == out
else:
    with p.open("x") as f:
        json.dump(out, f, sort_keys=True, indent=2)
        f.write("\n")
