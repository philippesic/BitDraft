import json
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq

r = Path(__file__).resolve().parent.parent
root = r.parent / "sources"
rows = list(map(json.loads, islice((r / "screen-tokenize/review-v1/screen.jsonl").open(), 2)))
key = rows[0]["source_key"].encode()
with (root / "nemotron-if-chat/data/chat_if.jsonl").open("rb") as f:
    a = next(json.loads(line) for line in f if key in line)
b = pq.read_table(
    root / "nemotron-v2/data/chat-00001-of-00012.parquet",
    columns=["uuid", "license"],
    filters=[("uuid", "=", rows[1]["source_key"])],
    use_threads=False,
).to_pylist()
assert len(b) == 1
for src, row in zip([a, b[0]], rows, strict=True):
    assert src["uuid"] == row["source_key"]
    print(
        row["source"], src["license"], row["source_license"], row["input_tokens"], row["output_cap"]
    )
