import json
import sys
from hashlib import sha256
from pathlib import Path

import torch
from source_rows import reopen

root = Path("../fast-writer/synthetic/mixed01").resolve()
plan = Path("../reviewed-projection/plan.json").read_bytes()
assert (
    sha256(plan).hexdigest() == "837e1c971775f672ffa850da85d2f75f61a80d9f80f38c36c0edda3fe20e009b"
)
ex = reopen(root, json.loads(plan)["mixed01"][3], True)
assert ex.meta["mode"] == "greedy_prefix" and 2060 in ex.anchors
print("verified", ex.meta["raw_sha256"], ex.meta["tokens_sha256"], file=sys.stderr)
sys.stdout.buffer.write(ex.tokens.int().numpy().tobytes())
sys.stdout.buffer.write(ex.raw.view(torch.uint16).numpy().tobytes())
