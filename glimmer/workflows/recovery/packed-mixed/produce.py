import argparse
import sys
import tempfile
from pathlib import Path

import fixtures
import inputs
import live
import store
from prompts import require

from bitdraft.io import canonical_json, sha256_bytes, sha256_file

HERE = Path(__file__).resolve().parent
SPEC = "4021a854ad1c6643d4831ba089f0868452f7da3345067f33f6d5b75e3af84e5f"
WRITER = "3fdb0eb7ebf6434d5d536be7a9607cf84a23e15cce1b8e452a2134291fb98753"
VALIDATOR = "0f3216806ebeecaaabcc32d6ba894ff692c8a0c13442b64afab201b4da23c9f6"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("plan", "generate", "verify"))
    parser.add_argument("--pin")
    args = parser.parse_args()
    sys.addaudithook(live.guard)
    require(sha256_file(Path(live.__file__)) == WRITER, "writer drift")
    require(sha256_file(Path(live.source.__file__)) == VALIDATOR, "validator drift")
    runtime = inputs.runtime()
    runtime["fixture"] = dict(suite="mixed", sha256=sha256_file(Path(fixtures.__file__)))
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        data = fixtures.example(Path(tmp), 0, 5, mixed=True)
    spec = store.specification(data, runtime, inputs.packages(), "raw", "resident")
    require(
        sha256_bytes(canonical_json(spec)) == SPEC and data.pins["fixture"] is True, "mixed01 only"
    )
    store.log("mixed01", spec=SPEC, prompts=[len(i.prompt) for i in data.items])
    if args.mode == "plan":
        return
    root = HERE / "mixed01"
    require(args.mode == "verify" or not root.exists(), "single fresh pass")
    live.SHORT = SPEC
    binding = live.binding()
    binding["implementation"].update(
        {p.name: sha256_file(p) for p in (Path(__file__), HERE / "run")}
    )
    live.HERE = HERE
    live.binding = lambda: binding
    live.run(root, data, spec, args.mode, pin=args.pin)


if __name__ == "__main__":
    main()
