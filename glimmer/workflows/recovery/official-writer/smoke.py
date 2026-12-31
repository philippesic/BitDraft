import gc
import sys

import torch
from safetensors.torch import load_file

import fixtures
import inputs
import store
from bitdraft.io import read_json, sha256_file
from capture import Engine
from main import local
from prompts import require


def main(name):
    folder = inputs.HERE / local(name)
    folder.mkdir()
    data = fixtures.example(folder)
    packages = inputs.packages()
    runtime = inputs.runtime()
    prior = inputs.PILOT / "official6/features.pt"
    require(
        sha256_file(prior) == "911d3113e64a0f152bdc8849416b4c769881304dec32f57a320c9342cccf315a",
        "control changed",
    )
    baseline = torch.load(prior, map_location="cpu", weights_only=True)
    engine = Engine("streamed")

    def reuse(head):
        require(head == "streamed", "wrong head")
        return engine

    for features in ("raw", "fused"):
        spec = store.specification(data, runtime, packages, features, "streamed")
        out = folder / features

        def execute(action, factory=reuse, maximum=None):
            return store.run(out, data, spec, action, store.GIB, factory, maximum)

        require(not execute("generate", maximum=1), "unbounded")
        require(
            execute("generate") and execute("generate", None) and execute("verify", None),
            "resume failed",
        )
        require(execute("replay"), "replay failed")
        first = load_file(out / "rows/00000/capture.safetensors")
        require(
            first["tokens"].tolist() == baseline["stream"]
            and torch.equal(first[features], baseline[features]),
            "official6 mismatch",
        )
        print("official6 matched", features, first[features].numel())
    for i in range(len(data.items)):
        a, b = (
            read_json(folder / mode / "rows" / f"{i:05d}" / "record.json")
            for mode in ("raw", "fused")
        )
        require(
            all(a[k] == b[k] for k in ("generated", "raw_sha256", "logits_sha256", "messages")),
            "cross-mode mismatch",
        )
    engine = None
    gc.collect()
    torch.cuda.empty_cache()
    spec = store.specification(data, runtime, packages, "raw", "resident")
    require(
        store.run(folder / "resident", data, spec, "generate", store.GIB, Engine),
        "resident run failed",
    )
    for i in range(len(data.items)):
        a, b = (
            read_json(folder / mode / "rows" / f"{i:05d}" / "record.json")
            for mode in ("raw", "resident")
        )
        require(
            all(a[k] == b[k] for k in ("generated", "raw_sha256", "logits_sha256", "messages")),
            "resident head mismatch",
        )
    print("resident matched", len(data.items))
    print("writer complete")


if __name__ == "__main__":
    main(sys.argv[1])
