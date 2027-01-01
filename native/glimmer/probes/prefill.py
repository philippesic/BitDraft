import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from bitdraft.io import canonical_json, sha256_file
from tools.glimmer_bank import train_lines
from tools.glimmer_capture import CONTEXT, ENV, TAPS
from tools.glimmer_parity import TARGET, TARGET_PIN
from tools.glimmer_review import check_pin, require


def run(panel: Path, binary: Path, output: Path, context: int) -> None:
    check_pin(TARGET, TARGET_PIN)
    output.mkdir(exist_ok=False, parents=True)
    cases = json.loads((panel / "panel.json").read_bytes())["cases"]
    print("helper", sha256_file(binary), flush=True)
    results = {}
    with (
        tempfile.TemporaryDirectory(dir=output) as tmp,
        (output / "native.log").open("wb") as log,
        subprocess.Popen(
            [str(binary), str(TARGET), str(context), "screen"],
            env={**os.environ, **ENV},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
        ) as proc,
    ):
        assert proc.stdout and proc.stdin
        ready = json.loads(proc.stdout.readline())
        require(ready["ready"] and ready["taps"] == TAPS, "capture not ready")
        for case in cases:
            if case["warmup"]:
                continue
            k = case["key"]
            row = json.loads(train_lines(False)[int(k)])
            require(
                row["id"] == case["id"] and row["role"] == "train" and row.get("sampling") is None,
                "panel row",
            )
            folder = Path(tmp) / k
            ref = json.loads((panel / "target-8-q4_0-gpu" / f"{k}.json").read_bytes())
            require(ref["ids"] == case["ids"], "panel tokens")
            tokens = ref["response"]["tokens"]
            req = dict(
                tokens=case["ids"],
                output_cap=len(tokens),
                output=str(folder),
                feature_dtype="float32",
            )
            proc.stdin.write(canonical_json(req))
            proc.stdin.flush()
            require(json.loads(proc.stdout.readline())["status"] == "complete", "capture failed")
            meta = json.loads((folder / "capture.json").read_bytes())
            ids = meta["generated_tokens"]
            if (
                ref["response"]["stop_type"] == "eos"
                and meta["stop_type"] == "eos"
                and tokens[-1] == meta["next_id"]
            ):
                ids.append(meta["next_id"])
            first = next(
                (j for j, (a, b) in enumerate(zip(ids, tokens, strict=False)) if a != b),
                min(len(tokens), len(ids)),
            )
            results[k] = dict(
                common=first, total=len(tokens), match=ids == tokens, settings=meta["settings"]
            )
            print(k, first, len(tokens), ids == tokens, flush=True)
        proc.stdin.close()
        require(proc.wait(timeout=45) == 0, "native shutdown")
    (output / "result.json").write_bytes(canonical_json(results))
    require(all(x["match"] for x in results.values()) and len(results) == 10, "panel divergence")
    print("PREFILL PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--context", type=int, default=CONTEXT)
    args = parser.parse_args()
    run(args.panel, args.binary, args.output, args.context)
