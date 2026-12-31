import argparse
import hashlib
import json
import time
from pathlib import Path

from bitdraft.data.overlap import identities
from bitdraft.data.protection import has_heldout_identity, has_heldout_record_identity
from bitdraft.runtime.server import (
    completion_payload,
    launch_server,
    native_counts,
    port_number,
    request,
    server_argv,
    verify_generation,
)

HOME = Path("artifacts/qwen4")
BIN = HOME / "runtime/build/bin"
ARMS = {"target": "none", "mtp": "draft-mtp", "dflash2": "draft-dflash2"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows_for(bank):
    path = HOME / "eval" / bank
    manifest = json.loads((path.parent / "manifest.json").read_text())
    data = path.read_bytes()
    if digest(data) != manifest["outputs_sha256"][bank]:
        raise ValueError("Changed Qwen4 DEV bank")
    rows = [json.loads(line) for line in data.splitlines()]
    expected = 12 if bank == "smoke.jsonl" else 184
    if len(rows) != expected or len({r["id"] for r in rows}) != expected:
        raise ValueError("Incomplete or duplicated DEV panel")
    for r in rows:
        if (
            r["role"] != "dev"
            or Path(r["id"]).name != r["id"]
            or has_heldout_record_identity(r)
            or has_heldout_identity(identities(r))
        ):
            raise ValueError("Unapproved DEV identity")
    return rows


def tokenize(port, row):
    ids = request(
        port, "tokenize", {"content": row["prompt"], "add_special": False, "parse_special": True}
    )["tokens"]
    payload = (json.dumps(ids, separators=(",", ":")) + "\n").encode()
    if len(ids) != row["input_tokens"] or digest(payload) != row["input_ids_sha256"]:
        raise ValueError(
            f"Tokenizer mismatch {row['id']} native={len(ids)} expected={row['input_tokens']}"
        )
    return ids


def run(args, arm, rows):
    target = Path((HOME / "model/target.path").read_text().strip())
    out = args.out / arm
    out.mkdir(parents=True, exist_ok=False)
    port = port_number()
    argv = server_argv(BIN / "llama-server", target, port, args.context, batch=256)
    argv[argv.index("-ub") + 1] = "128"
    argv[argv.index("--spec-type") + 1] = ARMS[arm]
    argv[argv.index("-lv") + 1] = "4"
    argv += [
        "--fit",
        "off",
        "-ot",
        r"^per_layer_token_embd\.weight$=CPU",
        "--n-cpu-moe",
        str(args.cpu),
    ]
    if arm != "target":
        argv += ["--spec-draft-n-max", str(args.depth or (7 if arm == "dflash2" else 2))]
    if arm == "dflash2":
        argv += ["-md", str(HOME / "baselines/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"), "-ngld", "99"]
    (out / "argv.json").write_text(json.dumps(argv))
    results = {}
    with launch_server(argv, BIN.resolve(), out / "server.log", port, startup_timeout=300):
        if arm == "target":
            failures = []
            for row in rows_for("dev.jsonl"):
                try:
                    tokenize(port, row)
                except ValueError as error:
                    failures.append(str(error))
            (out / "tokenizer.json").write_text(json.dumps(failures))
            print("DEV tokenizer mismatches", len(failures), flush=True)
            if failures:
                raise ValueError(failures[0])
        for row in rows:
            ids = tokenize(port, row)
            payload = completion_payload(ids, args.tokens, 8101)
            start = time.monotonic()
            response = request(port, "completion", payload)
            wall = time.monotonic() - start
            (out / (row["id"] + ".json")).write_text(json.dumps(response))
            verify_generation(response, payload, arm != "target", ARMS[arm])
            counts = native_counts(response, arm != "target")
            tokens = response["tokens"]
            if not tokens or response.get("truncated") or response["tokens_evaluated"] != len(ids):
                raise ValueError("Empty or truncated generation")
            results[row["id"]] = dict(
                stratum=row["stratum"], inputs=len(ids), tokens=tokens, seconds=wall, **counts
            )
            print(arm, row["stratum"], len(ids), len(tokens), counts, flush=True)
        if arm != "target" and not any(r["proposed"] for r in results.values()):
            raise ValueError("Inactive speculation")
    (out / "results.json").write_text(json.dumps(results))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--cpu", type=int, default=15)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--full-smoke", action="store_true")
    args = parser.parse_args()
    if args.arms[0] != "target" or len(set(args.arms)) != len(args.arms):
        parser.error("Run target control first and each arm once")
    if not 0 <= args.cpu <= 40 or args.depth is not None and not 1 <= args.depth <= 7:
        parser.error("Invalid CPU layer count or depth")
    if args.out.exists():
        parser.error("Use a fresh output directory")
    rows = rows_for("smoke.jsonl")
    if not args.full_smoke:
        rows = [
            min((row for row in rows if row["stratum"] == key), key=lambda r: r["input_tokens"])
            for key in ("general", "tools", "thinking-on")
        ]
    if (
        not 1 <= args.tokens <= 128
        or max(r["input_tokens"] for r in rows) + args.tokens > args.context
    ):
        parser.error("Check DEV cap and context size")
    base = None
    failures = []
    for arm in args.arms:
        results = run(args, arm, rows)
        if base is None:
            base = results
        else:
            failures.extend(
                (arm, key) for key in results if results[key]["tokens"] != base[key]["tokens"]
            )
    print("Greedy differences", failures)
    (args.out / "differences.json").write_text(json.dumps(failures))
    if failures:
        raise SystemExit(1)
    print("SCREEN_COMPLETE")


if __name__ == "__main__":
    main()
