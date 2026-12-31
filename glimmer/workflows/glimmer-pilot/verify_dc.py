#!/usr/bin/env python3
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

root = Path.cwd().parents[1]
sys.path.insert(0, str(root))
from bitdraft.runtime.server import (
    completion_payload,
    launch_server,
    native_counts,
    port_number,
    request,
)

CASES = dict(
    code="Write a Python generator that merges several sorted iterators lazily using a heap. Include tests for duplicate values and empty iterators.",
    prose="Explain how to choose between a train and a rental car for a week in Norway. Include a concrete example and caveats.",
    math="Find the number of positive integer pairs x,y with x squared plus 3 times y squared equal to 196. Show your steps.",
    code2="In Rust, implement a bounded queue using a circular buffer and include a small unit test. Explain the ownership choices.",
    long="Review the following audit log. Describe how the faults cluster and propose a recovery plan. Quote relevant entries.\n"
    + "".join(
        f"event {i} queue {i % 4} delay {i * 11 % 97}ms status {'failure' if i % 13 == 0 else 'ok'}\n"
        for i in range(130)
    ),
)


def parse_dc_lines(log_path: Path) -> dict:
    text = log_path.read_text(errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if "bitdraft_dc" in ln]
    summary = [ln for ln in lines if "bitdraft_dc_summary" in ln]
    dispatches = [ln for ln in lines if "bitdraft_dc dispatch=" in ln]
    init = [ln for ln in lines if "bitdraft_dc limit=" in ln]
    return {
        "total_lines": len(lines),
        "init": init,
        "dispatches": dispatches,
        "summary": summary,
    }


def run_suite(
    suite_dir: Path,
    binary: Path,
    depths: list[int],
    dc_limit: int,
    split_kv: int,
    ctx: int = 4096,
) -> dict:
    model = next(Path.cwd().glob("*IQ3_XXS.gguf"))
    draft = next(Path.cwd().glob("dflash*.gguf"))
    cases = dict(CASES)
    if ctx == 16384:
        cases = {
            "long": cases["long"].replace(
                "event 0 ",
                "".join(
                    f"event {i} queue {i % 4} delay {i * 11 % 97}ms status ok\n"
                    for i in range(130, 925)
                )
                + "event 0 ",
            )
        }

    results = {}
    for depth in depths:
        out = suite_dir / str(depth)
        out.mkdir(parents=True, exist_ok=True)
        port = port_number()
        opts = [
            str(binary),
            "-m",
            str(model),
            "-ngl",
            "99",
            "--fit",
            "off",
            "-c",
            str(ctx),
            "-b",
            "512",
            "-ub",
            "256",
            "-np",
            "1",
            "-fa",
            "on",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--cache-ram",
            "0",
            "--no-webui",
            "--no-warmup",
            "--jinja",
            "--spec-type",
            "draft-dflash" if depth else "none",
        ]
        if depth:
            opts += ["-md", str(draft), "-ngld", "99", "--spec-draft-n-max", str(depth)]
        env_prefix = [
            "/usr/bin/env",
            f"GGML_CUDA_DECODE_CONSISTENT={dc_limit}",
            f"GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV={split_kv}",
        ]
        cmd = env_prefix + opts
        (out / "argv.json").write_text(json.dumps(cmd))
        depth_cases = {}
        with launch_server(cmd, binary.parent, out / "server.log", port):
            mem = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
            ).strip()
            for key, msg in [("warm", "Return a numbered list of programming languages."), *cases.items()]:
                prompt = request(
                    port,
                    "apply-template",
                    dict(messages=[dict(role="user", content=msg)], reasoning_effort="low"),
                )["prompt"]
                ids = request(
                    port, "tokenize", dict(content=prompt, parse_special=True, add_special=True)
                )["tokens"]
                if len(ids) > ctx - 160 and ctx == 16384:
                    ids = ids[:150] + ids[-(ctx - 400) :]
                assert 0 < len(ids) <= ctx - 160
                payload = completion_payload(ids, 32 if key == "warm" else 160, 8101)
                start = time.monotonic()
                r = request(port, "completion", payload)
                wall = time.monotonic() - start
                (out / f"{key}.json").write_text(json.dumps(dict(ids=ids, wall=wall, response=r)))
                assert (
                    r["tokens"]
                    and not r["truncated"]
                    and r["tokens_evaluated"] == len(ids)
                    and r["generation_settings"]["temperature"] == 0
                )
                c = native_counts(r, bool(depth))
                if depth and not c["proposed"]:
                    raise ValueError(f"No proposals for depth={depth} key={key}")
                depth_cases[key] = {
                    "prompt_n": len(ids),
                    "gen_n": len(r["tokens"]),
                    "wall_s": wall,
                    "prompt_ms": r["timings"]["prompt_ms"],
                    "predicted_ms": r["timings"]["predicted_ms"],
                    "predicted_per_second": r["timings"]["predicted_per_second"],
                    "counts": c,
                    "tokens": r["tokens"],
                }
                print(
                    suite_dir.name,
                    depth,
                    key,
                    len(ids),
                    len(r["tokens"]),
                    round(wall, 4),
                    round(r["timings"]["predicted_per_second"], 2),
                    c,
                    flush=True,
                )
        time.sleep(0.15)
        dc_info = parse_dc_lines(out / "server.log")
        non_warm = [v for k, v in depth_cases.items() if k != "warm"]
        total_tok = sum(v["gen_n"] for v in non_warm)
        total_wall = sum(v["wall_s"] for v in non_warm)
        total_pred_n = sum(v["gen_n"] - 1 for v in non_warm)
        total_pred_ms = sum(v["predicted_ms"] for v in non_warm)
        total_prop = sum(v["counts"]["proposed"] for v in non_warm)
        total_acc = sum(v["counts"]["accepted"] for v in non_warm)
        results[str(depth)] = {
            "mem_mib": int(mem),
            "complete_req_tps": total_tok / total_wall,
            "decode_tps": total_pred_n / (total_pred_ms / 1000.0),
            "total_wall_s": total_wall,
            "total_proposed": total_prop,
            "total_accepted": total_acc,
            "dc_markers": dc_info,
            "cases": {
                k: {kk: vv for kk, vv in v.items() if kk != "tokens"}
                for k, v in depth_cases.items()
            },
            "_tokens": {k: v["tokens"] for k, v in depth_cases.items()},
        }
        print(
            f"SUMMARY {suite_dir.name} d={depth} e2e={total_tok/total_wall:.2f} decode={total_pred_n/(total_pred_ms/1000.0):.2f} "
            f"prop={total_prop} acc={total_acc} mem={mem} dc_lines={dc_info['total_lines']} summary={dc_info['summary']}",
            flush=True,
        )

    base_tokens = results["0"]["_tokens"]
    for d_str, entry in results.items():
        mismatches = {}
        exact = 0
        for k, toks in entry["_tokens"].items():
            ref = base_tokens[k]
            if toks == ref:
                exact += 1
            else:
                first_diff = next((i for i, (a, b) in enumerate(zip(toks, ref)) if a != b), min(len(toks), len(ref)))
                mismatches[k] = {
                    "first_diff": first_diff,
                    "got": toks[first_diff] if first_diff < len(toks) else None,
                    "ref": ref[first_diff] if first_diff < len(ref) else None,
                }
        entry["exact_matches"] = f"{exact}/{len(base_tokens)}"
        entry["mismatches"] = mismatches
        del entry["_tokens"]
        print(f"PARITY {suite_dir.name} d={d_str} vs d=0: {entry['exact_matches']} mismatches={mismatches}", flush=True)

    (suite_dir / "summary.json").write_text(json.dumps(results, indent=2))
    return results


def main() -> None:
    mode = sys.argv[1]
    suite_dir = Path(sys.argv[2])
    dc_limit = int(sys.argv[3])
    split_kv = int(sys.argv[4])
    ctx = int(sys.argv[5])
    depths = [int(x) for x in sys.argv[6:]]
    binary = (
        root / "artifacts/qwen4/runtime-dc/build/bin/llama-server"
        if mode == "dc"
        else root / "artifacts/qwen4/runtime/build/bin/llama-server"
    )
    run_suite(suite_dir, binary, depths, dc_limit, split_kv, ctx)
    print("VERIFY_DC_COMPLETE")


if __name__ == "__main__":
    main()
