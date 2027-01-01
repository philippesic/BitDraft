import argparse
import importlib
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from bitdraft.eval.metrics import (
    reconcile,
    relative_speed,
    server_seconds,
    totals,
    verify_completion,
)
from bitdraft.glimmer.data.spec import GLIMMER_EOG_IDS, GLIMMER_VOCAB_SIZE
from bitdraft.glimmer.data.template import GlimmerTemplateRenderer, NativeGlimmerTokenizer
from bitdraft.glimmer.data.writer import prepare_glimmer_item
from bitdraft.io import integer, record, sha256_bytes
from tools.glimmer_parity import TARGET_PIN

serving = importlib.import_module("native.glimmer.probes.serving")

live = serving.live
ROOT = Path("artifacts/glimmer")
BANK = ROOT / "bank-v2"
SCREEN = BANK / "qualified/screen-1000.jsonl"
PIN = "856af0db985daf441afa27bc4f7ca85c3a236d76d9a24e4b27ca70b93c0dc370"
LIB = (ROOT / "serving/consistent/build/bin").resolve()
LOADER = serving.R / "compact-down/lib"
WARM = 21
INDICES = (1, 6, 7, 11, 15, 16, 50, 51, 73, 75)
SETTING = "-8-q4_0-gpu"
Row = dict[str, Any]


def panel(answer: int = 128) -> list[Row]:
    if answer not in (128, 384):
        raise ValueError("unsupported reply cap")
    data = SCREEN.read_bytes()
    if sha256_bytes(data) != PIN:
        raise ValueError("unexpected TRAIN screen digest")
    lines = data.splitlines()
    cases = []
    with (
        tempfile.TemporaryDirectory() as tmp,
        NativeGlimmerTokenizer(
            BANK / "tokenize-v2",
            live.target,
            Path(tmp) / "tokenizer.log",
            GlimmerTemplateRenderer(),
        ) as tokenizer,
    ):
        for index in (WARM, *INDICES):
            row = json.loads(lines[index])
            item = prepare_glimmer_item(row, tokenizer, 8101)
            cap = 24 if index == WARM else answer
            if (
                row["order"] != index
                or item.temperature
                or cap > item.cap
                or len(item.prompt) + cap > 8192
            ):
                raise ValueError(f"unexpected panel row {index}")
            cases.append(
                dict(
                    index=index,
                    key=f"{index:06d}",
                    warmup=index == WARM,
                    id=row["id"],
                    category=row["category"],
                    subtype=row["subtype"],
                    thinking=row["thinking"],
                    input_tokens=len(item.prompt),
                    ids=list(item.prompt),
                    cap=cap,
                )
            )
    return cases


def teacher_comparison(root: Path, case: Row, response: Row) -> Row:
    path = root / case["key"] / "row.json"
    if not path.is_file():
        return dict(status="missing")
    data = path.read_bytes()
    receipt = path.with_suffix(".sha256")
    if receipt.exists() and receipt.read_text().strip() != sha256_bytes(data):
        raise ValueError(f"{path} teacher digest differs")
    row = json.loads(data)
    identity = dict(
        id=case["id"], order=case["index"], role="train", target=TARGET_PIN, sampling=None
    )
    if any(row.get(k, v) != v for k, v in identity.items()):
        raise ValueError(f"{path} teacher identity differs")
    teacher = row["generated_tokens"]
    if not isinstance(teacher, list) or any(
        not 0 <= integer(t) < GLIMMER_VOCAB_SIZE for t in teacher
    ):
        raise ValueError(f"invalid teacher IDs in {path}")
    if "input_tokens" in row and row["input_tokens"] != case["ids"] + teacher:
        raise ValueError(f"{path} teacher sequence differs")
    tokens = response["tokens"]
    terminal = None
    if response["stop_type"] == "eos" and tokens[-1] in GLIMMER_EOG_IDS:
        terminal = tokens[-1]
        tokens = tokens[:-1]
    n = min(len(teacher), len(tokens))
    common = next((i for i in range(n) if tokens[i] != teacher[i]), n)
    if common < n:
        status = "mismatch"
    elif len(tokens) < len(teacher):
        status = "prefix" if response["stop_type"] == "limit" else "mismatch"
    elif len(teacher) < len(tokens):
        status = "mismatch" if row.get("stop_type") == "eos" else "short_teacher"
    elif terminal is not None and row.get("next_id", terminal) != terminal:
        status = "mismatch"
    else:
        status = "equal"
    return dict(
        status=status,
        common_prefix=common,
        teacher_tokens=len(teacher),
        http_tokens=len(tokens),
        teacher_stop=row.get("stop_type"),
        http_stop=response["stop_type"],
        http_terminal=terminal,
        teacher_next=row.get("next_id"),
    )


def placement(folder: Path, log: str, export: Path | None) -> Row:
    arm = folder.name.split("-")[0]
    argv = live.load(folder / "argv.json")
    port = int(argv[argv.index("--port") + 1])
    if argv != serving.command(folder.name, LIB, LOADER, port, export):
        raise ValueError(f"{arm} launch command differs")
    mapped = {
        Path(line.split()[-1])
        for line in (folder / "library-maps.txt").read_text().splitlines()
        if "/" in line
    }
    models = {Path(argv[argv.index(k) + 1]) for k in ("-m", "-md") if k in argv}
    libraries = {LOADER / "libllama.so.1", (LIB / "libggml-cuda.so").resolve()}
    if not (models | libraries) <= mapped:
        raise ValueError(f"{arm} mapped runtime or model differs")
    layers = re.findall(r"offloaded (\d+/\d+) layers to GPU", log)
    buffers = [float(x) for x in re.findall(r"CUDA0 model buffer size = +([\d.]+) MiB", log)]
    cpu = [float(x) for x in re.findall(r"CPU_Mapped model buffer size = +([\d.]+) MiB", log)]
    expected = ["53/53"]
    if arm != "target":
        expected.append(f"{serving.MATCHED_LAYERS.get(arm, 6)}/6")
    if (
        layers != expected
        or len(buffers) != len(layers)
        or len(cpu) < len(layers)
        or (
            arm != "target"
            and ("n_max=3," not in log or "DFlash target features via device buffer" not in log)
        )
        or ("draft-dflash2" in log) != (arm != "target")
        or (arm in ("down", *serving.EXPORT_ARMS) and "profile=dflash2_ffn14_q4k_down" not in log)
        or "n_slots = 1, n_ctx_slot = 8192" not in log
        or "bitdraft_dc limit=32 split_kv_cap=8" not in log
        or "K (q4_0)" not in log
        or "V (q4_0)" not in log
    ):
        raise ValueError(f"{arm} unexpected placement or runtime")
    minimum = live.headroom(folder)
    if minimum < 128 or live.load(folder / "release.json") != dict(reaped=True, returncode=0):
        raise ValueError(f"{arm} memory or server release failure")
    return dict(
        offloaded_layers=layers,
        target_cuda_mib=buffers[0],
        target_cpu_mapped_mib=cpu[0],
        draft_cpu_mapped_mib=round(sum(cpu[1:]), 2),
        draft_cuda_mib=buffers[1] if arm != "target" else 0,
        idle_free_mib=live.load(folder / "idle.json"),
        min_free_mib=minimum,
        resident_used_mib=int((folder / "resident-memory.txt").read_text()),
    )


def measure(folder: Path, cases: list[Row]) -> list[Row]:
    draft = not folder.name.startswith("target-")
    if draft:
        serving.compare(folder, [case["key"] for case in cases])
    requests = []
    responses = []
    for case in cases:
        saved = live.load(folder / (case["key"] + ".json"))
        response = saved["response"]
        responses.append(response)
        if saved["ids"] != case["ids"]:
            raise ValueError(f"{case['key']} prompt differs from TRAIN")
        payload = live.completion_payload(case["ids"], case["cap"], 8101)
        counts = verify_completion(response, payload, draft, "draft-dflash")
        if draft and not counts["proposed"] and len(response["tokens"]) > 1:
            raise ValueError(f"{folder.name}/{case['key']} no draft proposals")
        if case["warmup"]:
            continue
        wall = saved["wall"]
        tokens = len(response["tokens"])
        requests.append(
            dict(
                index=case["index"],
                category=case["category"],
                thinking=case["thinking"],
                scenario="thinking" if case["thinking"] else case["category"],
                input_tokens=len(saved["ids"]),
                tokens=tokens,
                stop_type=response["stop_type"],
                wall_seconds=wall,
                tokens_per_second=tokens / wall,
                native=counts,
                correct=True,
                **server_seconds([response]),
            )
        )
    if draft:
        rounds = reconcile((folder / "server.log").read_text(), responses, warmups=1)
        for row, count in zip(requests, rounds, strict=True):
            row["verification_rounds"] = count
    return requests


def complete(port: int, folder: Path, case: Row) -> Row:
    ids = case["ids"]
    payload = live.completion_payload(ids, case["cap"], 8101)
    start = time.perf_counter()
    response = live.request(port, "completion", payload, timeout=165)
    row = dict(ids=ids, response=response, wall=time.perf_counter() - start)
    live.save(folder / (case["key"] + ".json"), row)
    return row


def run_arm(folder: Path, cases: list[Row], export: Path | None) -> None:
    with serving.server(folder, LIB, LOADER, export) as (port, free):
        for case in cases:
            row = complete(port, folder, case)
            live.stats(folder, case["key"], port)
            counts = live.native_counts(row["response"], not folder.name.startswith("target-"))
            print(
                folder.name,
                case["key"],
                case["category"],
                case["input_tokens"],
                len(row["response"]["tokens"]),
                round(row["wall"], 3),
                counts,
                free(),
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TRAIN-only greedy HTTP panel, 8K Q4_0 KV, depth 3. Use a fresh run name inside jobwatch.",
        epilog="Run .venv/bin/python -Bu native/glimmer/probes/panel.py real01 [--export PATH.gguf] "
        "from the repo root. The 24-token warmup is excluded. Replies default to a 128-token cap. "
        "All draft IDs, text and stops must match target. Teacher prefixes are diagnostic. "
        "Replay with --audit real01 after more teacher rows arrive. Results under artifacts/glimmer/serving/RUN.",
    )
    parser.add_argument("run", nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="verify and list TRAIN inputs on CPU")
    mode.add_argument("--audit", action="store_true", help="recompute on CPU without writing files")
    mode.add_argument(
        "--export", type=Path, help="add a compatible five-layer export with Dev placement"
    )
    parser.add_argument("--teacher", type=Path, default=ROOT / "night/dev")
    parser.add_argument("--placements", nargs="+", choices=serving.EXPORT_ARMS)
    parser.add_argument("--extra-matched", action="store_true")
    parser.add_argument("--answer", type=int, choices=(128, 384), default=128)
    parser.add_argument("--reverse", action="store_true")
    opts = parser.parse_args()
    if opts.placements and (not opts.export or len(opts.placements) != len(set(opts.placements))):
        parser.error("give distinct placements with --export")
    if not opts.plan and (not opts.run or Path(opts.run).name != opts.run or opts.run == ".."):
        parser.error("choose a run name")
    out = ROOT / "serving" / (opts.run or "")
    manifest = out / "panel.json"
    if opts.audit:
        saved = live.load(manifest)
        opts.answer = saved.get("answer", 128)
    cases = panel(opts.answer)
    for case in cases:
        print(
            "TRAIN",
            case["index"],
            case["category"],
            case["subtype"],
            case["input_tokens"],
            case["cap"],
            "warmup" if case["warmup"] else "",
        )
    if opts.plan:
        return
    if opts.audit:
        if saved["cases"] != cases or saved["screen_sha256"] != PIN:
            raise ValueError("panel differs from pinned TRAIN rows")
        opts.reverse = saved.get("reverse", False)
        opts.extra_matched = saved.get("extra_matched", False)
        export = Path(saved["export"]) if saved["export"] else None
        placements = saved.get("placements", ["custom"] if export else [])
        if (
            not isinstance(placements, list)
            or any(name not in serving.EXPORT_ARMS for name in placements)
            or bool(placements) != bool(export)
            or len(placements) != len(set(placements))
        ):
            raise ValueError("invalid saved placements")
    else:
        export = opts.export.resolve(strict=True) if opts.export else None
        placements = opts.placements or (["custom"] if export else [])
        out.mkdir(mode=0o700)
        live.save(
            manifest,
            dict(
                role="train",
                reverse=opts.reverse,
                extra_matched=opts.extra_matched,
                answer=opts.answer,
                screen_sha256=PIN,
                cases=cases,
                export=str(export) if export else None,
                placements=placements,
            ),
        )
        serving.p.END = time.time() + 1040
    results: dict[str, Row] = {}
    drafts = ["down", "matched"]
    if opts.extra_matched:
        drafts.append("matched3")
    drafts.extend(placements)
    if opts.reverse:
        drafts.reverse()
    for step, arm in enumerate(["target", *drafts], 1):
        folder = out / (arm + SETTING)
        if not opts.audit:
            run_arm(folder, cases, export)
        rows = measure(folder, cases)
        device = placement(folder, (folder / "server.log").read_text(), export)
        scenarios = {
            name: totals([r for r in rows if r["scenario"] == name])
            for name in sorted({r["scenario"] for r in rows})
        }
        results[arm] = dict(
            requests=rows, placement=device, totals=totals(rows), scenarios=scenarios
        )
        print(f"step={step}", arm, device, results[arm]["totals"])
    teacher = {
        case["key"]: teacher_comparison(
            opts.teacher,
            case,
            live.load(out / ("target" + SETTING) / (case["key"] + ".json"))["response"],
        )
        for case in cases
        if not case["warmup"]
    }
    speeds = relative_speed({k: v["totals"] for k, v in results.items()}, paired_control="matched")
    summary = dict(
        role="train",
        teacher_root=str(opts.teacher),
        teacher=teacher,
        arms=results,
        comparison=speeds,
    )
    if not opts.audit:
        live.save(out / "results.json", summary)
    print("teacher", json.dumps(teacher, sort_keys=True))
    print("vs matched", {name: record(row)["speed_vs_matched"] for name, row in speeds.items()})
    if any(v["status"] not in ("equal", "prefix") for v in teacher.values()):
        raise ValueError("missing or divergent teacher prefix")
    print("PANEL_DONE")


if __name__ == "__main__":
    main()
