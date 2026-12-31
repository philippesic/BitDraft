from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from bitdraft.io import file_ref, record, sequence, sha256_file, string, write_json

from .packed import PackedCorpus, read_row
from .replay import (
    STORAGE_MODES,
    compare_glimmer_captures,
    replay_glimmer_pilot,
    verify_glimmer_corpus,
)
from .screen import estimate_storage_budget, plan_glimmer_screen, verify_screen_plan
from .spec import GLIMMER_GGUF_TAPS, GLIMMER_HIDDEN_SIZE, GlimmerGeometry
from .synthetic import (
    SyntheticGlimmerBackend,
    SyntheticGlimmerTokenizer,
    make_synthetic_bank,
    make_synthetic_fc_bundle,
)
from .template import GlimmerTemplateRenderer
from .writer import WRITER_SCHEMA, write_glimmer_bank


def _emit(payload: object) -> int:
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _run_smoke_e2e(work_dir: Path, *, records: int = 16, hidden: int = 256) -> dict[str, object]:
    """Run a self-contained synthetic CPU end-to-end smoke test (screen -> write -> replay -> parity)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    geometry = GlimmerGeometry(hidden_size=hidden, group_size=128)
    tok = SyntheticGlimmerTokenizer()

    target_file = work_dir / "Muse-Glimmer-1.5-30B-NVFP4-synthetic.gguf"
    target_file.write_bytes(b"GLIMMER-SYNTHETIC-NVFP4-TARGET-V1\n")
    target_sha = sha256_file(target_file)
    fc_path = make_synthetic_fc_bundle(work_dir / "synthetic_fc.pt", geometry=geometry)

    bank_path, prot_path = make_synthetic_bank(
        work_dir / "raw_bank" / "bank.jsonl",
        work_dir / "raw_bank" / "protection.json",
        tokenizer=tok,
        n_train=max(records + 8, 24),
        n_dev=4,
        include_heldout_trap=True,
        output_cap=48,
    )

    draw_a = max(2, records // 4)
    draw_b = max(2, records // 4)
    subset_c = min(records, draw_a + draw_b + max(2, records // 4))
    screen_dir = work_dir / "screen"
    plan_glimmer_screen(
        bank_path,
        screen_dir,
        target_sha256=target_sha,
        target_precision="synthetic-nvfp4",
        allow_synthetic_target=True,
        exclusion_paths=[prot_path],
        total_records=records,
        draw_a_count=draw_a,
        draw_b_count=draw_b,
        subset_c_count=subset_c,
        calibration_count=2,
        geometry=geometry,
    )
    screen_check = verify_screen_plan(screen_dir / "screen-plan.json")

    writer_dir = work_dir / "writer_out"
    writer_spec_path = write_json(
        work_dir / "writer-spec.json",
        {
            "schema": WRITER_SCHEMA,
            "target": file_ref(target_file, work_dir),
            "target_precision": "synthetic-nvfp4",
            "allow_synthetic_target": True,
            "bank": file_ref(screen_dir / "draws" / "draw_a.jsonl", work_dir),
            "role": "train",
            "first": 0,
            "count": draw_a,
            "seed": 8101,
            "concurrency": 1,
            "slot_context": 2048,
            "shard_records": max(1, draw_a // 2),
            "context_checkpoints": False,
        },
    )
    backend = SyntheticGlimmerBackend(tok)
    write_res = write_glimmer_bank(writer_spec_path, writer_dir, backend=backend)

    worker_script = Path(__file__).resolve().with_name("synthetic.py")
    shards = [
        file_ref(Path(string(record(s)["path"])), work_dir) for s in sequence(write_res["shards"])
    ]
    ids = sequence(write_res["row_ids"])
    replay_spec_path = write_json(
        work_dir / "replay-spec.json",
        {
            "schema": "glimmer-token-replay-v1",
            "command_prefix": [sys.executable, "-B"],
            "binary": file_ref(worker_script, work_dir),
            "target": file_ref(target_file, work_dir),
            "target_precision": "synthetic-nvfp4",
            "allow_synthetic_target": True,
            "streams": shards,
            "ids": ids,
            "feature_dtype": "float16",
            "context": 2048,
            "chunk": 32,
            "capture_limit_bytes": 512 * 1024 * 1024,
            "strict_greedy": True,
            "taps": list(GLIMMER_GGUF_TAPS),
            "hidden_size": hidden,
            "num_layers": 52,
            "vocab_size": 202048,
            "group_size": 128,
            "device": "cpu",
        },
    )

    f16_dir = work_dir / "replay_fused_f16"
    i8_dir = work_dir / "replay_fused_int8"
    f16_res = replay_glimmer_pilot(
        replay_spec_path, f16_dir, storage_mode="fused_f16", fc_path=fc_path, device="cpu"
    )
    i8_res = replay_glimmer_pilot(
        replay_spec_path,
        i8_dir,
        storage_mode="fused_int8",
        fc_path=fc_path,
        bootstrap_records=max(1, draw_a // 2),
        fit_stride=2,
        device="cpu",
    )
    f16_verify = verify_glimmer_corpus(f16_dir)
    i8_verify = verify_glimmer_corpus(i8_dir)
    parity = compare_glimmer_captures(f16_dir, i8_dir, fc_path=fc_path)
    return {
        "status": "smoke_e2e_ok",
        "screen": screen_check,
        "writer_shards": len(shards),
        "fused_f16": {"records": f16_res["records"], "bytes": f16_verify["feature_bytes"]},
        "fused_int8": {
            "records": i8_res["records"],
            "bytes": i8_verify["feature_bytes"],
            "scale_sha256": i8_res["scale_sha256"],
        },
        "parity": parity,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bitdraft.glimmer.data",
        description="Glimmer NVFP4 generation, five-tap replay/capture, and INT8 storage pilot",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_packed = sub.add_parser(
        "verify-packed", help="Authenticate a synthetic NVFP4 raw INT8 training archive"
    )
    p_packed.add_argument("directory", type=Path)
    p_packed.add_argument("complete_sha256")
    p_budget = sub.add_parser("budget", help="Print storage budget for Glimmer screen sizes")
    p_budget.add_argument("--records", type=int, default=10000)
    p_budget.add_argument("--mean-tokens", type=int, default=2048)
    p_budget.add_argument("--max-tokens", type=int, default=4096)
    p_budget.add_argument("--hidden", type=int, default=GLIMMER_HIDDEN_SIZE)

    p_plan = sub.add_parser("screen-plan", help="Create disjoint Glimmer NVFP4 screen draws")
    p_plan.add_argument("bank", type=Path)
    p_plan.add_argument("output_dir", type=Path)
    p_plan.add_argument("--target", type=Path, required=True)
    p_plan.add_argument("--target-precision", default="nvfp4")
    p_plan.add_argument("--allow-synthetic", action="store_true")
    p_plan.add_argument("--exclusion", type=Path, action="append", default=[])
    p_plan.add_argument("--dev-bank", type=Path, action="append", default=[])
    p_plan.add_argument("--gate-text", type=Path, action="append", default=[])
    p_plan.add_argument("--seed", type=int, default=8101)
    p_plan.add_argument("--total", type=int, default=10000)
    p_plan.add_argument("--draw-a", type=int, default=1000)
    p_plan.add_argument("--draw-b", type=int, default=1000)
    p_plan.add_argument("--subset-c", type=int, default=3000)
    p_plan.add_argument("--calibration", type=int, default=0)
    p_plan.add_argument("--max-total-tokens", type=int, default=4096)

    p_vplan = sub.add_parser("verify-screen", help="Verify a screen-plan.json")
    p_vplan.add_argument("plan_path", type=Path)

    p_write = sub.add_parser("write", help="Run Glimmer NVFP4 token-stream writer")
    p_write.add_argument("spec", type=Path)
    p_write.add_argument("output_dir", type=Path)

    p_replay = sub.add_parser("replay", help="Run Glimmer five-tap replay and INT8/FP16 storage")
    p_replay.add_argument("spec", type=Path)
    p_replay.add_argument("output_dir", type=Path)
    p_replay.add_argument("--storage-mode", choices=sorted(STORAGE_MODES), default="fused_int8")
    p_replay.add_argument("--fc-path", type=Path, default=None)
    p_replay.add_argument("--scale-file", type=Path, default=None)
    p_replay.add_argument("--bootstrap-records", type=int, default=32)
    p_replay.add_argument("--bootstrap-bytes", type=int, default=512 * 1024 * 1024)
    p_replay.add_argument("--fit-stride", type=int, default=4)
    p_replay.add_argument("--chunk-rows", type=int, default=1024)
    p_replay.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p_replay.add_argument("--keep-raw", action="store_true")

    p_vcorp = sub.add_parser("verify-corpus", help="Verify a replayed Glimmer corpus directory")
    p_vcorp.add_argument("corpus_dir", type=Path)

    p_cmp = sub.add_parser("compare-parity", help="Compare reference vs candidate Glimmer captures")
    p_cmp.add_argument("reference_dir", type=Path)
    p_cmp.add_argument("candidate_dir", type=Path)
    p_cmp.add_argument("--fc-path", type=Path, default=None)

    p_tmpl = sub.add_parser(
        "render-template", help="Render a Glimmer prompt using the pinned template"
    )
    p_tmpl.add_argument("--prompt", required=True)
    p_tmpl.add_argument("--reasoning-effort", default="low")

    p_smoke = sub.add_parser("smoke-e2e", help="Run synthetic CPU end-to-end smoke test")
    p_smoke.add_argument("work_dir", type=Path)
    p_smoke.add_argument("--records", type=int, default=16)
    p_smoke.add_argument("--hidden", type=int, default=256)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "verify-packed":
        corpus = PackedCorpus.open(args.directory, args.complete_sha256)
        for folder, pin in corpus.rows:
            read_row(folder, pin)
        return _emit(
            {
                "status": "verified",
                "rows": len(corpus.rows),
                "dataset_sha256": corpus.dataset_sha256,
            }
        )
    if args.cmd == "budget":
        return _emit(
            estimate_storage_budget(
                records=args.records,
                mean_tokens=args.mean_tokens,
                max_tokens=args.max_tokens,
                geometry=GlimmerGeometry(hidden_size=args.hidden),
            )
        )
    if args.cmd == "screen-plan":
        return _emit(
            plan_glimmer_screen(
                args.bank,
                args.output_dir,
                target_sha256=sha256_file(args.target),
                target_precision=args.target_precision,
                target_name=args.target.name,
                allow_synthetic_target=args.allow_synthetic,
                exclusion_paths=args.exclusion,
                dev_bank_paths=args.dev_bank,
                gate_text_paths=args.gate_text,
                seed=args.seed,
                total_records=args.total,
                draw_a_count=args.draw_a,
                draw_b_count=args.draw_b,
                subset_c_count=args.subset_c,
                calibration_count=args.calibration,
                max_total_tokens=args.max_total_tokens,
            )
        )
    if args.cmd == "verify-screen":
        return _emit(verify_screen_plan(args.plan_path))
    if args.cmd == "write":
        return _emit(write_glimmer_bank(args.spec, args.output_dir))
    if args.cmd == "replay":
        return _emit(
            replay_glimmer_pilot(
                args.spec,
                args.output_dir,
                storage_mode=args.storage_mode,
                fc_path=args.fc_path,
                scale_file=args.scale_file,
                bootstrap_records=args.bootstrap_records,
                bootstrap_bytes=args.bootstrap_bytes,
                fit_stride=args.fit_stride,
                chunk_rows=args.chunk_rows,
                device=args.device,
                discard_raw=not args.keep_raw,
            )
        )
    if args.cmd == "verify-corpus":
        return _emit(verify_glimmer_corpus(args.corpus_dir))
    if args.cmd == "compare-parity":
        return _emit(
            compare_glimmer_captures(args.reference_dir, args.candidate_dir, fc_path=args.fc_path)
        )
    if args.cmd == "render-template":
        renderer = GlimmerTemplateRenderer()
        rendered = renderer.render(
            [{"role": "user", "content": args.prompt}],
            reasoning_effort=args.reasoning_effort,
        )
        return _emit(
            {
                "template_sha256": renderer.template_sha256,
                "reasoning_effort": args.reasoning_effort,
                "rendered": rendered,
            }
        )
    if args.cmd == "smoke-e2e":
        return _emit(_run_smoke_e2e(args.work_dir, records=args.records, hidden=args.hidden))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
