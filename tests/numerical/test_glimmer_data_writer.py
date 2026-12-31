from __future__ import annotations

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import torch

from bitdraft.glimmer.data.codec import (
    CODEC_FILENAME,
    ChannelScaleAccumulator,
    StreamingFusedInt8Writer,
    decode_fused_int8_g128,
    encode_fused_int8_g128,
    encoded_byte_size,
)
from bitdraft.glimmer.data.replay import (
    REPLAY_SCHEMA,
    compare_glimmer_captures,
    replay_glimmer_pilot,
    verify_glimmer_corpus,
)
from bitdraft.glimmer.data.screen import (
    estimate_storage_budget,
    plan_glimmer_screen,
    verify_screen_plan,
)
from bitdraft.glimmer.data.spec import (
    FORBIDDEN_DEV_TARGET_SHA256S,
    GLIMMER_GGUF_TAPS,
    GLIMMER_HF_TARGET_LAYER_IDS,
    GLIMMER_HIDDEN_SIZE,
    GLIMMER_SPECIAL_TOKENS,
    GLIMMER_TEMPLATE_SHA256,
    GlimmerGeometry,
    gguf_to_hf_taps,
    hf_to_gguf_taps,
    validate_glimmer_taps,
    validate_non_iq3_target,
)
from bitdraft.glimmer.data.synthetic import (
    SyntheticGlimmerBackend,
    SyntheticGlimmerTokenizer,
    make_synthetic_bank,
    make_synthetic_fc_bundle,
)
from bitdraft.glimmer.data.template import (
    GlimmerTemplateRenderer,
    parse_glimmer_assistant_completion,
    validate_glimmer_answer_tokens,
)
from bitdraft.glimmer.data.writer import WRITER_SCHEMA, write_glimmer_bank
from bitdraft.io import Record, file_ref, integer, number, record, sequence, sha256_file, write_json

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKER_ENTRY = REPO_ROOT / "bitdraft/glimmer/data/synthetic.py"


def _make_target(tmp_path: Path, name: str = "Muse-Glimmer-1.5-30B-NVFP4-synth.gguf") -> Path:
    path = tmp_path / name
    path.write_bytes(f"SYNTHETIC-TARGET:{name}\n".encode())
    return path


def _write_replay_spec(
    work_dir: Path,
    *,
    target: Path,
    shards: list[dict[str, object]],
    ids: list[str],
    hidden: int = 256,
    taps: tuple[int, ...] = GLIMMER_GGUF_TAPS,
    strict_greedy: bool = True,
    extra_worker_args: list[str] | None = None,
) -> Path:
    prefix = [sys.executable, "-B"]
    spec: dict[str, object] = {
        "schema": REPLAY_SCHEMA,
        "command_prefix": prefix,
        "binary": file_ref(WORKER_ENTRY, work_dir),
        "target": file_ref(target, work_dir),
        "target_precision": "synthetic-nvfp4",
        "allow_synthetic_target": True,
        "streams": [file_ref(Path(str(s["path"])), work_dir) for s in shards],
        "ids": ids,
        "feature_dtype": "float16",
        "context": 2048,
        "chunk": 32,
        "capture_limit_bytes": 512 * 1024 * 1024,
        "strict_greedy": strict_greedy,
        "taps": list(taps),
        "hidden_size": hidden,
        "num_layers": 52,
        "vocab_size": 202048,
        "group_size": 128,
        "device": "cpu",
    }
    if extra_worker_args:
        # Wrap worker with extra CLI args via a tiny temp launcher in work_dir.
        work_dir.mkdir(parents=True, exist_ok=True)
        wrapper = work_dir / "capture_wrapper.py"
        wrapper.write_text(
            f"import sys, subprocess\n"
            f"sys.exit(subprocess.call([{sys.executable!r}, '-B', '-m', 'bitdraft.glimmer.data.synthetic', *sys.argv[1:], *{extra_worker_args!r}]))\n",
            encoding="utf-8",
        )
        spec["binary"] = file_ref(wrapper, work_dir)
    return write_json(work_dir / "replay-spec.json", spec)


def test_layer_offsets_and_geometry_invariants() -> None:
    assert hf_to_gguf_taps(GLIMMER_HF_TARGET_LAYER_IDS) == (2, 14, 26, 38, 50)
    assert gguf_to_hf_taps(GLIMMER_GGUF_TAPS) == (1, 13, 25, 37, 49)
    assert validate_glimmer_taps([2, 14, 26, 38, 50]) == (2, 14, 26, 38, 50)

    # Off-by-one HF taps MUST be rejected loudly.
    with pytest.raises(ValueError, match="off-by-one"):
        validate_glimmer_taps([1, 13, 25, 37, 49])

    geom = GlimmerGeometry()
    assert geom.hidden_size == 6656
    assert geom.concat_width == 33280
    assert geom.hidden_size % geom.group_size == 0
    assert geom.concat_width % geom.group_size == 0

    with pytest.raises(ValueError, match="disagree"):
        GlimmerGeometry(hf_taps=(1, 13, 25, 37, 49), gguf_taps=(1, 13, 25, 37, 49))


def test_anti_iq3_target_guards(tmp_path: Path) -> None:
    for digest in FORBIDDEN_DEV_TARGET_SHA256S:
        with pytest.raises(ValueError, match="development-only IQ3/IQ2"):
            validate_non_iq3_target(target_sha256=digest, target_precision="nvfp4")

    for bad_name in (
        "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
        "Muse-Glimmer-1.5-30B-IQ3_S.gguf",
        "model-iq2_xs.gguf",
        "model-iq1_s.gguf",
    ):
        p = _make_target(tmp_path, bad_name)
        with pytest.raises(ValueError, match="development-only"):
            validate_non_iq3_target(target_path=p, target_precision="nvfp4")

    good = _make_target(tmp_path, "Muse-Glimmer-1.5-30B-NVFP4.gguf")
    assert validate_non_iq3_target(target_path=good, target_precision="nvfp4") == sha256_file(good)

    with pytest.raises(ValueError, match="synthetic CPU tests"):
        validate_non_iq3_target(
            target_path=good, target_precision="synthetic-nvfp4", allow_synthetic=False
        )

    with pytest.raises(ValueError, match="IQ3/IQ2/IQ1"):
        validate_non_iq3_target(target_path=good, target_precision="iq3_xxs")


def test_official_glimmer_template_reasoning_atem_and_stop_rules() -> None:
    renderer = GlimmerTemplateRenderer()
    assert renderer.template_sha256 == GLIMMER_TEMPLATE_SHA256

    low = renderer.render(
        [{"role": "user", "content": "Hello <|eot|> world"}], reasoning_effort="low"
    )
    high = renderer.render([{"role": "user", "content": "Hello world"}], reasoning_effort="high")
    assert low.startswith("<|begin_of_text|><|start|>system<|message|>")
    assert "Reasoning strength: 8." in low
    assert "Reasoning strength: 256." in high
    assert "Current date:" not in low  # pinned current_date=None avoids daily hash drift
    assert "< |eot|>" in low  # control token neutralized
    assert low.endswith("<|start|>assistant")

    tool_def: Record = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Fetch weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
    tool_prompt = renderer.render(
        [
            {"role": "user", "content": "Weather in Oslo?"},
            {
                "role": "assistant",
                "reasoning_content": "Need weather tool.",
                "tool_calls": [
                    {
                        "id": "tc1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Oslo"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tc1", "content": "3C snow"},
        ],
        tools=[tool_def],
        reasoning_effort="medium",
    )
    assert "<atem:function_calls>" in tool_prompt
    assert '<atem:invoke name="get_weather">' in tool_prompt
    assert '<atem:parameter name="city">Oslo</atem:parameter>' in tool_prompt
    assert '<tool_output name="get_weather">' in tool_prompt
    assert "Reasoning strength: 32." in tool_prompt

    parsed = parse_glimmer_assistant_completion(
        " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>done<|eot|>"
    )
    assert parsed.reasoning_segments == ("plan",)
    assert parsed.user_segments == ("done",)
    assert parsed.ended_with_eot is True

    # Stop rules: interior <|eom|> allowed; terminal <|eot|> stripped; forbidden mask rejected.
    eom = GLIMMER_SPECIAL_TOKENS["<|eom|>"]
    eot = GLIMMER_SPECIAL_TOKENS["<|eot|>"]
    mask = GLIMMER_SPECIAL_TOKENS["<|dflash_mask|>"]
    ans, stopped = validate_glimmer_answer_tokens((101, eom, 102, eot), stop_type="eos", cap=10)
    assert ans == (101, eom, 102)
    assert stopped is True

    with pytest.raises(ValueError, match="interior EOG"):
        validate_glimmer_answer_tokens((101, eot, 102, eot), stop_type="eos", cap=10)

    with pytest.raises(ValueError, match="forbidden Glimmer"):
        validate_glimmer_answer_tokens((101, mask, 102, eot), stop_type="eos", cap=10)


def test_codec_byte_exact_parity_with_8afe7607_and_glimmer_widths(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    x_2560 = (rng.standard_normal((64, 2560)) * np.linspace(0.5, 4.0, 2560)).astype(np.float16)

    acc_ours = ChannelScaleAccumulator(hidden=2560, stride=4)
    acc_ours.begin_record()
    acc_ours.update_chunk(x_2560)
    acc_ours.end_record()
    dummy_sha = "0" * 64
    sc_ours, _ = acc_ours.finalize(fit_corpus_sha256=dummy_sha)
    enc_ours = encode_fused_int8_g128(x_2560, sc_ours)
    dec_ours = decode_fused_int8_g128(enc_ours, expected_tokens=64, expected_hidden=2560)
    assert (
        sha256(sc_ours.tobytes()).hexdigest()
        == "e44c31ad81b092fb2e051e43a0793d903084c3003072a3261775590ce2826a9c"
    )
    assert (
        sha256(enc_ours).hexdigest()
        == "242a6144e0c8eec80b0f41f7b75beee01557d03690c79f47685120f2213c6a1b"
    )
    assert (
        sha256(dec_ours.numpy().tobytes()).hexdigest()
        == "000ace31b9e1485bc15409d2c5f263820017b65c35e81526717ef09d010045bf"
    )
    # Full Glimmer fused width (6656 = 52*128) & 5-tap concat width (33280 = 260*128).
    for width in (GLIMMER_HIDDEN_SIZE, 5 * GLIMMER_HIDDEN_SIZE):
        x = (rng.standard_normal((16, width)) * np.linspace(0.25, 3.0, width)).astype(np.float16)
        x[:, ::128] *= 12.0  # heavy spike channels
        acc = ChannelScaleAccumulator(hidden=width, stride=2)
        acc.begin_record()
        acc.update_chunk(x)
        acc.end_record()
        ch_scale, summary = acc.finalize(fit_corpus_sha256=dummy_sha)
        out_file = tmp_path / f"w{width}.i8g128"
        writer = StreamingFusedInt8Writer(out_file, tokens=16, hidden=width, ch_scale=ch_scale)
        writer.write_chunk(x[:7])
        writer.write_chunk(x[7:])
        stats = writer.finalize()
        assert out_file.stat().st_size == encoded_byte_size(16, width, 128)
        assert out_file.read_bytes() == encode_fused_int8_g128(x, ch_scale)
        assert stats["rmsnorm_rel_l2"] < 0.015  # < 1.5% RMSNorm relative L2 even with 12x spikes
        dec = decode_fused_int8_g128(
            out_file.read_bytes(),
            expected_tokens=16,
            expected_hidden=width,
            expected_scale_sha256=str(summary["scale_sha256"]),
        )
        assert dec.shape == (16, width) and bool(torch.isfinite(dec).all())


def test_storage_budget_matches_tasks_glimmer_recovery() -> None:
    b10k = estimate_storage_budget(records=10000, mean_tokens=2048, max_tokens=4096)
    b1k = estimate_storage_budget(records=1000, mean_tokens=2048, max_tokens=4096)
    assert record(b10k["bytes_per_token"])["fused_int8_g128"] == 6760
    assert 128.5 <= number(record(b10k["total_gib"])["fused_int8_g128"]) <= 129.5
    assert 12.8 <= number(record(b1k["total_gib"])["fused_int8_g128"]) <= 13.0


def test_screen_planner_disjoint_draws_and_heldout_exclusions(tmp_path: Path) -> None:
    tok = SyntheticGlimmerTokenizer()
    target = _make_target(tmp_path)
    bank_path, prot_path = make_synthetic_bank(
        tmp_path / "raw" / "bank.jsonl",
        tmp_path / "raw" / "protection.json",
        tokenizer=tok,
        n_train=20,
        n_dev=4,
        include_heldout_trap=True,
    )
    gate_path = tmp_path / "gate.jsonl"
    gate_path.write_text(json.dumps({"text": "unrelated gate text"}) + "\n", encoding="utf-8")

    plan_dir = tmp_path / "plan"
    plan = plan_glimmer_screen(
        bank_path,
        plan_dir,
        target_sha256=sha256_file(target),
        target_precision="synthetic-nvfp4",
        allow_synthetic_target=True,
        exclusion_paths=[prot_path],
        gate_text_paths=[gate_path],
        total_records=12,
        draw_a_count=4,
        draw_b_count=4,
        subset_c_count=10,
        calibration_count=2,
        geometry=GlimmerGeometry(hidden_size=256),
    )
    assert integer(record(plan["rejected"])["protected_or_heldout"]) >= 1
    assert record(plan["rejected"])["non_train_role"] == 4
    checked = verify_screen_plan(plan_dir / "screen-plan.json")
    assert checked["status"] == "verified"
    assert (
        checked["draw_a"],
        checked["draw_b"],
        checked["subset_c"],
        checked["screen"],
        checked["calibration"],
    ) == (
        4,
        4,
        10,
        12,
        2,
    )

    # Tampering a draw file must fail verification closed.
    draw_a_path = plan_dir / "draws" / "draw_a.jsonl"
    draw_a_path.write_bytes(draw_a_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        verify_screen_plan(plan_dir / "screen-plan.json")


def test_writer_receipts_resume_and_negative_guards(tmp_path: Path) -> None:
    tok = SyntheticGlimmerTokenizer()
    target = _make_target(tmp_path)
    bank_path, prot_path = make_synthetic_bank(
        tmp_path / "raw" / "bank.jsonl",
        tmp_path / "raw" / "protection.json",
        tokenizer=tok,
        n_train=14,
        n_dev=2,
    )
    plan_dir = tmp_path / "plan"
    plan_glimmer_screen(
        bank_path,
        plan_dir,
        target_sha256=sha256_file(target),
        target_precision="synthetic-nvfp4",
        allow_synthetic_target=True,
        exclusion_paths=[prot_path],
        total_records=8,
        draw_a_count=4,
        draw_b_count=4,
        subset_c_count=8,
        geometry=GlimmerGeometry(hidden_size=256),
    )

    spec_path = write_json(
        tmp_path / "write-spec.json",
        {
            "schema": WRITER_SCHEMA,
            "target": file_ref(target, tmp_path),
            "target_precision": "synthetic-nvfp4",
            "allow_synthetic_target": True,
            "bank": file_ref(plan_dir / "draws" / "draw_a.jsonl", tmp_path),
            "role": "train",
            "first": 0,
            "count": 4,
            "seed": 8101,
            "concurrency": 2,
            "slot_context": 2048,
            "shard_records": 2,
            "context_checkpoints": False,
        },
    )
    writer_out = tmp_path / "streams"
    backend_partial = SyntheticGlimmerBackend(tok)
    with pytest.raises(InterruptedError, match="simulated interruption"):
        write_glimmer_bank(spec_path, writer_out, backend=backend_partial, stop_after_shards=1)
    assert len(backend_partial.calls) == 2
    assert (writer_out / "shards" / "streams-00000.json").is_file()
    assert not (writer_out / "shards" / "streams-00001.json").is_file()

    # Resume writes ONLY shard 1.
    backend_resume = SyntheticGlimmerBackend(tok)
    res = write_glimmer_bank(spec_path, writer_out, backend=backend_resume)
    assert len(backend_resume.calls) == 2
    assert res["status"] == "complete" and len(sequence(res["shards"])) == 2

    # Deleting result.json rebuilds cleanly without calling backend.
    (writer_out / "result.json").unlink()
    backend_noop = SyntheticGlimmerBackend(tok)
    rebuilt = write_glimmer_bank(spec_path, writer_out, backend=backend_noop)
    assert len(backend_noop.calls) == 0
    assert rebuilt["rows_sha256"] == res["rows_sha256"]

    # Tampering a shard fails closed on resume.
    shard0 = writer_out / "shards" / "streams-00000.json"
    shard0.write_bytes(shard0.read_bytes() + b" ")
    with pytest.raises(ValueError, match="shard differs"):
        write_glimmer_bank(spec_path, writer_out, backend=backend_noop)

    # Forbidden DFlash2 mask token in answer is rejected.
    first_id = str(sequence(res["row_ids"])[0])
    bad_backend = SyntheticGlimmerBackend(tok, inject_forbidden_for_id=first_id)
    with pytest.raises(ValueError, match="forbidden Glimmer"):
        write_glimmer_bank(spec_path, tmp_path / "streams_bad", backend=bad_backend)


def test_five_tap_replay_int8_bootstrap_resume_scale_reuse_and_parity(tmp_path: Path) -> None:
    tok = SyntheticGlimmerTokenizer()
    target = _make_target(tmp_path)
    geometry = GlimmerGeometry(hidden_size=256, group_size=128)
    fc_path = make_synthetic_fc_bundle(tmp_path / "fc.pt", geometry=geometry)

    bank_path, prot_path = make_synthetic_bank(
        tmp_path / "raw" / "bank.jsonl",
        tmp_path / "raw" / "protection.json",
        tokenizer=tok,
        n_train=16,
        n_dev=2,
    )
    plan_dir = tmp_path / "plan"
    plan_glimmer_screen(
        bank_path,
        plan_dir,
        target_sha256=sha256_file(target),
        target_precision="synthetic-nvfp4",
        allow_synthetic_target=True,
        exclusion_paths=[prot_path],
        total_records=10,
        draw_a_count=4,
        draw_b_count=4,
        subset_c_count=8,
        geometry=geometry,
    )

    # Write disjoint Draw A and Draw B token streams.
    draw_results: dict[str, dict[str, object]] = {}
    for draw_name in ("draw_a", "draw_b"):
        wspec = write_json(
            tmp_path / f"write-{draw_name}.json",
            {
                "schema": WRITER_SCHEMA,
                "target": file_ref(target, tmp_path),
                "target_precision": "synthetic-nvfp4",
                "allow_synthetic_target": True,
                "bank": file_ref(plan_dir / "draws" / f"{draw_name}.jsonl", tmp_path),
                "role": "train",
                "first": 0,
                "count": 4,
                "seed": 8101,
                "concurrency": 1,
                "slot_context": 2048,
                "shard_records": 2,
                "context_checkpoints": False,
            },
        )
        draw_results[draw_name] = write_glimmer_bank(
            wspec, tmp_path / f"streams-{draw_name}", backend=SyntheticGlimmerBackend(tok)
        )

    rspec_a = _write_replay_spec(
        tmp_path / "spec_a",
        target=target,
        shards=draw_results["draw_a"]["shards"],  # type: ignore[arg-type]
        ids=draw_results["draw_a"]["row_ids"],  # type: ignore[arg-type]
        hidden=256,
    )

    # 1. Reference raw 5-tap FP16, matched fused FP16, and streaming fused INT8 (bootstrap on 2 records).
    unrelated = tmp_path / "unrelated"
    protected_file = unrelated / "attempt-0" / "record" / "preserve"
    protected_file.parent.mkdir(parents=True)
    protected_file.write_bytes(b"not a Glimmer run")
    with pytest.raises(ValueError, match="unbound nonempty"):
        replay_glimmer_pilot(rspec_a, unrelated, storage_mode="raw_5tap_f16", device="cpu")
    assert protected_file.read_bytes() == b"not a Glimmer run"
    raw5_dir = tmp_path / "corpus_raw5_f16"
    f16_dir = tmp_path / "corpus_fused_f16"
    i8_dir = tmp_path / "corpus_fused_i8"
    raw5_i8_dir = tmp_path / "corpus_raw5_i8"

    replay_glimmer_pilot(
        rspec_a, raw5_dir, storage_mode="raw_5tap_f16", discard_raw=False, device="cpu"
    )
    replay_glimmer_pilot(rspec_a, f16_dir, storage_mode="fused_f16", fc_path=fc_path, device="cpu")
    i8_res = replay_glimmer_pilot(
        rspec_a,
        i8_dir,
        storage_mode="fused_int8",
        fc_path=fc_path,
        bootstrap_records=2,
        fit_stride=2,
        device="cpu",
    )
    replay_glimmer_pilot(
        rspec_a,
        raw5_i8_dir,
        storage_mode="raw_5tap_int8",
        bootstrap_records=2,
        fit_stride=2,
        device="cpu",
    )

    for d in (raw5_dir, f16_dir, i8_dir, raw5_i8_dir):
        v = verify_glimmer_corpus(d)
        assert v["status"] == "verified"
        assert v["gguf_taps"] == [2, 14, 26, 38, 50]
        assert integer(v["windows_min3"]) > 0

    # Raw tap scratch disposed in fused_int8 while token-stream.json preserved in every cell.
    assert not list(i8_dir.rglob("layer-*.f16"))
    assert len(list(i8_dir.rglob("token-stream.json"))) == 4

    # Exact 0-ULP parity between raw 5-tap projected and streamed fused_f16.
    p_raw_vs_f16 = compare_glimmer_captures(raw5_dir, f16_dir, fc_path=fc_path)
    assert p_raw_vs_f16["exact_token_and_supervision_parity"] is True
    assert p_raw_vs_f16["raw_rel_l2"] == 0.0
    assert p_raw_vs_f16["max_abs"] == 0.0

    # Matched fused_f16 vs fused_int8: ~2x compression and low RMSNorm error.
    p_f16_vs_i8 = compare_glimmer_captures(f16_dir, i8_dir, fc_path=fc_path)
    assert p_f16_vs_i8["exact_token_and_supervision_parity"] is True
    assert number(p_f16_vs_i8["compression_ratio"]) > 1.85
    assert number(p_f16_vs_i8["rmsnorm_rel_l2"]) < 0.015

    # 2. Crash-safe resume with orphan cleanup reproduces bit-identical INT8 files and scales!
    i8_resume_dir = tmp_path / "corpus_fused_i8_resume"
    with pytest.raises(InterruptedError, match="simulated interruption"):
        replay_glimmer_pilot(
            rspec_a,
            i8_resume_dir,
            storage_mode="fused_int8",
            fc_path=fc_path,
            bootstrap_records=2,
            fit_stride=2,
            device="cpu",
            stop_after_records=2,
        )
    # Plant orphan temp file to verify resume cleans it up.
    (i8_resume_dir / ".tmp-orphan").write_bytes(b"junk")
    i8_resumed = replay_glimmer_pilot(
        rspec_a,
        i8_resume_dir,
        storage_mode="fused_int8",
        fc_path=fc_path,
        bootstrap_records=2,
        fit_stride=2,
        device="cpu",
    )
    assert not (i8_resume_dir / ".tmp-orphan").exists()
    assert i8_resumed["scale_sha256"] == i8_res["scale_sha256"]
    assert (i8_resume_dir / "codec-scale.f32").read_bytes() == (
        i8_dir / "codec-scale.f32"
    ).read_bytes()
    orig_i8_files = sorted(i8_dir.rglob(CODEC_FILENAME))
    resumed_i8_files = sorted(i8_resume_dir.rglob(CODEC_FILENAME))
    assert [p.read_bytes() for p in orig_i8_files] == [p.read_bytes() for p in resumed_i8_files]

    # 3. Reuse sealed Draw A scale file on disjoint Draw B!
    rspec_b = _write_replay_spec(
        tmp_path / "spec_b",
        target=target,
        shards=draw_results["draw_b"]["shards"],  # type: ignore[arg-type]
        ids=draw_results["draw_b"]["row_ids"],  # type: ignore[arg-type]
        hidden=256,
    )
    i8_b_dir = tmp_path / "corpus_draw_b_i8"
    i8_b_res = replay_glimmer_pilot(
        rspec_b,
        i8_b_dir,
        storage_mode="fused_int8",
        fc_path=fc_path,
        scale_file=i8_dir / "codec-scale.json",
        device="cpu",
    )
    assert i8_b_res["scale_sha256"] == i8_res["scale_sha256"]
    assert verify_glimmer_corpus(i8_b_dir)["status"] == "verified"

    # 4. Negative integrity tests:
    # (a) Off-by-one HF taps from worker rejected.
    rspec_bad_taps = _write_replay_spec(
        tmp_path / "spec_bad_taps",
        target=target,
        shards=draw_results["draw_a"]["shards"],  # type: ignore[arg-type]
        ids=draw_results["draw_a"]["row_ids"][:1],  # type: ignore[index]
        hidden=256,
        extra_worker_args=["--override-taps", "1,13,25,37,49"],
    )
    with pytest.raises(ValueError, match="off-by-one"):
        replay_glimmer_pilot(
            rspec_bad_taps, tmp_path / "out_bad_taps", storage_mode="raw_5tap_f16", device="cpu"
        )

    # (b) Greedy disagreement rejected when strict_greedy=True.
    drift_id = str(draw_results["draw_a"]["row_ids"][0])  # type: ignore[index]
    wspec_drift = write_json(
        tmp_path / "write-drift.json",
        {
            "schema": WRITER_SCHEMA,
            "target": file_ref(target, tmp_path),
            "target_precision": "synthetic-nvfp4",
            "allow_synthetic_target": True,
            "bank": file_ref(plan_dir / "draws" / "draw_a.jsonl", tmp_path),
            "role": "train",
            "first": 0,
            "count": 1,
            "seed": 8101,
            "concurrency": 1,
            "slot_context": 2048,
            "shard_records": 1,
            "context_checkpoints": False,
        },
    )
    drift_write = write_glimmer_bank(
        wspec_drift,
        tmp_path / "streams_drift",
        backend=SyntheticGlimmerBackend(tok, inject_greedy_drift_for_id=drift_id),
    )
    rspec_drift = _write_replay_spec(
        tmp_path / "spec_drift",
        target=target,
        shards=drift_write["shards"],  # type: ignore[arg-type]
        ids=drift_write["row_ids"],  # type: ignore[arg-type]
        hidden=256,
        strict_greedy=True,
    )
    with pytest.raises(ValueError, match="strict_greedy violation"):
        replay_glimmer_pilot(
            rspec_drift, tmp_path / "out_drift", storage_mode="raw_5tap_f16", device="cpu"
        )

    # (c) Tampered INT8 file caught by verify_glimmer_corpus.
    tampered = orig_i8_files[0]
    raw_bytes = bytearray(tampered.read_bytes())
    raw_bytes[-1] ^= 0xFF
    tampered.write_bytes(bytes(raw_bytes))
    with pytest.raises(ValueError):
        verify_glimmer_corpus(i8_dir)


def test_cli_smoke_e2e_and_screen_script(tmp_path: Path) -> None:
    env = {
        "PYTHONPATH": str(REPO_ROOT),
        "PATH": "/usr/local/bin:/usr/bin:/bin",
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "bitdraft.glimmer.data",
            "smoke-e2e",
            str(tmp_path / "e2e"),
            "--records",
            "12",
            "--hidden",
            "256",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["status"] == "smoke_e2e_ok"
    assert out["parity"]["exact_token_and_supervision_parity"] is True
    assert out["parity"]["compression_ratio"] > 1.85


def test_official_encoder_norm_roundtrip() -> None:
    from bitdraft.glimmer.data.codec import measure_roundtrip

    original = np.full((2, 128), 0.001, dtype=np.float16)
    decoded = (original * 2).astype(np.float16)
    result = measure_roundtrip(original, decoded, np.array([0], dtype=np.intp))
    x = torch.from_numpy(original).float()
    y = torch.from_numpy(decoded).float()
    ref = torch.nn.functional.rms_norm(x, (128,), eps=1e-5)
    got = torch.nn.functional.rms_norm(y, (128,), eps=1e-5)
    expected = float(torch.linalg.norm(got - ref) / torch.linalg.norm(ref))
    assert result["rmsnorm_rel_l2"] == pytest.approx(expected, rel=1e-5)
