#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import torch
from gguf.constants import GGMLQuantizationType

REPO_ROOT = Path("/home/philip/BitDraft")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "artifacts/recovery"))

from bitdraft.model.export import write_gguf
from bitdraft.model.gguf_io import FastGGUFWriter, open_gguf
from bitdraft.model.weights import NativeArray, gguf_api
from tests.numerical.fixtures import ByteArray, encode_q4_k

from trainer.dflash2_gguf import export_dflash2_w1ax, load_dflash2_control, reload_dflash2_w1ax
from trainer.dflash2_model import (
    DFlash2Control,
    DFlash2Geometry,
    dflash2_shapes,
    greedy_walk_lattice,
    is_dflash2_aux_frozen,
    is_dflash2_quantized_table,
)
from trainer.synthetic_fixtures import write_dflash2_gguf


def _add_minimal_vocab_meta(writer: FastGGUFWriter, vocab: int, mask_id: int) -> None:
    tokens = [f"<t{i}>" for i in range(vocab)]
    tokens[0] = "<|begin_of_text|>"
    tokens[1] = "<|end_of_text|>"
    tokens[mask_id] = "<|mask|>"
    scores = [0.0] * vocab
    ttypes = [1] * vocab
    ttypes[0] = 3
    ttypes[1] = 3
    ttypes[mask_id] = 3
    writer.add_string("tokenizer.ggml.model", "llama")
    writer.add_array("tokenizer.ggml.tokens", tokens)
    writer.add_array("tokenizer.ggml.scores", scores)
    writer.add_array("tokenizer.ggml.token_type", ttypes)
    writer.add_uint32("tokenizer.ggml.bos_token_id", 0)
    writer.add_uint32("tokenizer.ggml.eos_token_id", 1)
    writer.add_uint32("tokenizer.ggml.mask_token_id", mask_id)


def _write_minimal_target_gguf(
    path: Path,
    tok_embd: np.ndarray,
    lm_head: np.ndarray,
    mask_id: int,
    n_tgt_layers: int = 5,
) -> Path:
    vocab, hidden = tok_embd.shape
    writer = FastGGUFWriter(None, "llama")
    writer.add_uint32("llama.context_length", 128)
    writer.add_uint32("llama.embedding_length", hidden)
    writer.add_uint32("llama.block_count", n_tgt_layers)
    writer.add_uint32("llama.feed_forward_length", hidden)
    writer.add_uint32("llama.attention.head_count", 4)
    writer.add_uint32("llama.attention.head_count_kv", 2)
    writer.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_float32("llama.rope.freq_base", 500000.0)
    _add_minimal_vocab_meta(writer, vocab, mask_id)

    head_dim = hidden // 4
    kv_dim = 2 * head_dim
    tensors: list[tuple[str, np.ndarray, GGMLQuantizationType]] = [
        ("token_embd.weight", tok_embd.astype(np.float32), GGMLQuantizationType.F32),
        ("output.weight", lm_head.astype(np.float32), GGMLQuantizationType.F32),
        ("output_norm.weight", np.ones((hidden,), dtype=np.float32), GGMLQuantizationType.F32),
    ]
    for il in range(n_tgt_layers):
        tensors.extend([
            (f"blk.{il}.attn_norm.weight", np.ones((hidden,), dtype=np.float32), GGMLQuantizationType.F32),
            (f"blk.{il}.ffn_norm.weight", np.ones((hidden,), dtype=np.float32), GGMLQuantizationType.F32),
            (f"blk.{il}.attn_q.weight", np.zeros((hidden, hidden), dtype=np.float32), GGMLQuantizationType.F32),
            (f"blk.{il}.attn_k.weight", np.zeros((kv_dim, hidden), dtype=np.float32), GGMLQuantizationType.F32),
            (f"blk.{il}.attn_v.weight", np.zeros((kv_dim, hidden), dtype=np.float32), GGMLQuantizationType.F32),
            (f"blk.{il}.attn_output.weight", np.zeros((hidden, hidden), dtype=np.float32), GGMLQuantizationType.F32),
            (f"blk.{il}.ffn_gate.weight", np.zeros((hidden, hidden), dtype=np.float32), GGMLQuantizationType.F32),
            (f"blk.{il}.ffn_up.weight", np.zeros((hidden, hidden), dtype=np.float32), GGMLQuantizationType.F32),
            (f"blk.{il}.ffn_down.weight", np.zeros((hidden, hidden), dtype=np.float32), GGMLQuantizationType.F32),
        ])
    buffers: list[ByteArray] = []
    for name, arr, kind in tensors:
        cont = np.ascontiguousarray(arr)
        writer.add_tensor(name, cont, raw_dtype=kind)
        buffers.append(cast(ByteArray, cont.view(np.uint8).reshape(-1)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as sink:
        write_gguf(writer, sink, buffers)
    return path


def _build_synthetic_dflash2_bundle(
    work_dir: Path,
    cfg: DFlash2Geometry,
    vocab: int,
    mask_id: int,
    *,
    gate_up_bits: int = 8,
    seed: int = 42,
    tag: str = "tiny",
) -> tuple[DFlash2Control, Path, Path]:
    rng = np.random.default_rng(seed)
    shapes = dflash2_shapes(cfg, vocab)

    tok_embd = (rng.standard_normal((vocab, cfg.hidden)) * 0.2).astype(np.float32)
    lm_head = (rng.standard_normal((vocab, cfg.hidden)) * 0.2).astype(np.float32)
    if cfg.tie_word_embeddings:
        lm_head = tok_embd.copy()

    target_gguf = _write_minimal_target_gguf(work_dir / f"{tag}_target.gguf", tok_embd, lm_head, mask_id)

    vocab_meta = {
        "dflash.context_length": 128,
        "tokenizer.ggml.model": "llama",
        "tokenizer.ggml.tokens": [
            "<|begin_of_text|>" if i == 0 else "<|end_of_text|>" if i == 1 else "<|mask|>" if i == mask_id else f"<t{i}>"
            for i in range(vocab)
        ],
        "tokenizer.ggml.scores": [0.0] * vocab,
        "tokenizer.ggml.token_type": [3 if i in (0, 1, mask_id) else 1 for i in range(vocab)],
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 1,
    }

    source_tensors: dict[str, tuple[NativeArray, str]] = {}
    base_tensors: dict[str, tuple[NativeArray, str]] = {}
    for name, shape in shapes.items():
        if name.endswith("_norm.weight"):
            arr = (1.0 + rng.standard_normal(shape) * 0.05).astype(np.float32)
            source_tensors[name] = (arr, "F32")
            base_tensors[name] = (arr, "F32")
        elif is_dflash2_quantized_table(name):
            raw_f32 = (rng.standard_normal(shape) * 0.08).astype(np.float32)
            q4 = encode_q4_k(raw_f32)
            source_tensors[name] = (raw_f32, "F32")
            base_tensors[name] = (q4, "Q4_K")
        elif is_dflash2_aux_frozen(name):
            scale = 0.05 if "conv" in name else 0.12
            arr = (rng.standard_normal(shape) * scale).astype(np.float32)
            if name.endswith("_conv_base"):
                arr = arr.copy()
                arr[0, 0, :] += 1.0
                arr[1, 0, :] += 1.0
            source_tensors[name] = (arr, "F32")
            base_tensors[name] = (arr, "F32")
        else:
            raw_f32 = (rng.standard_normal(shape) * 0.08).astype(np.float32)
            bf16_u8 = torch.from_numpy(raw_f32).bfloat16().view(torch.uint8).numpy()
            source_tensors[name] = (bf16_u8, "BF16")
            base_tensors[name] = (encode_q4_k(raw_f32), "Q4_K")

    source_gguf = write_dflash2_gguf(work_dir / f"{tag}_source.gguf", cfg, source_tensors, mask_id, extra_meta=vocab_meta)
    base_gguf = write_dflash2_gguf(work_dir / f"{tag}_base.gguf", cfg, base_tensors, mask_id, extra_meta=vocab_meta)

    model = load_dflash2_control(
        source_gguf,
        base_gguf,
        target_gguf,
        geometry=None,
        plain=False,
        gate_up_bits=gate_up_bits,
    )
    with torch.no_grad():
        for i, blk in enumerate(model.blocks):
            g_gain = torch.from_numpy(rng.uniform(0.6, 1.5, size=(cfg.hidden,)).astype(np.float32))
            d_gain = torch.from_numpy(rng.uniform(0.6, 1.5, size=(cfg.intermediate,)).astype(np.float32))
            blk.gate.log_gain.copy_(g_gain.log())
            blk.gate.log_clip.fill_(float(np.log(2.2 + 0.15 * i)))
            blk.down.log_gain.copy_(d_gain.log())
            blk.down.log_clip.fill_(float(np.log(3.1 + 0.2 * i)))
            for proj in (blk.gate, blk.up, blk.down):
                proj.midpoint.copy_(torch.from_numpy((rng.standard_normal(proj.midpoint.shape) * 0.03).astype(np.float32)))

    exported_gguf = work_dir / f"{tag}_w1ax.gguf"
    export_dflash2_w1ax(model, exported_gguf)
    reloaded, _ = reload_dflash2_w1ax(exported_gguf, target_gguf)
    return reloaded, exported_gguf, target_gguf


def _clone_gguf_with_mod(
    src: Path,
    dst: Path,
    *,
    override_kv: dict[str, object] | None = None,
    drop_kv: set[str] | None = None,
    extra_tensor: tuple[str, np.ndarray, GGMLQuantizationType] | None = None,
    dequant_q4k_to_f32: bool = False,
    zero_attn_out: bool = False,
) -> Path:
    drop_kv = drop_kv or set()
    override_kv = override_kv or {}
    with open_gguf(src) as reader:
        writer = FastGGUFWriter(None, "dflash")
        for key, field in reader.fields.items():
            if key == "general.architecture" or key.startswith("GGUF.") or key in drop_kv or key in override_kv:
                continue
            if reader.endian == "<" and field.raw_kv is not None:
                writer.add_raw_field(key, bytes(field.raw_kv))
            else:
                writer.add_key_value(key, field.contents(), field.types[0], field.types[-1] if len(field.types) > 1 else None)
        for key, val in override_kv.items():
            if isinstance(val, bool):
                writer.add_bool(key, val)
            elif isinstance(val, int):
                writer.add_uint32(key, val)
            elif isinstance(val, float):
                writer.add_float32(key, val)
            elif isinstance(val, str):
                writer.add_string(key, val)
            elif isinstance(val, list):
                writer.add_array(key, val)
        buffers: list[ByteArray] = []
        for item in reader.tensors:
            if zero_attn_out and item.name.endswith(".attn_output.weight"):
                shape = tuple(int(v) for v in reversed(item.shape.tolist()))
                arr = np.zeros(shape, dtype=np.float32)
                writer.add_tensor(item.name, arr, raw_dtype=GGMLQuantizationType.F32)
                buffers.append(cast(ByteArray, arr.view(np.uint8).reshape(-1)))
            elif dequant_q4k_to_f32 and item.tensor_type == GGMLQuantizationType.Q4_K:
                shape = tuple(int(v) for v in reversed(item.shape.tolist()))
                deq = np.ascontiguousarray(gguf_api().dequantize(item.data, item.tensor_type), dtype=np.float32).reshape(shape)
                writer.add_tensor(item.name, deq, raw_dtype=GGMLQuantizationType.F32)
                buffers.append(cast(ByteArray, deq.view(np.uint8).reshape(-1)))
            else:
                arr = np.ascontiguousarray(item.data)
                writer.add_tensor(item.name, arr, raw_dtype=item.tensor_type)
                buffers.append(cast(ByteArray, arr.view(np.uint8).reshape(-1)))
        if extra_tensor is not None:
            ename, earr, ekind = extra_tensor
            econt = np.ascontiguousarray(earr)
            writer.add_tensor(ename, econt, raw_dtype=ekind)
            buffers.append(cast(ByteArray, econt.view(np.uint8).reshape(-1)))
    with dst.open("wb") as sink:
        write_gguf(writer, sink, buffers)
    return dst


def _write_input_fixture(
    path: Path,
    ctx_features: np.ndarray,
    ctx_pos: np.ndarray,
    block_tokens: np.ndarray,
    block_pos: np.ndarray,
) -> None:
    n_ctx_tokens, n_embd_inp = ctx_features.shape
    n_blocks, block_size = block_tokens.shape
    with path.open("wb") as f:
        f.write(struct.pack("<Iiiii", 0x49324644, n_ctx_tokens, n_embd_inp, n_blocks, block_size))
        f.write(np.ascontiguousarray(ctx_features, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(ctx_pos, dtype=np.int32).tobytes())
        f.write(np.ascontiguousarray(block_tokens, dtype=np.int32).tobytes())
        f.write(np.ascontiguousarray(block_pos, dtype=np.int32).tobytes())


def _read_output_fixture(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    raw = path.read_bytes()
    magic, n_tokens, n_embd, n_vocab, has_nextn = struct.unpack_from("<Iiiii", raw, 0)
    if magic != 0x4F324644:
        raise ValueError(f"bad output magic: {hex(magic)}")
    off = 20
    embd = np.frombuffer(raw, dtype=np.float32, count=n_tokens * n_embd, offset=off).reshape(n_tokens, n_embd).copy()
    off += n_tokens * n_embd * 4
    logits = np.frombuffer(raw, dtype=np.float32, count=n_tokens * n_vocab, offset=off).reshape(n_tokens, n_vocab).copy()
    off += n_tokens * n_vocab * 4
    nextn = None
    if has_nextn:
        nextn = np.frombuffer(raw, dtype=np.float32, count=n_tokens * n_embd, offset=off).reshape(n_tokens, n_embd).copy()
    return embd, logits, nextn


def _compare(name: str, got: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    cos = float(
        np.dot(got.reshape(-1).astype(np.float64), ref.reshape(-1).astype(np.float64))
        / (np.linalg.norm(got.astype(np.float64)) * np.linalg.norm(ref.astype(np.float64)) + 1e-12)
    )
    return {"name": name, "max_abs": max_abs, "mean_abs": mean_abs, "cosine": cos}


def _compare_selector_set_aligned(
    got_cands: np.ndarray,
    got_scores: np.ndarray,
    ref_cands: np.ndarray,
    ref_scores: np.ndarray,
) -> dict[str, object]:
    """Compare DFlash2 selector top-k candidate sets & transition scores invariant to top-k ordering."""
    n_blocks, block_size, top_k = got_cands.shape
    sets_exact = True
    max_score_diff = 0.0
    for b in range(n_blocks):
        for pos in range(1, block_size):
            g_ids = got_cands[b, pos].tolist()
            r_ids = ref_cands[b, pos].tolist()
            if set(g_ids) != set(r_ids):
                sets_exact = False
                continue
            g_idx = {tid: k for k, tid in enumerate(g_ids)}
            if pos == 1:
                for rk, tid in enumerate(r_ids):
                    diff = abs(float(got_scores[b, pos, 0, g_idx[tid]]) - float(ref_scores[b, pos, 0, rk]))
                    max_score_diff = max(max_score_diff, diff)
            else:
                g_prev = got_cands[b, pos - 1].tolist()
                r_prev = ref_cands[b, pos - 1].tolist()
                if set(g_prev) != set(r_prev):
                    sets_exact = False
                    continue
                g_pidx = {tid: k for k, tid in enumerate(g_prev)}
                for rpk, ptid in enumerate(r_prev):
                    for rk, tid in enumerate(r_ids):
                        diff = abs(
                            float(got_scores[b, pos, g_pidx[ptid], g_idx[tid]])
                            - float(ref_scores[b, pos, rpk, rk])
                        )
                        max_score_diff = max(max_score_diff, diff)
    return {"candidate_sets_exact": sets_exact, "aligned_score_max_abs": max_score_diff}


def _invoke_native(
    binary: Path,
    work_dir: Path,
    label: str,
    draft_gguf: Path,
    target_gguf: Path | None,
    in_path: Path,
    *,
    ngl: int,
    fa: str,
    extra_env: dict[str, str] | None = None,
    expect_fused_msg: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, bool]]:
    out_path = work_dir / f"{label}_out.bin"
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    if ngl == 0:
        env["CUDA_VISIBLE_DEVICES"] = ""

    cmd = [
        str(binary),
        "--run-parity",
        str(draft_gguf),
        str(target_gguf) if target_gguf is not None else "none",
        str(in_path),
        str(out_path),
        "--ngl",
        str(ngl),
        "--fa",
        fa,
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"native run {label} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    combined = proc.stdout + "\n" + proc.stderr
    admitted = "DFlash W1A8 v2 admitted" in combined
    fused_seen = "W1_M fused gate+up+swiglu+down_pack launched" in combined
    if not admitted:
        raise RuntimeError(f"{label}: expected 'DFlash W1A8 v2 admitted' in logs:\n{combined}")
    if expect_fused_msg is not None and fused_seen != expect_fused_msg:
        raise RuntimeError(f"{label}: expected fused_seen={expect_fused_msg}, got {fused_seen}\n{combined}")

    embd, logits, nextn = _read_output_fixture(out_path)
    return embd, logits, nextn, {"admitted": admitted, "fused_seen": fused_seen}


def _prep_fixture(model: DFlash2Control, work_dir: Path, tag: str, n_blocks: int = 1, seed: int = 777):
    cfg = model.geometry
    rng = np.random.default_rng(seed)
    ctx_len = 12
    block_size = cfg.slots
    total_len = ctx_len + block_size + 4
    tokens = tuple(int(rng.integers(2, model.vocab_size - 2)) for _ in range(total_len))
    features = torch.from_numpy((rng.standard_normal((total_len, cfg.taps * cfg.hidden)) * 0.25).astype(np.float32))
    anchors = tuple([ctx_len] * n_blocks)

    with torch.no_grad():
        ref_hidden = model.group_hidden(features, tokens, anchors, slots=block_size, fused=False)
        ref_logits = model.scores(ref_hidden, apply_softcap=not cfg.selector_softcap_after_correction)
        anchor_ids = torch.tensor([tokens[a] for a in anchors], dtype=torch.int64)
        ref_cands, ref_scores, _ = model.selector_lattice(ref_hidden, anchor_ids)
        ref_draft = greedy_walk_lattice(ref_cands, ref_scores)

    ctx_feats_np = features[:ctx_len].numpy()
    ctx_pos_np = np.arange(ctx_len, dtype=np.int32)
    block_tokens_np = np.full((n_blocks, block_size), model.mask, dtype=np.int32)
    for b, a in enumerate(anchors):
        block_tokens_np[b, 0] = tokens[a]
    block_pos_np = np.stack([np.arange(a, a + block_size, dtype=np.int32) for a in anchors], axis=0)

    in_path = work_dir / f"{tag}_in.bin"
    _write_input_fixture(in_path, ctx_feats_np, ctx_pos_np, block_tokens_np, block_pos_np)
    return (
        in_path,
        n_blocks,
        block_size,
        ref_hidden.reshape(-1, cfg.hidden).numpy(),
        ref_logits.reshape(-1, model.vocab_size).numpy(),
        ref_cands.numpy(),
        ref_scores.numpy(),
        ref_draft,
    )


def _decode_nextn(nextn: np.ndarray, n_blocks: int, block_size: int, hidden: int, top_k: int):
    n3 = nextn.reshape(n_blocks, block_size, hidden)
    cands = np.rint(n3[:, :, :top_k]).astype(np.int64)
    scores = n3[:, :, top_k : top_k + top_k * top_k].reshape(n_blocks, block_size, top_k, top_k)
    draft = greedy_walk_lattice(torch.from_numpy(cands), torch.from_numpy(scores))
    return cands, scores, draft


def run_negative_checks(binary: Path, work_dir: Path, valid_gguf: Path, cfg: DFlash2Geometry) -> list[dict[str, object]]:
    cases = [
        (
            "neg_bad_profile",
            _clone_gguf_with_mod(valid_gguf, work_dir / "neg_bad_profile.gguf", override_kv={"dflash.w1ax.profile": "dflash2_ffn99"}),
        ),
        (
            "neg_missing_version",
            _clone_gguf_with_mod(valid_gguf, work_dir / "neg_missing_version.gguf", drop_kv={"dflash.w1ax.version"}),
        ),
        (
            "neg_up_gain",
            _clone_gguf_with_mod(
                valid_gguf,
                work_dir / "neg_up_gain.gguf",
                extra_tensor=("blk.0.ffn_up.w1ax_gain", np.ones((cfg.hidden,), dtype=np.float32), GGMLQuantizationType.F32),
            ),
        ),
        (
            "neg_clip_mismatch",
            _clone_gguf_with_mod(valid_gguf, work_dir / "neg_clip_mismatch.gguf", override_kv={"blk.0.ffn_up.w1ax.clip": 9.5}),
        ),
        (
            "neg_undeclared_packed",
            _clone_gguf_with_mod(
                valid_gguf,
                work_dir / "neg_undeclared_packed.gguf",
                extra_tensor=("blk.0.attn_q.w1a1_packed", np.zeros((cfg.heads * cfg.head_dim, cfg.hidden // 32), dtype=np.int32), GGMLQuantizationType.I32),
            ),
        ),
    ]
    out = []
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    for name, path in cases:
        proc = subprocess.run([str(binary), "--check-load", str(path), "--ngl", "0"], env=env, capture_output=True, text=True)
        rejected = proc.returncode != 0
        print(f"[{'PASS' if rejected else 'FAIL'}] {name:36s} rejected={rejected}")
        out.append({"name": name, "rejected": rejected, "stderr_tail": proc.stderr.strip().splitlines()[-2:]})
        if not rejected:
            raise RuntimeError(f"Negative contract test {name} unexpectedly succeeded!")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["cpu", "cuda", "both"], default="both")
    parser.add_argument("--report-json", type=Path, required=True)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    vocab = 128
    mask_id = vocab - 1

    cfg_a8 = DFlash2Geometry.from_dict(
        {
            **DFlash2Geometry.tiny_synthetic(layers=2, hidden=256, intermediate=256, heads=4, kv_heads=2, head_dim=64, slots=8).to_dict(),
            "target_layers": [0, 1, 2, 3, 4],
        }
    )
    cfg_5l = DFlash2Geometry.from_dict(
        {
            **DFlash2Geometry.tiny_synthetic(layers=5, hidden=256, intermediate=512, heads=4, kv_heads=2, head_dim=64, slots=16).to_dict(),
            "target_layers": [0, 1, 2, 3, 4],
        }
    )

    # Export real w1ax-v2 GGUFs via trainer/dflash2_gguf.py (Q4_K non-FFN + W1A8/W1A4 FFN + BF16/F32 conv/selector)
    model_a8, gguf_a8, tgt_a8 = _build_synthetic_dflash2_bundle(args.work_dir, cfg_a8, vocab, mask_id, gate_up_bits=8, seed=42, tag="dflash2_a8")
    model_a4, gguf_a4, tgt_a4 = _build_synthetic_dflash2_bundle(args.work_dir, cfg_a8, vocab, mask_id, gate_up_bits=4, seed=43, tag="dflash2_a4a8")
    model_5l, gguf_5l, tgt_5l = _build_synthetic_dflash2_bundle(args.work_dir, cfg_5l, vocab, mask_id, gate_up_bits=8, seed=44, tag="dflash2_5l_a8")

    # Standalone copy with embedded token_embd & output.weight (no ctx_other)
    with open_gguf(tgt_a8) as tr:
        tmap = {t.name: np.ascontiguousarray(t.data) for t in tr.tensors}
    gguf_standalone = _clone_gguf_with_mod(
        gguf_a8,
        args.work_dir / "dflash2_a8_standalone_tmp.gguf",
        extra_tensor=("token_embd.weight", tmap["token_embd.weight"], GGMLQuantizationType.F32),
    )
    gguf_standalone = _clone_gguf_with_mod(
        gguf_standalone,
        args.work_dir / "dflash2_a8_standalone.gguf",
        extra_tensor=("output.weight", tmap["output.weight"], GGMLQuantizationType.F32),
    )

    # Exact-FFN-isolation variant: F32 non-FFN with attn_output=0 (isolates W1A8 FFN + ffn_conv_{in,out} + norms + lm_head + selector vs PyTorch!)
    gguf_a8_ffn_iso = _clone_gguf_with_mod(gguf_a8, args.work_dir / "dflash2_a8_ffn_iso.gguf", dequant_q4k_to_f32=True, zero_attn_out=True)
    model_a8_ffn_iso, _ = reload_dflash2_w1ax(gguf_a8, tgt_a8)
    with torch.no_grad():
        for blk in model_a8_ffn_iso.blocks:
            blk.output.operand.zero_()

    # Full-model F32 non-FFN copy (eliminates Q4_K x Q8_K activation quantization gap vs PyTorch F32 matmul)
    gguf_a8_f32 = _clone_gguf_with_mod(gguf_a8, args.work_dir / "dflash2_a8_f32nonffn.gguf", dequant_q4k_to_f32=True)

    # Prepare fixed inputs & PyTorch references
    fix_iso = _prep_fixture(model_a8_ffn_iso, args.work_dir, "fix_iso", n_blocks=1, seed=701)
    fix_a8  = _prep_fixture(model_a8, args.work_dir, "fix_a8", n_blocks=1, seed=702)
    fix_a8_b2 = _prep_fixture(model_a8, args.work_dir, "fix_a8_b2", n_blocks=2, seed=703)
    fix_a4  = _prep_fixture(model_a4, args.work_dir, "fix_a4", n_blocks=1, seed=704)
    fix_5l  = _prep_fixture(model_5l, args.work_dir, "fix_5l", n_blocks=1, seed=705)

    records: list[dict[str, object]] = []
    failures: list[str] = []

    def check_vs_pytorch(
        label: str,
        model: DFlash2Control,
        fix,
        gguf_path: Path,
        tgt_path: Path | None,
        *,
        ngl: int,
        fa: str,
        max_embd_tol: float,
        min_cos: float,
        require_draft_exact: bool,
        require_selector_exact: bool = False,
        extra_env: dict[str, str] | None = None,
        expect_fused_msg: bool | None = None,
    ):
        in_path, n_blocks, block_size, ref_embd, ref_logits, ref_cands, ref_scores, ref_draft = fix
        embd, logits, nextn, flags = _invoke_native(
            args.binary, args.work_dir, label, gguf_path, tgt_path, in_path,
            ngl=ngl, fa=fa, extra_env=extra_env, expect_fused_msg=expect_fused_msg,
        )
        assert nextn is not None
        got_cands, got_scores, got_draft = _decode_nextn(nextn, n_blocks, block_size, model.geometry.hidden, model.geometry.selector_top_k)
        ec = _compare("embd", embd, ref_embd)
        lc = _compare("logits", logits, ref_logits)
        sc = _compare_selector_set_aligned(got_cands, got_scores, ref_cands, ref_scores)
        draft_exact = got_draft == ref_draft
        ok = (
            ec["max_abs"] <= max_embd_tol
            and lc["cosine"] >= min_cos
            and (not require_draft_exact or draft_exact)
            and (not require_selector_exact or (bool(sc["candidate_sets_exact"]) and float(sc["aligned_score_max_abs"]) <= 1e-4))
        )
        if not ok:
            failures.append(label)
        print(
            f"[{'PASS' if ok else 'FAIL'}] {label:36s} ngl={ngl:2d} fa={fa:3s} fused={int(flags['fused_seen'])} "
            f"embd_max={ec['max_abs']:.2e} logits_cos={lc['cosine']:.8f} "
            f"sel_max={sc['aligned_score_max_abs']:.2e} draft_exact={draft_exact}"
        )
        records.append({
            "label": label, "passed": ok, "ngl": ngl, "fa": fa, **flags,
            "embd": ec, "logits": lc, "selector": sc, "draft_exact": draft_exact,
        })
        return embd, logits, got_cands, got_scores, got_draft

    def check_cross_backend(label: str, a_pack, b_pack, *, max_tol: float, require_draft_exact: bool = True):
        a_embd, a_logits, a_cands, a_scores, a_draft = a_pack
        b_embd, b_logits, b_cands, b_scores, b_draft = b_pack
        ec = _compare("embd", a_embd, b_embd)
        lc = _compare("logits", a_logits, b_logits)
        sc = _compare_selector_set_aligned(a_cands, a_scores, b_cands, b_scores)
        draft_exact = a_draft == b_draft
        ok = ec["max_abs"] <= max_tol and lc["max_abs"] <= max_tol and (not require_draft_exact or draft_exact)
        if not ok:
            failures.append(label)
        print(
            f"[{'PASS' if ok else 'FAIL'}] {label:36s} embd_max={ec['max_abs']:.2e} "
            f"logits_max={lc['max_abs']:.2e} sel_max={sc['aligned_score_max_abs']:.2e} draft_exact={draft_exact}"
        )
        records.append({"label": label, "passed": ok, "embd": ec, "logits": lc, "selector": sc, "draft_exact": draft_exact})

    neg_results: list[dict[str, object]] = []
    if args.mode in ("cpu", "both"):
        # Exact W1A8 FFN + conv + selector isolation vs PyTorch (< 1e-5!)
        cpu_iso = check_vs_pytorch(
            "cpu_ffn_conv_selector_exact", model_a8_ffn_iso, fix_iso, gguf_a8_ffn_iso, tgt_a8,
            ngl=0, fa="off", max_embd_tol=1e-5, min_cos=0.99999999,
            require_draft_exact=True, require_selector_exact=True, expect_fused_msg=False,
        )
        # Full DFlash2 (F32 non-FFN + W1A8 FFN) vs PyTorch
        check_vs_pytorch(
            "cpu_dflash2_a8_f32nonffn", model_a8, fix_a8, gguf_a8_f32, tgt_a8,
            ngl=0, fa="off", max_embd_tol=5e-2, min_cos=0.9999,
            require_draft_exact=True, expect_fused_msg=False,
        )
        # Real Q4_K + W1A8 exported GGUF (ctx_other & standalone)
        cpu_q4_ctx = check_vs_pytorch(
            "cpu_dflash2_a8_q4k_ctx_other", model_a8, fix_a8, gguf_a8, tgt_a8,
            ngl=0, fa="off", max_embd_tol=0.5, min_cos=0.995,
            require_draft_exact=False, expect_fused_msg=False,
        )
        cpu_q4_std = check_vs_pytorch(
            "cpu_dflash2_a8_q4k_standalone", model_a8, fix_a8, gguf_standalone, None,
            ngl=0, fa="off", max_embd_tol=0.5, min_cos=0.995,
            require_draft_exact=False, expect_fused_msg=False,
        )
        check_cross_backend("cpu_ctx_other_vs_standalone", cpu_q4_ctx, cpu_q4_std, max_tol=0.0, require_draft_exact=True)
        check_vs_pytorch(
            "cpu_dflash2_a4a8_q4k", model_a4, fix_a4, gguf_a4, tgt_a4,
            ngl=0, fa="off", max_embd_tol=1.0, min_cos=0.99,
            require_draft_exact=False, expect_fused_msg=False,
        )
        check_vs_pytorch(
            "cpu_dflash2_5l_b16_q4k", model_5l, fix_5l, gguf_5l, tgt_5l,
            ngl=0, fa="off", max_embd_tol=1.5, min_cos=0.975,
            require_draft_exact=False, expect_fused_msg=False,
        )
        neg_results = run_negative_checks(args.binary, args.work_dir, gguf_a8, cfg_a8)

    if args.mode in ("cuda", "both"):
        # W1A8 FFN + conv + selector isolation on CUDA:
        # Note: CUDA rms_norm/cublas differs by ~1e-6 from PyTorch F32 before W1A8 round(),
        # which can flip occasional half-integer boundary codes (~0.05 max_abs, cos > 0.9999);
        # fused vs unfused CUDA MUST be bit-identical (0.00e+00)!
        cuda_iso_fused = check_vs_pytorch(
            "cuda_ffn_conv_selector_fused", model_a8_ffn_iso, fix_iso, gguf_a8_ffn_iso, tgt_a8,
            ngl=99, fa="off", max_embd_tol=0.1, min_cos=0.9999,
            require_draft_exact=True, expect_fused_msg=True,
        )
        cuda_iso_unfused = check_vs_pytorch(
            "cuda_ffn_conv_selector_unfused", model_a8_ffn_iso, fix_iso, gguf_a8_ffn_iso, tgt_a8,
            ngl=99, fa="off", max_embd_tol=0.1, min_cos=0.9999,
            require_draft_exact=True,
            extra_env={"GGML_CUDA_DISABLE_FUSION": "1"}, expect_fused_msg=False,
        )
        check_cross_backend("cuda_iso_fused_vs_unfused", cuda_iso_fused, cuda_iso_unfused, max_tol=0.0, require_draft_exact=True)

        # Full DFlash2 F32 non-FFN + W1A8 on CUDA vs PyTorch (and bit-exact fused vs unfused!)
        cuda_f32_fused = check_vs_pytorch(
            "cuda_dflash2_a8_f32_fused", model_a8, fix_a8, gguf_a8_f32, tgt_a8,
            ngl=99, fa="off", max_embd_tol=0.1, min_cos=0.9999,
            require_draft_exact=True, expect_fused_msg=True,
        )
        cuda_f32_unfused = check_vs_pytorch(
            "cuda_dflash2_a8_f32_unfused", model_a8, fix_a8, gguf_a8_f32, tgt_a8,
            ngl=99, fa="off", max_embd_tol=0.1, min_cos=0.9999,
            require_draft_exact=True, extra_env={"GGML_CUDA_DISABLE_FUSION": "1"}, expect_fused_msg=False,
        )
        check_cross_backend("cuda_f32_fused_vs_unfused", cuda_f32_fused, cuda_f32_unfused, max_tol=0.0, require_draft_exact=True)

        # Real exported Q4_K + W1A8 on CUDA: fused vs unfused vs standalone vs wide1 vs A4A8 vs 5-layer B16 + FA on
        # Note: GGML_CUDA_DISABLE_FUSION=1 also disables upstream Q4_K MMVQ fusion on attn, so Q4_K fused vs unfused
        # checks high cosine + exact draft rather than 0-ULP.
        cuda_q4_fused = check_vs_pytorch(
            "cuda_dflash2_a8_q4k_fused", model_a8, fix_a8, gguf_a8, tgt_a8,
            ngl=99, fa="off", max_embd_tol=0.5, min_cos=0.995,
            require_draft_exact=True, expect_fused_msg=True,
        )
        cuda_q4_unfused = check_vs_pytorch(
            "cuda_dflash2_a8_q4k_unfused", model_a8, fix_a8, gguf_a8, tgt_a8,
            ngl=99, fa="off", max_embd_tol=0.5, min_cos=0.995,
            require_draft_exact=True, extra_env={"GGML_CUDA_DISABLE_FUSION": "1"}, expect_fused_msg=False,
        )
        check_cross_backend("cuda_q4k_fused_vs_unfused", cuda_q4_fused, cuda_q4_unfused, max_tol=0.15, require_draft_exact=True)

        cuda_q4_std = check_vs_pytorch(
            "cuda_dflash2_a8_q4k_standalone", model_a8, fix_a8, gguf_standalone, None,
            ngl=99, fa="off", max_embd_tol=0.5, min_cos=0.995,
            require_draft_exact=True, expect_fused_msg=True,
        )
        check_cross_backend("cuda_ctx_other_vs_standalone", cuda_q4_fused, cuda_q4_std, max_tol=0.0, require_draft_exact=True)

        cuda_b2_narrow = check_vs_pytorch(
            "cuda_dflash2_a8_b2_narrow", model_a8, fix_a8_b2, gguf_a8, tgt_a8,
            ngl=99, fa="off", max_embd_tol=0.5, min_cos=0.995,
            require_draft_exact=False, expect_fused_msg=True,
        )
        cuda_b2_wide1 = check_vs_pytorch(
            "cuda_dflash2_a8_b2_wide1", model_a8, fix_a8_b2, gguf_a8, tgt_a8,
            ngl=99, fa="off", max_embd_tol=0.5, min_cos=0.995,
            require_draft_exact=False, extra_env={"BITDRAFT_PACK_W1WIDE": "1"}, expect_fused_msg=True,
        )
        check_cross_backend("cuda_b2_narrow_vs_wide1", cuda_b2_narrow, cuda_b2_wide1, max_tol=0.0, require_draft_exact=True)

        check_vs_pytorch(
            "cuda_dflash2_a4a8_q4k_fused", model_a4, fix_a4, gguf_a4, tgt_a4,
            ngl=99, fa="off", max_embd_tol=1.0, min_cos=0.99,
            require_draft_exact=False, expect_fused_msg=True,
        )
        cuda_5l_fa_off = check_vs_pytorch(
            "cuda_dflash2_5l_b16_fa_off", model_5l, fix_5l, gguf_5l, tgt_5l,
            ngl=99, fa="off", max_embd_tol=1.5, min_cos=0.975,
            require_draft_exact=False, expect_fused_msg=True,
        )
        cuda_5l_fa_on = check_vs_pytorch(
            "cuda_dflash2_5l_b16_fa_on", model_5l, fix_5l, gguf_5l, tgt_5l,
            ngl=99, fa="on", max_embd_tol=1.5, min_cos=0.975,
            require_draft_exact=False, expect_fused_msg=True,
        )
        check_cross_backend("cuda_5l_b16_fa_off_vs_on", cuda_5l_fa_off, cuda_5l_fa_on, max_tol=0.2, require_draft_exact=False)
        if args.mode == "both":
            check_cross_backend("cuda_vs_cpu_ffn_conv_selector", cuda_iso_fused, cpu_iso, max_tol=0.1, require_draft_exact=True)

    summary = {"mode": args.mode, "passed": len(failures) == 0, "failed": failures, "cases": records, "negative_checks": neg_results}
    args.report_json.write_text(json.dumps(summary, indent=2))
    if failures:
        raise SystemExit(f"PARITY_FAILED: {failures}")
    print(f"ALL_DFLASH2_PARITY_CHECKS_PASSED ({len(records)} checks, {len(neg_results)} negative checks)")


if __name__ == "__main__":
    main()
