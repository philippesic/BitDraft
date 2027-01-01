from dataclasses import replace
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch

from bitdraft.glimmer.hybrid import export_hybrid
from bitdraft.glimmer.trainer.dflash2_gguf import (
    decode_glimmer_tables,
    export_dflash2_w1ax,
    load_dflash2_control,
    stream_dflash2_gguf,
)
from bitdraft.glimmer.trainer.dflash2_model import DFlash2Geometry
from bitdraft.glimmer.trainer.synthetic_fixtures import encode_q4_k, make_tiny_dflash2_inputs
from bitdraft.io import sha256_file
from bitdraft.model.export import ExportTensor
from bitdraft.model.gguf_io import FastGGUFWriter, open_gguf
from bitdraft.model.w1m import Projection
from tools.glimmer_fit import FixedProjection, PilotCorpus, load_hybrid, pilot_corpus, run_pilot


def test_frozen_projection_matches_sign_and_activation_gradients() -> None:
    g = torch.Generator().manual_seed(32141)
    weight = torch.randn((32, 64), generator=g)
    reference = Projection(
        weight,
        8,
        torch.nn.Parameter(torch.randn(64, generator=g) * 0.01),
        torch.nn.Parameter(torch.tensor(0.01)),
    )
    reference.latent_sign.requires_grad_(False)
    reference.midpoint = torch.nn.Parameter(torch.randn(32, generator=g) * 0.1)
    fixed = FixedProjection(
        torch.where(weight >= 0, 1, -1).to(torch.int8),
        reference.scale.detach().clone(),
        reference.midpoint.detach().clone(),
        torch.nn.Parameter(reference.log_gain.detach().clone()),
        torch.nn.Parameter(reference.log_clip.detach().clone()),
    )
    x = torch.randn((4, 64), generator=g, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    a, b = reference(x), fixed(y)
    assert torch.equal(a, b)
    a.square().mean().backward()
    b.square().mean().backward()
    assert x.grad is not None and y.grad is not None and torch.equal(x.grad, y.grad)
    assert reference.latent_sign.grad is fixed.signs.grad is None
    for name, p in fixed.named_parameters():
        q = dict(reference.named_parameters())[name]
        assert p.grad is not None and q.grad is not None and torch.equal(p.grad, q.grad)


def test_glimmer_nvfp4_shared_tables_and_sparse_gather(tmp_path: Path) -> None:
    kind = gguf.GGMLQuantizationType
    emb = np.zeros((3, 2, 34), dtype=np.uint8)
    emb[:, :, :2] = np.array([0.5], np.float16).view(np.uint8)
    emb[:, :, 2:] = np.arange(1, 4)[:, None, None]
    head = np.full((3, 36), 0x22, dtype=np.uint8)
    head[:, :4] = 0x38
    head[1, 4:] = 0xC4
    for scale in (0.125, 0.0):
        path = tmp_path / f"target-{scale}.gguf"
        writer = gguf.GGUFWriter(path, "muse-glimmer")
        writer.add_tensor("token_embd.weight", emb.reshape(3, -1), raw_dtype=kind.Q8_0)
        writer.add_tensor("output.weight", head, raw_dtype=kind.NVFP4)
        writer.add_tensor("output.scale", np.array([scale], np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        with open_gguf(path) as reader:
            if not scale:
                with pytest.raises(ValueError, match="output.scale"):
                    decode_glimmer_tables(reader)
                continue
            e, h = decode_glimmer_tables(reader, dtype=torch.float32)
            assert torch.equal(e[:, 0], torch.tensor([0.5, 1.0, 1.5]))
            assert h[0].eq(0.125).all() and h[1, :8].eq(0.25).all() and h[1, 8:16].eq(-0.25).all()
            part_e, part_h = decode_glimmer_tables(reader, rows=(2, 1, 2))
            assert part_e.dtype == part_h.dtype == torch.bfloat16
            assert torch.equal(part_e, e[[2, 1, 2]])
            assert torch.equal(part_h, h[[2, 1, 2]])
            with pytest.raises(ValueError, match="vocabulary"):
                decode_glimmer_tables(reader, rows=(-1,))


def test_pilot_only_supervises_generated_suffix() -> None:
    tokens = tuple(range(15))
    taps = torch.ones(len(tokens), 33280)
    corpus = pilot_corpus(tokens, 6, taps, "id", "a" * 64)
    cap, windows, _ = corpus.sample(0)
    assert windows[0].anchor == 6 and windows[0].labels == (7, 8, 9)
    assert corpus.sample(1)[1][0].labels == (10, 11, 12)
    assert cap.features[9:].count_nonzero() == 0 and cap.features[:9].eq(1).all()
    with pytest.raises(ValueError, match="pilot"):
        pilot_corpus(tokens, 9, taps, "id", "a" * 64)


def test_hybrid_frozen_update_checkpoint_export_and_reload(tmp_path: Path) -> None:
    cfg = replace(
        DFlash2Geometry.tiny_synthetic(layers=5), logit_scale=0.0, final_logit_softcapping=0.0
    )
    fx = make_tiny_dflash2_inputs(tmp_path, geometry=cfg)
    binary = tmp_path / "binary.gguf"
    matched = tmp_path / "matched.gguf"
    hybrid = tmp_path / "hybrid.gguf"
    model = load_dflash2_control(
        fx.source, fx.baseline, fx.target_tables, vocab_dtype=torch.bfloat16
    )
    export_dflash2_w1ax(model, binary)
    with open_gguf(fx.baseline) as reader:
        writer = FastGGUFWriter(None, "dflash")
        writer.copy_fields(reader, skip={"general.architecture"})
        tensors = []
        for t in reader.tensors:
            data, kind = t.data, t.tensor_type
            if t.name.endswith("ffn_down.weight"):
                data = encode_q4_k(gguf.dequantize(data, kind))
                kind = gguf.GGMLQuantizationType.Q4_K
            tensors.append(ExportTensor(t.name, data, kind, kind.name))
        stream_dflash2_gguf(matched, writer, tensors)
    export_hybrid(binary, matched, hybrid)
    tables = (model.tok_embd, model.lm_head)
    table_digest = sha256_file(fx.target_tables)
    digest = sha256_file(hybrid)
    cap = fx.corpus.items[0][0]
    corpus = PilotCorpus(fx.corpus.dataset_sha256, replace(cap, windows=cap.windows[:2]))
    report = run_pilot(tmp_path / "fit", corpus, tables, table_digest, hybrid, digest)
    assert report["resume_exact"] and report["selector_walks_exact"]
    assert report["frozen_projections"] == 14 and report["labels"] == 6
    assert report["gguf_sha256"] != digest
    with pytest.raises(ValueError, match="digest"):
        load_hybrid(hybrid, "0" * 64, tables, table_digest)
    with open_gguf(hybrid) as before, open_gguf(tmp_path / "fit/fit.gguf") as after:
        for a, b in zip(before.tensors, after.tensors, strict=True):
            assert a.name == b.name
            if a.name.endswith(("w1a1_packed", "ffn_down.weight")):
                assert np.array_equal(a.data, b.data)


def test_selector_export_reconstruction() -> None:
    from tools.glimmer_aux import convert

    values = np.linspace(-1, 1, 2048, dtype=np.float32).reshape(8, 256)
    source = gguf.quantize(values, gguf.GGMLQuantizationType.BF16)
    first, err8 = convert("selector", source, "Q8_0")
    second, err4 = convert("selector", source, "Q4_0")
    assert first.data.shape == (8, 272) and second.data.shape == (8, 144)
    assert 0 < err8 < err4 < 0.15
    with pytest.raises(ValueError):
        convert("selector", source[:, :-1], "Q8_0")
