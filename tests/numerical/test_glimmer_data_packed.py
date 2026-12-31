import hashlib
from pathlib import Path

import pytest
import torch
from torch import Tensor

from bitdraft.data.protection import canonical_identity
from bitdraft.glimmer.data import PackedCorpus, Policy, pack_row, read_row
from bitdraft.glimmer.data.packed import MASKS, TARGET, WIDTH
from bitdraft.glimmer.data.spec import GLIMMER_TEMPLATE_SHA256
from bitdraft.io import Record, record


def _fixture() -> tuple[Record, dict[str, Tensor], Tensor]:
    ids = [200000, 110, 200022, 200023, 21, 22, 200007, 200022, 200023, 31, 32, 33, 34, 35]
    n = len(ids)
    prompt = 2
    data = torch.arange(5, dtype=torch.bfloat16).add(1).repeat_interleave(WIDTH // 5).repeat(n, 1)
    labels = {key: torch.zeros(n, dtype=torch.bool) for key in MASKS}
    labels["tokens"] = torch.tensor(ids)
    labels["answer"][prompt:] = True
    labels["next_answer"][prompt - 1 : -1] = True
    labels["routing"][[2, 3, 6, 7, 8]] = True
    labels["control"][[2, 3, 6, 7, 8]] = True
    labels["reasoning"][4:6] = True
    labels["user"][9:] = True
    row = {
        "id": "fixture-1",
        "role": "train",
        "ancestry": "verified",
        "window_policy": "full15",
        "source": "test",
        "group": "fixture-group",
        "aliases": ["fixture-alias"],
        "source_row": {
            "input_tokens": prompt,
            "template_sha256": GLIMMER_TEMPLATE_SHA256,
            "token_sha256": canonical_identity({"tokens": ids[:prompt]}),
        },
        "stream": {
            "schema": "token-stream-v1",
            "id": "fixture-1",
            "prompt_tokens": prompt,
            "target_sha256": TARGET,
            "template_sha256": GLIMMER_TEMPLATE_SHA256,
            "tokens": ids,
            "tokens_sha256": canonical_identity({"tokens": ids}),
            "supervised_spans": [[prompt - 1, n - 1]],
            "thinking": True,
            "origin": {
                "temperature": 0,
                "stop_type": "eos",
                "output_cap": 24,
                "synthetic": True,
                "engine": "MuseGlimmerTextModel.sdpa",
                "glimmer_writer_schema": "glimmer-bank-writing-v1",
                "target_precision": "nvfp4",
            },
        },
    }
    meta: Record = {
        "index": 0,
        "raw_sha256": hashlib.sha256(data.view(torch.uint8).numpy().tobytes()).hexdigest(),
        "logits_sha256": "1" * 64,
        "messages": [
            {"header": [2, 4], "content": [4, 6], "kind": "reasoning", "end": "eom"},
            {"header": [7, 9], "content": [9, n], "kind": "user", "end": "eos"},
        ],
        "stream_row": row,
        "terminal_id": 200008,
        "stop_position": n,
        "generated": [*ids[prompt:], 200008],
        "counts": {
            "a4": 156 * (n - prompt + 1),
            "embedding_rows": n,
            "fc": 0,
            "lm_head": n - prompt + 1,
        },
    }
    return meta, labels, data


def test_packed_corpus_exact_masks_causal_prefix_and_restart(tmp_path: Path) -> None:
    meta, labels, raw = _fixture()
    folder = tmp_path / "source"
    pin = pack_row(folder, meta, labels, raw.split(5))
    saved, tensors = read_row(folder, pin)
    assert meta == saved
    for name, tensor in labels.items():
        assert torch.equal(tensor, tensors[name])
    assert torch.equal(raw, tensors["raw"])
    policy = Policy(min_labels=3, group_windows=4, piece_limit=2, fixture_width=32, slots=4)
    rows = ((folder, pin),)
    corpus = PackedCorpus(rows, frozenset({"excluded"}), policy)
    assert len(corpus) == 3
    capture, windows, limit = corpus.sample(0)
    assert [w.anchor for w in windows] == [2, 3, 4, 5] and limit == 2
    assert windows[0].labels == (200023, 21, 22)
    assert capture.category == "greedy-thinking"
    assert torch.equal(capture.features[:5], raw[:5].view(5, 5, -1)[:, :, :32].reshape(5, 160))
    assert capture.features[5:].count_nonzero() == 0
    assert corpus.sample(3)[1] == windows
    assert corpus.sample(2)[1][-1].labels == (33, 34, 35)
    assert PackedCorpus(rows, corpus.protected, policy).dataset_sha256 == corpus.dataset_sha256
    other = PackedCorpus(rows, corpus.protected, Policy(slots=6, min_labels=5))
    assert other.dataset_sha256 != corpus.dataset_sha256
    with pytest.raises(ValueError, match="duplicate"):
        PackedCorpus(rows * 2, corpus.protected, policy)
    with pytest.raises(ValueError, match="protected"):
        PackedCorpus(rows, frozenset({"fixture-alias"}), policy)
    with pytest.raises(ValueError, match="already exists"):
        pack_row(folder, meta, labels, [raw])


@pytest.mark.parametrize("key", MASKS)
def test_packed_masks_fail_closed(tmp_path: Path, key: str) -> None:
    meta, labels, data = _fixture()
    labels[key][0] = True
    with pytest.raises(ValueError, match="invalid mask"):
        pack_row(tmp_path / "bad", meta, labels, [data])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "name", ["receipt.json", "record.json", "labels.safetensors", "taps5.i8g128"]
)
def test_packed_corruption_even_after_prefix(tmp_path: Path, name: str) -> None:
    meta, labels, data = _fixture()
    folder = tmp_path / "row"
    pin = pack_row(folder, meta, labels, [data])
    path = folder / name
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 1
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="digest"):
        read_row(folder, pin, stop=1)


def test_packed_rejects_wrong_source_and_unsealed_features(tmp_path: Path) -> None:
    meta, labels, data = _fixture()
    row = record(meta["stream_row"])
    origin = record(record(row["stream"])["origin"])
    for obj, key, value in [
        (row, "role", "dev"),
        (row, "aliases", ["Heldout24"]),
        (origin, "target_precision", "iq3"),
        (origin, "synthetic", False),
    ]:
        old = obj[key]
        obj[key] = value
        with pytest.raises(ValueError):
            pack_row(tmp_path / "bad", meta, labels, [data])
        obj[key] = old
    with pytest.raises(ValueError, match="tap digest"):
        pack_row(tmp_path / "bad", meta, labels, [data[:-1]])
    assert not list(tmp_path.iterdir())


def test_packed_update_resume_and_corrupt_hybrid(tmp_path: Path) -> None:
    from dataclasses import replace

    from bitdraft.glimmer.hybrid import export_hybrid
    from bitdraft.glimmer.trainer.dflash2_model import (
        DFlash2Control,
        DFlash2Geometry,
        dflash2_shapes,
    )
    from bitdraft.glimmer.trainer.dflash2_trainer import DFlash2TrainConfig, DFlash2Trainer
    from bitdraft.model.w1m import bound_latents

    folder = tmp_path / "row"
    meta, labels, data = _fixture()
    pin = pack_row(folder, meta, labels, [data])
    corpus = PackedCorpus(
        ((folder, pin),),
        frozenset(),
        Policy(slots=4, min_labels=3, group_windows=2, fixture_width=32),
    )
    geometry = replace(
        DFlash2Geometry.tiny_synthetic(
            layers=1,
            hidden=32,
            intermediate=64,
            heads=2,
            kv_heads=1,
            head_dim=16,
            conv_group_size=8,
            selector_rank=0,
            selector_top_k=0,
            window=2048,
        ),
        logit_scale=0.0,
        final_logit_softcapping=0.0,
    )

    def fresh() -> DFlash2Trainer:
        rng = torch.Generator().manual_seed(216)
        weights = {}
        for name, shape in dflash2_shapes(geometry, 202048).items():
            x = torch.ones(shape) if len(shape) == 1 else torch.randn(shape, generator=rng) * 0.07
            if name.endswith("conv_base"):
                x[:, 0, :] += 1
            weights[name] = x
        emb, head = (torch.randn(202048, 32, generator=rng).mul_(0.11) for _ in range(2))
        model = DFlash2Control(weights, emb, head, mask=201818, geometry=geometry)
        bound_latents(model, 3.0)
        return DFlash2Trainer(
            model,
            corpus,
            DFlash2TrainConfig(tmp_path / "train", updates=2, slots=4, telemetry=False),
        )

    trainer = fresh()
    trainer.step()
    checkpoint = trainer.save_checkpoint()
    loss = trainer.step()
    resumed = fresh()
    resumed.restore(checkpoint)
    assert resumed.step() == loss
    assert resumed.clocks.observed_labels == 12
    for a, b in zip(trainer.model.parameters(), resumed.model.parameters(), strict=True):
        assert torch.equal(a, b)
    bad = tmp_path / "invalid.gguf"
    bad.write_bytes(b"GGUF" * 7)
    with pytest.raises(ValueError):
        export_hybrid(bad, bad, tmp_path / "hybrid.gguf")
    with pytest.raises(FileExistsError):
        export_hybrid(bad, bad, bad)
    assert not (tmp_path / "hybrid.gguf").exists()
