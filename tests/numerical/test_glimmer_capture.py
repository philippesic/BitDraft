from pathlib import Path

import numpy as np
import pytest
import torch

from bitdraft.data.protection import canonical_identity
from bitdraft.io import canonical_json, sha256_bytes
from tools.glimmer_capture import CONTEXT, TAPS, WIDTH, Row, pack, read_row, unpack, validate
from tools.glimmer_history import prefix


def test_native_capture_causality(tmp_path: Path) -> None:
    prompt = [1, 2, 3]
    sampling = dict(seed=134, temperature=0.7, top_p=0.9)
    source: Row = dict(
        id="train-example",
        category="code",
        thinking=False,
        sampling=sampling,
        group="family",
        order=1,
        stage=1,
        role="train",
        ancestry="verified",
        input_tokens=3,
        token_sha256=canonical_identity({"tokens": prompt}),
        output_cap=2,
    )
    raw = tmp_path / "raw"
    raw.mkdir()
    meta = dict(
        architecture="muse-glimmer",
        status="native_capture_complete",
        ftype="NVFP4",
        feature_semantics="zero_based_pre_block_input_all_tokens",
        eog_ids=[200001, 200008],
        input_tokens=prompt + [4, 5],
        generated_tokens=[4, 5],
        next_id=6,
        prompt_tokens=3,
        greedy_ids=[7, 5, 6],
        logit_positions=[2, 3, 4],
        stop_type="limit",
        output_cap=2,
        taps=TAPS,
        feature_shape=[5, WIDTH],
        feature_dtype="float32",
        settings=dict(
            context=CONTEXT,
            batch=64,
            ubatch=64,
            kv="Q4_0",
            swa_full=False,
            flash_attention="on",
            consistent=32,
            prefill="server-checkpoints-64-4",
            sampling=sampling,
        ),
    )
    (raw / "capture.json").write_bytes(canonical_json(meta))
    for tap in TAPS:
        np.full((5, WIDTH), tap, dtype="<f4").tofile(raw / f"layer-{tap}.f32")
    row = pack(tmp_path, source, {}, True)
    digest = sha256_bytes(canonical_json(row))
    path = tmp_path / "row.json"
    tokens, n, features, _, _ = unpack(path, row, digest)
    assert tokens == (1, 2, 3, 4, 5) and n == 3
    assert torch.allclose(features[0, ::WIDTH], torch.tensor(TAPS).float(), rtol=0.002)
    with pytest.raises(ValueError, match="capture digest"):
        read_row(path, "0" * 64)
    (tmp_path / "14.i8").write_bytes(b"bad")
    with pytest.raises(ValueError, match="tap digest"):
        unpack(path, row, digest)
    validate(row, source)
    for key, value in [
        ("role", "dev"),
        ("next_id", 200008),
        ("prompt_tokens", 2),
        ("logit_positions", [3, 4, 5]),
        ("stage", 0),
        ("taps", TAPS[::-1]),
        ("eog_ids", []),
        ("sampling", None),
    ]:
        with pytest.raises(ValueError):
            validate({**row, key: value}, source)
    assert (tmp_path / "row.sha256").read_text().strip() == sha256_bytes(canonical_json(row))
    assert prefix(torch.tensor([[1, 0, 3], [2, 2, 2]]), torch.tensor([[1, 2, 3], [2, 2, 2]])) == [
        1,
        3,
    ]
