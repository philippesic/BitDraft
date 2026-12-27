from __future__ import annotations

from pathlib import Path

import pytest
import torch

from bitdraft.model.weights import load_fc
from bitdraft.wsp.export import verify_wsp_gguf

EXPAND_BINARY = Path("artifacts/wsp-clean/expand")
WSP_COMPACT = Path("artifacts/wsp-clean/W1_M-WSP.gguf")
WSP_BASE = Path("artifacts/release/hf-staging/Qwen3.5-4B-BitDraft-W1_M.gguf")
WSP_PACKAGE = Path("artifacts/wsp-clean/packages/wsp_qat_v2/qatv2_p2_wsp_joint_t2_166")
DFLASH_GGUF = Path("artifacts/models/dflash-4b-q4km.gguf")


@pytest.mark.runtime
def test_wsp_cpp_expand_parity() -> None:
    for path in (EXPAND_BINARY, WSP_COMPACT, WSP_BASE, WSP_PACKAGE):
        assert path.exists(), f"Missing local runtime artifact: {path}"
    report = verify_wsp_gguf(WSP_COMPACT, WSP_BASE, WSP_PACKAGE, expand_binary=EXPAND_BINARY)
    assert report["packed_matrices"] == 25
    assert report["shortlist_matches"] is True
    assert report["cpp_expansion_matches"] is True
    assert report["control_rejected"] is True
    assert report["overwrite_rejected"] is True


@pytest.mark.runtime
def test_real_dflash_gguf_fc_load() -> None:
    assert DFLASH_GGUF.is_file(), f"Missing real baseline GGUF at {DFLASH_GGUF}"
    fc, _dtype = load_fc(DFLASH_GGUF)
    assert fc.shape == (2560, 20480)
    assert fc.dtype == torch.float32
    assert bool(torch.isfinite(fc).all().item())
