from pathlib import Path

import pytest

from benchmarks.native import apply_source_edits
from benchmarks.runtime_edits import SOURCE_EDITS


def test_decode_consistent_opt_edit_applies_once_and_sets_defaults(tmp_path: Path) -> None:
    edits = SOURCE_EDITS["decode_consistent_opt_v1"]
    assert {relative for relative, _, _ in edits} == {
        "ggml/src/ggml-cuda/common.cuh",
        "ggml/src/ggml-cuda/fattn-common.cuh",
        "ggml/src/ggml-cuda/mmvq.cu",
        "ggml/src/ggml-cuda/ggml-cuda.cu",
    }
    source = tmp_path / "source"
    for relative in {relative for relative, _, _ in edits}:
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "head\n" + "".join(old + "\n" for name, old, _ in edits if name == relative)
        )
    apply_source_edits(source, "decode_consistent_opt_v1")
    common = (source / "ggml/src/ggml-cuda/common.cuh").read_text()
    assert "GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV" in common
    assert "GGML_CUDA_DECODE_CONSISTENT_SAFE_FUSION" in common
    assert "GGML_CUDA_DECODE_CONSISTENT_WIDE_MMVQ" in common
    fattn = (source / "ggml/src/ggml-cuda/fattn-common.cuh").read_text()
    assert "parallel_blocks = ggml_cuda_dc_split_kv();" in fattn
    cuda = (source / "ggml/src/ggml-cuda/ggml-cuda.cu").read_text()
    assert "const int64_t gw = ggml_cuda_dc_wide_mmvq() ? 8 : 4;" in cuda
    assert "const bool dc_safe_only =" in cuda
    with pytest.raises(ValueError, match="does not match"):
        apply_source_edits(source, "decode_consistent_opt_v1")
