from pathlib import Path

import pytest

from benchmarks.native import apply_source_edits
from benchmarks.runtime_edits import SOURCE_EDITS


def test_multislot_dflash_edit_applies_once_and_guards_paths(tmp_path: Path) -> None:
    edits = SOURCE_EDITS["multislot_dflash_v1"]
    assert {relative for relative, _, _ in edits} == {
        "src/llama-memory-recurrent.h",
        "src/llama-memory-recurrent.cpp",
        "src/llama-graph.h",
        "src/llama-graph.cpp",
        "common/speculative.cpp",
    }
    source = tmp_path / "source"
    for relative in {relative for relative, _, _ in edits}:
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "head\n" + "".join(old + "\n" for name, old, _ in edits if name == relative)
        )
    apply_source_edits(source, "multislot_dflash_v1")
    recurrent = (source / "src/llama-memory-recurrent.cpp").read_text()
    assert "std::swap(dst_cell.rs_max, src_cell.rs_max);" in recurrent
    assert "s_copy_raw(int i)" in recurrent
    graph = (source / "src/llama-graph.cpp").read_text()
    assert "rs_s_copy_extra" in graph
    assert "n_planes = s->ne[1] / (int64_t) rs_size" in graph
    spec = (source / "common/speculative.cpp").read_text()
    assert "LLAMA_SPEC_PER_SEQ_PROCESS" in spec
    assert "non-contiguous sequence tokens in batch" in spec
    with pytest.raises(ValueError, match="does not match"):
        apply_source_edits(source, "multislot_dflash_v1")
