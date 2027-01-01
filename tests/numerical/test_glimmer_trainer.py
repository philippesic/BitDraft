import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from bitdraft.glimmer.trainer.dflash2_gguf import (
    export_dflash2_w1ax,
    load_dflash2_control,
    reload_dflash2_w1ax,
)
from bitdraft.glimmer.trainer.dflash2_model import (
    DFlash2Geometry,
    greedy_walk_lattice,
)
from bitdraft.glimmer.trainer.synthetic_fixtures import make_tiny_dflash2_inputs


def test_glimmer_cpu_smoke(tmp_path: Path) -> None:
    report = tmp_path / "smoke.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "bitdraft.glimmer.trainer.smoke_verify",
            "--device",
            "cpu",
            "--out",
            str(report),
        ],
        check=True,
    )
    suites = json.loads(report.read_bytes())["suites"]
    assert suites["suite1_math_parity"]["official_tensor_count"] == 81
    assert set(suites["suite2_calibration"]["modes"]) == {
        "reference_a4",
        "reference_a8",
        "col_gptq_a4",
        "col_gptq_a8",
    }
    fits = suites["suite3_qat_and_controls"]["fits"]
    assert fits["w1_a8_reference"]["binary_counts"]["packs"] == 0
    assert fits["w1_a8_recompute"]["binary_counts"]["packs"] > 0
    assert fits["w1_a8_recompute"]["export_sha256"] == fits["w1_a8_reference"]["export_sha256"]
    resume = suites["suite4_resume_parity"]
    assert resume["fresh_process_resume_byte_exact_gguf"] and resume["losses_exact_match"]
    assert set(resume["negative_guards_rejected"]) == {
        "dataset_mismatch",
        "recipe_mismatch",
        "gate_up_bits_mismatch",
    }
    exports = suites["suite5_export_reload_parity"]["exports"]
    for bits in (4, 8):
        assert exports[f"w1_a{bits}"]["greedy_draft_exact_match"]


@pytest.mark.parametrize("taps", [(2, 14, 26, 38, 50), (26, 38, 50)])
@torch.no_grad()
def test_glimmer_raw_selector(tmp_path: Path, taps: tuple[int, ...]) -> None:
    official = DFlash2Geometry.glimmer_official()
    assert official.logit_scale == official.final_logit_softcapping == 0
    cfg = replace(
        DFlash2Geometry.tiny_synthetic(),
        target_layers=taps,
        logit_scale=official.logit_scale,
        final_logit_softcapping=official.final_logit_softcapping,
    )
    tiny = make_tiny_dflash2_inputs(tmp_path, geometry=cfg, seed=17)
    model = load_dflash2_control(tiny.source, tiny.baseline, tiny.target_tables, gate_up_bits=8)
    exported = tmp_path / "draft.gguf"
    export_dflash2_w1ax(model, exported)
    reloaded, _ = reload_dflash2_w1ax(exported, tiny.target_tables)
    cap, windows, _ = tiny.corpus.sample(0)
    anchors = tuple(w.anchor for w in windows[:2])
    for drafter in (model, reloaded):
        assert drafter.geometry.target_layers == taps
        assert drafter.fusion.operand.shape == (cfg.hidden, len(taps) * cfg.hidden)
        hidden = drafter.group_hidden(cap.features, cap.tokens, anchors, slots=4)
        raw = torch.nn.functional.linear(hidden.to(drafter.lm_head.dtype), drafter.lm_head).float()
        assert torch.equal(raw, drafter.scores(hidden))
        known = torch.tensor([cap.tokens[i] for i in anchors])
        candidates, scores, _ = drafter.selector_lattice(hidden, known)
        assert drafter.selector_hidden is not None
        assert drafter.selector_successor is not None
        assert drafter.selector_predecessor is not None
        gate = drafter.selector_hidden(hidden.flatten(0, 1)).view(
            *hidden.shape[:2], cfg.selector_rank
        )
        walks = []
        for b, pred in enumerate(known):
            walked = []
            for j in range(1, hidden.shape[1]):
                vals, ids = raw[b, j].topk(cfg.selector_top_k)
                corrected = vals + drafter.selector_successor[ids] @ (
                    drafter.selector_predecessor[pred] * gate[b, j]
                )
                pred = ids[corrected.argmax()]
                walked.append(int(pred))
            walks.append(walked)
        assert greedy_walk_lattice(candidates, scores) == walks


def test_glimmer_width_and_label_accounting(tmp_path: Path) -> None:
    from bitdraft.glimmer.trainer.dflash2_trainer import DFlash2TrainConfig, DFlash2Trainer

    inputs = make_tiny_dflash2_inputs(tmp_path, slots=6)
    model = load_dflash2_control(inputs.source, inputs.baseline, inputs.target_tables)
    config = DFlash2TrainConfig(tmp_path / "fit", updates=2, slots=4)
    trainer = DFlash2Trainer(model, inputs.corpus, config)
    capture, windows, _ = inputs.corpus.sample(0)
    with pytest.raises(ValueError, match="width"):
        trainer.update(capture, windows, slots=6)
    assert not trainer.optimizer.state
    assert trainer.updates == trainer.clocks.observed_labels == 0
    trainer.update(capture, windows, slots=4, piece_limit=2)
    assert trainer.clocks.observed_labels == trainer.clocks.dataset_labels == 3 * len(windows)
    trainer.step()
    assert trainer.clocks.observed_labels == trainer.clocks.dataset_labels == 6 * len(windows)
    checkpoint = trainer.save_checkpoint()
    wider = DFlash2Trainer(model, inputs.corpus, replace(config, slots=6))
    with pytest.raises(ValueError, match="recipe mismatch"):
        wider.restore(checkpoint)
    assert not wider.optimizer.state


@torch.no_grad()
def test_glimmer_history_visibility(tmp_path: Path) -> None:
    tiny = make_tiny_dflash2_inputs(tmp_path, geometry=DFlash2Geometry.tiny_synthetic(), seed=214)
    model = load_dflash2_control(tiny.source, tiny.baseline, tiny.target_tables)
    cap, _, _ = tiny.corpus.sample(0)
    anchors = (5, 7)

    def run(data: torch.Tensor, history: int | None, sinks: int = 0) -> torch.Tensor:
        return model.group_hidden(data, cap.tokens, anchors, slots=4, history=history, sinks=sinks)

    x = cap.features.clone()
    y = x.clone()
    y[:3] = 0
    assert torch.equal(run(x, 64), run(x, None))
    assert not torch.equal(run(x, None), run(y, None))
    assert torch.equal(run(x, 2), run(y, 2))
    assert not torch.equal(run(x, 2, 1), run(y, 2, 1))
    y = x.clone()
    y[5:] = 0
    assert torch.equal(run(x, 2)[0], run(y, 2)[0])
    assert not torch.equal(run(x, 2)[1], run(y, 2)[1])
    for n, k in [(-1, 0), (1, -1), (None, 1)]:
        with pytest.raises(ValueError):
            run(x, n, k)

    def mixed(data: torch.Tensor, layers: tuple[int, ...]) -> torch.Tensor:
        return model.group_hidden(
            data, cap.tokens, anchors, slots=4, history=2, full_history_layers=layers
        )

    assert torch.equal(mixed(x, (0, 1)), run(x, None))
    assert torch.equal(mixed(x, ()), run(x, 2))
    assert not torch.equal(mixed(x, (0,)), mixed(x, (1,)))
    for layer in (0, 1):
        assert torch.equal(mixed(x, (layer,))[0], mixed(y, (layer,))[0])
        assert not torch.equal(mixed(x, (layer,)), mixed(x, ()))
    for layers in ((0, 0), (-1,), (2,)):
        with pytest.raises(ValueError, match="invalid full history layers"):
            mixed(x, layers)


@torch.no_grad()
def test_glimmer_history_respects_native_window(tmp_path: Path) -> None:
    geometry = DFlash2Geometry.tiny_synthetic(window=4)
    tiny = make_tiny_dflash2_inputs(tmp_path, geometry=geometry, seed=214)
    model = load_dflash2_control(tiny.source, tiny.baseline, tiny.target_tables)
    cap, _, _ = tiny.corpus.sample(0)
    x = cap.features.clone()
    x[:4] = 0

    def run(data: torch.Tensor, layers: tuple[int, ...]) -> torch.Tensor:
        return model.group_hidden(
            data, cap.tokens, (7,), slots=4, history=1, full_history_layers=layers
        )

    for layers in ((0,), (1,), (0, 1)):
        assert torch.equal(run(cap.features, layers), run(x, layers))
    native = model.group_hidden(cap.features, cap.tokens, (7,), slots=4)
    assert torch.equal(native, run(x, (0, 1)))
    assert not torch.equal(native, run(x, ()))
