from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest
import torch

from bitdraft.io import Record, canonical_json, integer, number, record, sha256_bytes
from tools.glimmer_history import lattice_path
from tools.glimmer_probe import ARMS, Predictor, fit, metrics, summarize
from tools.glimmer_probe_data import (
    HISTORY,
    PIN,
    Example,
    admitted,
    anchor_range,
    diagnostic_family,
    families,
    prepare,
)


def test_frozen_diagnostic_matches_training_window() -> None:
    assert diagnostic_family("abc") and not diagnostic_family("foo")
    assert anchor_range("abc", 10, 24, 4) == range(17, 21)
    assert anchor_range("abc", 10, 14, 64) == range(10, 11)
    with pytest.raises(ValueError, match="no usable"):
        anchor_range("abc", 10, 13, 64)


def test_selector_paths_maximize_expected_prefix() -> None:
    scores = torch.randn(8, 4, 4, 4, generator=torch.Generator().manual_seed(22))
    cand = torch.arange(8 * 4 * 4).reshape(8, 4, 4)
    assert torch.equal(lattice_path(cand, scores, 1), cand[:, 1:, 0])
    for k in (2, 4):
        result = lattice_path(cand, scores, k, 1.0)
        probabilities = scores[:, 1:, :k, :k].softmax(-1)
        possible = list(product(range(k), repeat=3))
        values = []
        for a, b, c in possible:
            child = probabilities[:, 1, a, b] * (1 + probabilities[:, 2, b, c])
            values.append(probabilities[:, 0, 0, a] * (1 + child))
        best = torch.stack(values).argmax(0)
        indices = torch.tensor(possible)[best]
        assert torch.equal(result, cand[:, 1:].gather(2, indices[..., None]).squeeze(2))
    assert not torch.equal(lattice_path(cand, scores, 4), result)
    for invalid in (0, 5):
        with pytest.raises(ValueError, match="path settings"):
            lattice_path(cand, scores, invalid)


def test_greedy_probe_audit_and_family_boundaries(tmp_path: Path) -> None:
    seals = {"000000": "a" * 64, "000001": "b" * 64}
    for name, pin in seals.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "row.sha256").write_text(pin)
    report: Record = {
        "schema": "glimmer-train-answers-v1",
        "screen_sha256": PIN,
        "feature_checks": True,
        "expected": 2,
        "complete": True,
        "invalid": [],
        "retained": 1,
        "quarantine": [0],
        "sealed_rows_sha256": sha256_bytes(canonical_json(seals)),
    }
    assert admitted(tmp_path, 2, report) == {1: "b" * 64}
    with pytest.raises(ValueError, match="complete"):
        admitted(tmp_path, 2, {**report, "complete": False})
    (tmp_path / "000001" / "row.sha256").write_text("b" * 63 + "c")
    with pytest.raises(ValueError, match="inventory"):
        admitted(tmp_path, 2, report)
    rows: list[Record] = [
        {
            "id": f"row{i}",
            "source": "test",
            "group": f"grp{i}",
            "role": "train",
            "ancestry": "verified",
            "aliases": ["repository:foo"] if i < 2 else [],
            "token_sha256": f"{i:064x}",
        }
        for i in range(3)
    ]
    first, second, third = families(rows)
    assert first == second != third
    with pytest.raises(ValueError, match="heldout"):
        families([{**rows[0], "id": "heldout24"}])


def _examples() -> list[Example]:
    rows = []
    for i in range(72):
        token = 11 + i % 3
        features = torch.zeros(HISTORY + 4, 5, 8)
        features[HISTORY - 4, :, i % 3] = 1
        features[HISTORY:, :, 7] = 1
        tokens = (8,) * HISTORY + (7, token, token, token)
        rows.append(
            Example(f"family{i}", "code", HISTORY, tokens, features.flatten(1), f"{i:064x}")
        )
    return rows


def test_greedy_probe_offsets_oov_and_causal_inputs() -> None:
    rows = _examples()
    cpu = torch.device("cpu")
    data = prepare(rows, cpu, 8, 0, 16)
    assert len(data.fit) + len(data.diagnostic) == len(rows)
    assert set(data.families[data.fit].tolist()).isdisjoint(data.families[data.diagnostic].tolist())
    assert set(data.shortlist.tolist()) == {11, 12, 13}
    for index in data.diagnostic.tolist():
        row = rows[index]
        rows[index] = replace(row, tokens=(*row.tokens[:-3], 84, 85, 86))
    alternate = prepare(rows, cpu, 8, 0, 16)
    assert torch.equal(data.shortlist, alternate.shortlist)
    assert torch.equal(data.labels[data.fit], alternate.labels[alternate.fit])
    assert alternate.provenance["prefix_ceiling"] == 0.0
    anchors, memory = data.batch(data.fit, 4, (4,))
    assert bool((anchors == len(data.shortlist)).all())
    assert not bool(memory[:, 1:].any())
    assert torch.equal(memory[:, 0].argmax(-1), data.fit % 3)
    assert torch.equal(data.shortlist[data.labels[data.fit, 0]] - 11, data.fit % 3)
    positions = torch.eye(3).unsqueeze(0)
    assert metrics(positions, torch.tensor([[0, 3, 2]])).tolist() == [[1, 1, 0, 1]]
    assert torch.equal(prepare(rows, cpu, 8, 6, 16).history, prepare(rows, cpu, 8, 6, 16).history)


def test_d3_proxy_learns_history_and_blocks_teacher_forcing_at_evaluation() -> None:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        data = prepare(_examples(), torch.device("cpu"), 1, 0, 16)
        results = {}
        sizes = []
        for arm in ("latest", "anchor", "fixed4", "fixed16", "attention16", "conditioned"):
            report, scores = fit(data, arm, 13, 16, 12, 32, None)
            results[arm] = [scores]
            if arm in ("latest", "fixed4", "attention16"):
                sizes.append(integer(report["parameters"]))
        assert max(sizes) - min(sizes) < 150
        summary = summarize(data, results)
        assert number(record(summary["fixed4"])["delta_vs_latest"]) > 0.5
        assert number(record(summary["attention16"])["delta_vs_latest"]) > 0.5
        assert "delta_vs_fixed16_by_seed" in record(summary["attention16"])
        model = Predictor(ARMS["conditioned"], 8, 16, 3).eval()
        with pytest.raises(ValueError, match="teacher forcing"):
            model.forward(*data.batch(data.fit, 1, ARMS["conditioned"].taps), data.labels[data.fit])
    finally:
        torch.set_num_threads(threads)


def test_sign_and_recurrent_probe_controls() -> None:
    from tools.glimmer_probe import SignLinear

    layer = SignLinear(3, 1, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0, -3.0, 2.0]]))
    x = torch.eye(3)
    result = layer(x)
    assert result.tolist() == [[2.0], [-2.0], [2.0]]
    result.sum().backward()
    assert layer.weight.grad is not None and torch.equal(
        layer.weight.grad, torch.ones_like(layer.weight)
    )
    recurrent = Predictor(ARMS["recurrent"], 8, 16, 3).eval()
    anchored = torch.tensor([0, 1])
    memory = torch.ones(2, 1, 40)
    before = recurrent(anchored, memory)
    assert recurrent.transition is not None
    with torch.no_grad():
        recurrent.transition.weight.zero_()
    after = recurrent(anchored, memory)
    assert torch.equal(before[:, 0], after[:, 0]) and not torch.equal(before[:, 1:], after[:, 1:])


def test_frozen_readout() -> None:
    from tools.glimmer_probe import SharedReadout

    inputs = torch.randn(4, 8)
    head = torch.randn(10, 12, requires_grad=True)
    readout = SharedReadout(8, head)
    out = readout(inputs)
    assert out.shape == (4, 10)
    assert torch.allclose(out, readout.norm(readout.project(inputs)) @ head.T)
    out.square().mean().backward()
    assert head.grad is None and readout.project.weight.grad is not None


def test_long_history_masks_before_prompt() -> None:
    examples = _examples()
    data = prepare(examples, torch.device("cpu"), 1, 0, 16, history=512)
    anchors, memory = data.batch(data.diagnostic[:3], 512, ARMS["read512"].taps)
    assert memory.shape == (3, 512, 40) and not memory[:, : 512 - HISTORY].any()
    assert torch.equal(memory[:, -4].view(3, 5, 8)[:, 0].argmax(-1), data.diagnostic[:3] % 3)
    for variant in ["read512", "mix512"]:
        model = Predictor(ARMS[variant], 8, 16, 3, expansion=8).eval()
        a = model(anchors, memory)
        with torch.no_grad():
            model.bias[: 512 - HISTORY].fill_(100.0)
        assert torch.equal(a, model(anchors, memory))
        assert torch.isfinite(a).all()
