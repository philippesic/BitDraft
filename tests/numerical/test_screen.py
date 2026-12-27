from dataclasses import replace
from pathlib import Path

import pytest

from bitdraft.config import Sample, TrainConfig
from bitdraft.data.protection import canonical_identity
from bitdraft.data.screen import admission
from bitdraft.io import (
    Record,
    file_ref,
    read_json,
    record,
    resolve_ref,
    sequence,
    string,
    write_json,
)
from bitdraft.model.shortlist import label_frequencies
from bitdraft.supervision import prompt_identity, record_names
from bitdraft.train.dataset import TrainingCorpus
from bitdraft.train.trainer import run_training
from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry


def _bound(tmp_path: Path, manifest: Record, row: Record, other: Record, purpose: str) -> Path:
    meta = read_json(resolve_ref(row["metadata"], tmp_path, verify=True))
    peer = read_json(resolve_ref(other["metadata"], tmp_path, verify=True))
    blocked = sorted({"heldout24", prompt_identity(peer), *record_names(other)})
    screen = admission(
        row,
        prompt_identity(meta),
        string(manifest["target_sha256"]),
        canonical_identity(blocked),
        purpose,
        "a" * 64,
        "b" * 64,
    )
    meta["screen_sha256"] = canonical_identity(screen)
    row = row | dict(
        screen=screen, metadata=file_ref(write_json(tmp_path / (purpose + "-meta.json"), meta))
    )
    return write_json(
        tmp_path / (purpose + ".json"),
        manifest | dict(records=[row], expected_train=1, protected=blocked),
    )


def test_disjoint_screened_calibration_and_matched_exposure(tmp_path: Path) -> None:
    geometry = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path, geometry=geometry, records=2)
    manifest = read_json(inputs.corpus)
    a, b = (record(r) for r in sequence(manifest["records"]))
    fit = _bound(tmp_path, manifest, a, b, "fit")
    calibration = _bound(tmp_path, manifest, b, a, "calibration")
    with pytest.raises(ValueError, match="screen"):
        label_frequencies(calibration)
    with pytest.raises(ValueError, match="screen"):
        TrainingCorpus(calibration)
    raw = read_json(fit)
    row = record(sequence(raw["records"])[0])
    for bad in (
        {"group": "other"},
        {"screen": None},
        {"matched_anchors": [4, 4]},
        {"matched_anchors": [3]},
        {"matched_anchors": [24]},
    ):
        path = write_json(tmp_path / "bad.json", raw | dict(records=[row | bad]))
        with pytest.raises(ValueError):
            TrainingCorpus(path, min_labels=3)
        with pytest.raises(ValueError):
            label_frequencies(path)
    matched = write_json(
        tmp_path / "matched.json", raw | dict(records=[row | {"matched_anchors": [4, 7]}])
    )
    assert sum(count for _, count in label_frequencies(matched)) == 6
    with TrainingCorpus(matched, shape=geometry, min_labels=3, verify=True) as corpus:
        assert corpus.unique_positions == 6 and corpus.count == 2
        assert [window.anchor for window in corpus.sample(0)[1]] == [4, 7]
    cfg = TrainConfig(
        inputs.source,
        inputs.baseline,
        inputs.vocabulary,
        matched,
        tmp_path / "run",
        geometry=geometry.to_dict(),
        device="cpu",
        min_labels=3,
        updates=1,
        calibration=Sample(1, 2, 7),
        calibration_corpus=calibration,
        telemetry=False,
    )
    with pytest.raises(ValueError, match="separate calibration"):
        run_training(replace(cfg, calibration_corpus=None))
    with pytest.raises(ValueError, match="screen"):
        run_training(replace(cfg, calibration_corpus=matched))
    run_training(cfg)
    selected = record(read_json(cfg.output / "calibration.json")["sample"])
    assert [record(r)["id"] for r in sequence(selected["rows"])] == [b["id"]]
