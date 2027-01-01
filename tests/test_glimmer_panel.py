import importlib
import json
from pathlib import Path

import pytest

from bitdraft.eval.metrics import totals
from bitdraft.io import read_json, record, write_json
from bitdraft.runtime.server import launch_server, port_number


def test_glimmer_export_placement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    serving = importlib.import_module("native.glimmer.probes.serving")
    file = tmp_path / "dev.gguf"
    spec = "-32-q4_0-gpu"
    control = serving.command("custom" + spec, tmp_path, None, 1234, file)
    rules = control[control.index("-otd") + 1].split(",")
    assert len(rules) == 4 and "selector" in rules[0]
    for i, arm in enumerate(("gpu_fc", "gpu_down", "gpu_attn"), 1):
        with pytest.raises(ValueError):
            serving.command(arm + spec, tmp_path, None, 1234)
        args = serving.command(arm + spec, tmp_path, None, 1234, file)
        expected = control.copy()
        expected[expected.index("-otd") + 1] = ",".join(rules[:i] + rules[i + 1 :])
        assert args == expected
    for arm, cpu in (("gpu_fc_attn", [rules[0], rules[2]]), ("gpu_body", rules[:1])):
        args = serving.command(arm + spec, tmp_path, None, 1234, file)
        assert args[args.index("-otd") + 1].split(",") == cpu
    matched = serving.command("matched" + spec, tmp_path, None, 1234)
    matched[matched.index("-ngld") + 1] = "3"
    assert serving.command("matched3" + spec, tmp_path, None, 1234) == matched
    for arm in ("target", "custom"):
        default = serving.command(arm + spec, tmp_path, None, 1234, file)
        key = "GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV="
        default[default.index(key + "8")] = key + "1"
        assert serving.command(arm + spec, tmp_path, None, 1234, file, 1) == default


def test_panel_http_and_replay(
    tmp_path: Path, fake_llama_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    panel = importlib.import_module("native.glimmer.probes.panel")
    cases = [
        dict(
            key=f"{i:06d}",
            index=i,
            category="code",
            thinking=False,
            ids=[7, i],
            cap=cap,
            warmup=i == 0,
        )
        for i, cap in enumerate((24, 12, 32))
    ]
    for arm in ("target", "down", "matched", "custom"):
        folder = tmp_path / (arm + panel.SETTING)
        port = port_number()
        export = tmp_path / "test.gguf"
        argv = panel.serving.command(folder.name, fake_llama_server.parent, None, port, export)
        if arm == "target":
            assert "-md" not in argv and argv[argv.index("--spec-type") + 1] == "none"
        else:
            assert argv[argv.index("-ngld") + 1] == ("2" if arm == "matched" else "99")
            if arm == "custom":
                assert argv[argv.index("-md") + 1] == str(export)
        with launch_server(
            argv, fake_llama_server.parent, folder / "server.log", port, device="cpu"
        ):
            for case in cases:
                panel.complete(port, folder, case)
        rows = panel.measure(folder, cases)
        summary = totals(rows)
        assert [r["index"] for r in rows] == [1, 2]
        assert summary["tokens"] == 23
        assert summary["tokens_per_second"] == 23 / sum(r["wall_seconds"] for r in rows)
        assert summary["acceptance"] == (None if arm == "target" else 2 / 3)
        assert [r["native"]["accepted"] for r in rows] == ([0, 0] if arm == "target" else [2, 2])
    folder = tmp_path / ("down" + panel.SETTING)
    path = folder / "000002.json"
    original = read_json(path)
    for key, value in (
        ("content", "drift"),
        ("tokens", [1]),
        ("stop", False),
        ("stop_type", "limit"),
        ("stopping_word", "!"),
    ):
        write_json(path, {**original, "response": {**record(original["response"]), key: value}})
        with pytest.raises(ValueError, match=f"000002 {key} differ"):
            panel.measure(folder, cases)
    write_json(path, original)
    log = folder / "server.log"
    log.write_text(log.read_text().replace("#acc tokens = 6", "#acc tokens = 5"))
    with pytest.raises(ValueError, match="independent final log disagree"):
        panel.measure(folder, cases)


def test_panel_teacher_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    panel = importlib.import_module("native.glimmer.probes.panel")
    path = tmp_path / "000015/row.json"
    case = dict(index=15, key="000015", id="terminal", ids=[23])

    def status(ids: list[int], stop: str) -> str:
        result = panel.teacher_comparison(tmp_path, case, dict(tokens=ids, stop_type=stop))
        return str(result["status"])

    assert status([1], "limit") == "missing"
    path.parent.mkdir()
    row = dict(
        order=15, input_tokens=[23, 1, 2], generated_tokens=[1, 2], stop_type="eos", next_id=200008
    )
    path.write_text(json.dumps(row))
    assert status([1], "limit") == "prefix"
    assert status([1, 2, 200008], "eos") == "equal"
    assert status([1, 2, 200001], "eos") == "mismatch"
    assert status([1, 200008], "eos") == "mismatch"
    assert status([1, 3], "limit") == "mismatch"
    assert status([1, 2, 3], "limit") == "mismatch"
    path.write_text(json.dumps({**row, "order": 16}))
    with pytest.raises(ValueError, match="identity"):
        status([1], "limit")
