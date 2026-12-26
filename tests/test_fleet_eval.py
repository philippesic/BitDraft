import pytest

from benchmarks.fleet_eval import brief, execute


def test_resolution_repairs_lookup_without_changing_host() -> None:
    for task, subject in (("launch", "python"), ("import", "fixture"), ("read", "source")):
        failure, diagnostic, expected = execute(task, subject, False)
        assert failure and expected in diagnostic
        code, output, _ = execute(task, subject, True)
        assert code == 0 and output == "ready"
    with pytest.raises(ValueError):
        execute("launch", "../escape", True)


def test_agent_brief_excludes_other_split_and_evidence(capsys: pytest.CaptureFixture[str]) -> None:
    brief("guided", "dev")
    dev = capsys.readouterr().out
    brief("guided", "holdout")
    holdout = capsys.readouterr().out
    assert "a launch python" in dev and "a launch python" not in holdout
    assert "i launch python" in holdout and "i launch python" not in dev
    assert "@" not in (dev + holdout).replace("@AGENTS.md", "")
