from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import bitdraft.data.isolation as isolation
from bitdraft.cli import main as cli_main
from bitdraft.config import (
    EXACT_B1_GREEDY_PROFILE,
    QUALIFIED_RUNTIME_PROFILE,
    exact_b1_greedy_runtime_env,
    qualified_runtime_env,
)
from bitdraft.data.bank import select_retrain
from bitdraft.data.protection import canonical_identity, protected_names
from bitdraft.data.replay import capture, replay_and_fuse, replay_tokens
from bitdraft.data.sources import ADAPTERS, TRAINING_FILES
from bitdraft.data.tokenizer import Tokenizer, json_rows
from bitdraft.data.writer import load_bank, screen_row, write_bank
from bitdraft.eval.calibrate import Calibration
from bitdraft.eval.compare import (
    Comparison,
    FilePin,
    arm_session,
    run_comparison,
    verify_cuda_witness,
)
from bitdraft.eval.live import Sandbox, execute_task, run_live
from bitdraft.eval.suite13 import validate_runtime_env
from bitdraft.io import (
    Record,
    canonical_json,
    file_ref,
    integer,
    number,
    read_json,
    record,
    resolve_ref,
    sequence,
    sha256_file,
    write_json,
)
from bitdraft.model.shortlist import label_frequencies
from bitdraft.runtime.server import launch_server, port_number, ready, server_argv
from bitdraft.train.dataset import TrainingCorpus
from bitdraft.train.fusing import fuse_corpus
from bitdraft.wsp.quantize import load_wsp_capture
from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry


def test_training_imports_without_cli_initialization() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from bitdraft.train import Trainer; from bitdraft.data import replay_tokens",
        ],
        check=True,
    )


def test_local_runtime_relative_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    git_vars = subprocess.check_output(["git", "rev-parse", "--local-env-vars"], text=True)
    for name in git_vars.splitlines():
        monkeypatch.delenv(name, raising=False)
    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=source, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "--allow-empty",
            "-qm",
            "Fixture",
        ],
        cwd=source,
        check=True,
    )
    build = tmp_path / "build"
    binaries = build / "bin"
    binaries.mkdir(parents=True)
    (binaries / "llama-server").write_bytes(b"server")
    (binaries / "libllama.so").write_bytes(b"library")
    (build / "CMakeCache.txt").write_text(
        f"CMAKE_HOME_DIRECTORY:INTERNAL={source}\nCMAKE_CACHEFILE_DIR:INTERNAL={build}\n"
    )
    monkeypatch.chdir(tmp_path)
    assert cli_main(["local-runtime", "source", "build", "out"]) == 0
    manifest = read_json(tmp_path / "out/runtime.json")
    assert manifest["source_bundle"] == file_ref(tmp_path / "out/source.tar.gz")


def test_child_death_pact_and_server_lifecycle(
    tmp_path: Path, fake_llama_server: Path, fake_nvidia_smi: Path
) -> None:
    pid_file = tmp_path / "child.pid"
    parent = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import os, subprocess, sys, time; "
                "p = subprocess.Popen([sys.executable, '-B', '-m', 'bitdraft.runtime.child', "
                "str(os.getpid()), sys.executable, '-c', 'import time; time.sleep(60)']); "
                f"open({str(pid_file)!r}, 'w').write(str(p.pid)); "
                "time.sleep(60)"
            ),
        ]
    )
    deadline = time.monotonic() + 5.0
    while not pid_file.exists() or not pid_file.read_text().strip():
        assert time.monotonic() < deadline
        time.sleep(0.05)
    child_pid = int(pid_file.read_text().strip())
    parent.send_signal(signal.SIGKILL)
    parent.wait(timeout=5)
    deadline = time.monotonic() + 5.0
    while Path(f"/proc/{child_pid}").exists():
        if time.monotonic() >= deadline:
            os.kill(child_pid, signal.SIGKILL)
            pytest.fail("child process survived parent SIGKILL despite PR_SET_PDEATHSIG")
        time.sleep(0.05)

    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target")
    port = port_number()
    log_path = tmp_path / "srv" / "server.log"
    argv = server_argv(fake_llama_server, target, port, context=1024)
    with launch_server(argv, fake_llama_server.parent, log_path, port, device="cuda") as active:
        assert active == port and ready(active)
    assert read_json(log_path.parent / "release.json")["reaped"] is True
    assert not ready(port)


def test_write_bank_end_to_end_and_tamper_refusal(
    tmp_path: Path, fake_llama_server: Path, fake_tokenizer: Path, fake_nvidia_smi: Path
) -> None:
    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target-weights")

    bank_dir = tmp_path / "bank"
    bank_dir.mkdir()
    write_json(
        bank_dir / "protection.json",
        {"schema": "bank-protection-v1", "identities": ["heldout24", "dev-secret"]},
    )
    repo, lic, rev, _adapter = ADAPTERS["wildchat"]
    approved_sha = next(iter(TRAINING_FILES["wildchat"]))
    rows: list[Record] = []
    with Tokenizer(fake_tokenizer, target, tmp_path / "prep-tok.log") as tok:
        for i in range(2):
            msgs: list[Record] = [{"role": "user", "content": f"Explain item {i}."}]
            rendered = tok.render(msgs, [], thinking=False)
            toks = tok.tokenize(rendered)
            rows.append(
                {
                    "id": f"train-{i}",
                    "group": f"grp-{i}",
                    "source": "wildchat",
                    "source_key": f"sk-{i}",
                    "source_sha256": approved_sha,
                    "source_license": lic,
                    "repository": repo,
                    "license": lic,
                    "revision": rev,
                    "category": "general",
                    "subtype": "conversation",
                    "convention": "native",
                    "role": "train",
                    "ancestry": "verified",
                    "split": f"sp-{i}",
                    "aliases": [f"al-{i}"],
                    "messages": msgs,
                    "tools": [],
                    "thinking": False,
                    "sampling": None,
                    "output_cap": 16,
                    "input_tokens": len(toks),
                    "token_sha256": canonical_identity({"tokens": list(toks)}),
                    "template_sha256": tok.template_sha256,
                }
            )
    (bank_dir / "bank.jsonl").write_text(
        "".join(canonical_json(row).decode("utf-8") for row in rows), encoding="utf-8"
    )
    extra = write_json(tmp_path / "extra.json", {"identities": ["sp-0"]})
    with pytest.raises(ValueError, match="additional TRAIN"):
        load_bank(bank_dir / "bank.jsonl", "train", 42, exclusions=extra)
    followup = bank_dir / "bad-history.jsonl"
    followup.write_bytes(
        canonical_json(
            rows[0]
            | {
                "messages": [
                    *sequence(rows[0]["messages"]),
                    {"role": "assistant", "content": "no"},
                    {"role": "user", "content": "continue"},
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="WildChat"):
        load_bank(followup, "train", 42)

    spec_path = write_json(
        tmp_path / "write-spec.json",
        {
            "schema": "bank-writing-v1",
            "binary": file_ref(fake_llama_server, base=tmp_path),
            "tokenizer": file_ref(fake_tokenizer, base=tmp_path),
            "target": file_ref(target, base=tmp_path),
            "bank": file_ref(bank_dir / "bank.jsonl", base=tmp_path),
            "eog_ids": [99],
            "role": "train",
            "first": 0,
            "count": 2,
            "seed": 8101,
            "concurrency": 1,
            "slot_context": 1024,
            "shard_records": 2,
            "context_checkpoints": False,
        },
    )
    out = tmp_path / "written"
    result = write_bank(spec_path, out)
    assert result["status"] == "complete"
    assert sorted(str(x) for x in sequence(result["row_ids"])) == ["train-0", "train-1"]
    assert write_bank(spec_path, out) == result

    forbid_ok = write_json(
        tmp_path / "forbid-ok.json", read_json(spec_path) | {"forbidden_ids": [248045]}
    )
    assert write_bank(forbid_ok, tmp_path / "forbid-ok")["status"] == "complete"
    forbid_hit = write_json(
        tmp_path / "forbid-hit.json", read_json(spec_path) | {"forbidden_ids": [10]}
    )
    with pytest.raises(ValueError, match="control token"):
        write_bank(forbid_hit, tmp_path / "forbid-hit")

    unpinned = write_json(
        tmp_path / "bare.json",
        read_json(spec_path) | {"target": target.name, "bank": "bank/bank.jsonl"},
    )
    bare_out = tmp_path / "bare"
    write_bank(unpinned, bare_out)
    target.write_bytes(b"fake-changed-model")
    with pytest.raises(ValueError, match="teacher"):
        write_bank(unpinned, bare_out)
    target.write_bytes(b"fake-target-weights")
    original = (bank_dir / "bank.jsonl").read_bytes()
    (bank_dir / "bank.jsonl").write_bytes(original.replace(b"Explain item", b"Rewrite item"))
    with pytest.raises(ValueError, match="bank rows"):
        write_bank(unpinned, bare_out)
    (bank_dir / "bank.jsonl").write_bytes(original)

    shard = out / "shards" / "streams-00000.json"
    shard.write_bytes(shard.read_bytes() + b" ")
    with pytest.raises(ValueError):
        write_bank(spec_path, out)

    leaked_dir = tmp_path / "leaked-bank"
    leaked_dir.mkdir()
    write_json(
        leaked_dir / "protection.json",
        {"schema": "bank-protection-v1", "identities": ["heldout24"]},
    )
    leaked_rows = [rows[0] | {"aliases": ["heldout24"]}]
    (leaked_dir / "bank.jsonl").write_text(
        "".join(canonical_json(row).decode("utf-8") for row in leaked_rows), encoding="utf-8"
    )
    leaked_spec = write_json(
        tmp_path / "leaked-spec.json",
        read_json(spec_path)
        | {"bank": file_ref(leaked_dir / "bank.jsonl", base=tmp_path), "count": 1},
    )
    with pytest.raises(ValueError, match="protected"):
        write_bank(leaked_spec, tmp_path / "leaked-out")


def _comparison_spec(
    tmp_path: Path,
    fake_llama_server: Path,
    drafter_name: str,
) -> Path:
    lib = tmp_path / "libggml.so"
    lib.write_bytes(b"fake-lib")
    source = write_json(
        tmp_path / "runtime-build.json",
        {
            "verification_trace": False,
            "artifacts": [
                FilePin.capture(fake_llama_server).to_record(),
                FilePin.capture(lib).to_record(),
            ],
        },
    )
    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target")
    drafter = tmp_path / drafter_name
    drafter.write_bytes(b"fake-drafter")
    workload = write_json(
        tmp_path / "workload.json",
        {
            "schema": 1,
            "tasks": [
                {
                    "id": f"task-{i}",
                    "group": f"grp-{i}",
                    "role": "dev",
                    "category": "code" if i < 2 else "math",
                    "messages": [{"role": "user", "content": f"Solve item {i}."}],
                    "output_cap": 8,
                }
                for i in range(4)
            ],
        },
    )
    return write_json(
        tmp_path / f"compare-{drafter_name}.json",
        {
            "schema": "native-comparison-v1",
            "source": FilePin.capture(source).to_record(),
            "binary": FilePin.capture(fake_llama_server).to_record(),
            "libraries": [FilePin.capture(lib).to_record()],
            "target": FilePin.capture(target).to_record(),
            "arms": [
                {"name": "target", "drafter": None},
                {"name": "cand", "drafter": FilePin.capture(drafter).to_record()},
            ],
            "workload": FilePin.capture(workload).to_record(),
            "repeats": 1,
            "warmups": 1,
            "context": 1024,
            "depth": 3,
            "role": "dev",
            "tier": "screen",
        },
    )


def test_run_comparison_matching_greedy_mismatch_and_cli_dispatch(
    tmp_path: Path,
    fake_llama_server: Path,
    fake_nvidia_smi: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ok_spec = _comparison_spec(tmp_path, fake_llama_server, "cand.gguf")
    rc = cli_main(["compare", str(ok_spec), str(tmp_path / "cmp-ok")])
    assert rc == 0
    result = record(json.loads(capsys.readouterr().out))
    assert result["status"] == "complete"
    rows = [record(r) for r in sequence(result["rows"])]
    assert len(rows) == 8 and all(r["correct"] is True for r in rows)
    cand_rows = [r for r in rows if r["arm"] == "cand"]
    expected_tps = sum(integer(r["tokens"]) for r in cand_rows) / sum(
        number(r["wall_seconds"]) for r in cand_rows
    )
    cand_summary = record(record(result["summary"])["cand"])
    assert number(cand_summary["tokens_per_second"]) == pytest.approx(expected_tps)

    bad_spec = _comparison_spec(tmp_path, fake_llama_server, "mismatch.gguf")
    with pytest.raises(ValueError, match="mismatch"):
        run_comparison(bad_spec, tmp_path / "cmp-bad")
    assert (tmp_path / "cmp-bad" / "failure.json").is_file()


def test_comparison_rechecks_target_after_successful_responses(
    tmp_path: Path, fake_llama_server: Path, fake_nvidia_smi: Path
) -> None:
    spec = _comparison_spec(tmp_path, fake_llama_server, "change-target.gguf")
    out = tmp_path / "changed"
    with pytest.raises(ValueError, match="artifact sha256 mismatch"):
        run_comparison(spec, out)
    assert read_json(out / "failure.json")["completed_requests"] == 8
    assert not (out / "result.json").exists()


def test_exact_b1_greedy_compare_path_witness_and_mode_isolation(
    tmp_path: Path,
    fake_llama_server: Path,
    fake_nvidia_smi: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lib_path = tmp_path / "libggml.so"
    witness_server = tmp_path / "witness-bin" / "llama-server"
    witness_server.parent.mkdir(exist_ok=True)
    witness_server.write_text(
        f"#!{sys.executable}\n"
        "import json, mmap, os, runpy, sys\n"
        "obs = {\n"
        "    k: v for k, v in sorted(os.environ.items()) if k.startswith(('BITDRAFT_', 'GGML_'))\n"
        "}\n"
        "print('CHILD_ENV=' + json.dumps(obs, sort_keys=True), flush=True)\n"
        f"_fh = open({str(lib_path)!r}, 'rb')\n"
        "_mm = mmap.mmap(_fh.fileno(), 0, access=mmap.ACCESS_READ)\n"
        "try:\n"
        f"    sys.argv[0] = {str(fake_llama_server)!r}\n"
        f"    runpy.run_path({str(fake_llama_server)!r}, run_name='__main__')\n"
        "finally:\n"
        "    _mm.close()\n"
        "    _fh.close()\n",
        encoding="utf-8",
    )
    witness_server.chmod(0o755)

    def _child_logged_env(log_path: Path) -> dict[str, str]:
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("CHILD_ENV="):
                parsed = record(json.loads(line.removeprefix("CHILD_ENV=")))
                return {k: str(v) for k, v in parsed.items()}
        raise AssertionError(f"missing CHILD_ENV line in {log_path}")

    base_spec_path = _comparison_spec(tmp_path, witness_server, "cand.gguf")
    base_raw = read_json(base_spec_path)

    # Verify child.py resolves from a non-repo cwd with no PYTHONPATH and hostile ambient env.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setenv("BITDRAFT_WIDE_MMVQ", "34")
    monkeypatch.setenv("BITDRAFT_WIDE_MMVQ_MIN", "4")
    monkeypatch.setenv("BITDRAFT_PACK_DRAFT", "1")
    monkeypatch.setenv("BITDRAFT_GPU_TOP1", "0")
    monkeypatch.setenv("GGML_CUDA_GRAPH_CHUNK_SIZE", "512")

    exact_expected = {
        **exact_b1_greedy_runtime_env(),
        "GGML_CUDA_DECODE_CONSISTENT": "32",
    }
    qualified_expected = {
        **qualified_runtime_env(1, speculative=True),
        "GGML_CUDA_DECODE_CONSISTENT": "32",
    }

    on_spec = write_json(
        tmp_path / "compare-b1-on.json",
        base_raw | {"runtime_env": EXACT_B1_GREEDY_PROFILE},
    )
    on_out = tmp_path / "cmp-b1-on"
    assert cli_main(["compare", str(on_spec), str(on_out)]) == 0
    on_result = record(json.loads(capsys.readouterr().out))
    assert on_result["status"] == "complete"
    assert on_result["runtime_env"] == exact_b1_greedy_runtime_env()
    assert record(on_result["protocol"])["runtime_env"] == exact_b1_greedy_runtime_env()
    for launch in [record(item) for item in sequence(on_result["launches"])]:
        cell = on_out / str(launch["cell"])
        assert launch["observed_runtime_env"] == exact_expected
        assert read_json(cell / "runtime-env.json") == exact_expected
        assert read_json(cell / "command.json")["runtime_env"] == exact_b1_greedy_runtime_env()
        assert _child_logged_env(cell / "server.log") == exact_expected

    dict_spec = write_json(
        tmp_path / "compare-b1-dict.json",
        base_raw | {"runtime_env": exact_b1_greedy_runtime_env()},
    )
    assert Comparison.load(dict_spec).uses_exact_b1_greedy()

    off_spec = write_json(
        tmp_path / "compare-b1-off.json",
        base_raw | {"runtime_env": QUALIFIED_RUNTIME_PROFILE},
    )
    off_out = tmp_path / "cmp-b1-off"
    assert cli_main(["compare", str(off_spec), str(off_out)]) == 0
    off_result = record(json.loads(capsys.readouterr().out))
    assert off_result["runtime_env"] == qualified_runtime_env(1, speculative=True)
    for launch in [record(item) for item in sequence(off_result["launches"])]:
        cell = off_out / str(launch["cell"])
        assert launch["observed_runtime_env"] == qualified_expected
        assert read_json(cell / "runtime-env.json") == qualified_expected
        assert _child_logged_env(cell / "server.log") == qualified_expected
        assert "GGML_CUDA_GRAPH_CHUNK_SIZE" not in _child_logged_env(cell / "server.log")
        assert "BITDRAFT_Q8_REUSE" not in _child_logged_env(cell / "server.log")
        assert "BITDRAFT_RS_OPT" not in _child_logged_env(cell / "server.log")

    default_out = tmp_path / "cmp-default"
    default_result = run_comparison(base_spec_path, default_out)
    assert "runtime_env" not in default_result
    assert "runtime_env" not in record(default_result["protocol"])
    for launch in [record(item) for item in sequence(default_result["launches"])]:
        cell = default_out / str(launch["cell"])
        assert "observed_runtime_env" not in launch
        assert not (cell / "runtime-env.json").exists()
        assert "runtime_env" not in read_json(cell / "command.json")
        assert _child_logged_env(cell / "server.log") == {"GGML_CUDA_DECODE_CONSISTENT": "32"}

    # Strict isolation of gate, sampled, live, inexact calibration, suite13, and bad switches.
    gate_workload = write_json(
        tmp_path / "gate-workload.json",
        {
            "schema": 1,
            "tasks": [
                {
                    "id": "g0",
                    "group": "g0",
                    "role": "confirmation",
                    "category": "code",
                    "messages": [{"role": "user", "content": "Solve g0."}],
                    "output_cap": 8,
                }
            ],
        },
    )
    gate_base = base_raw | {
        "role": "confirmation",
        "tier": "gate",
        "workload": FilePin.capture(gate_workload).to_record(),
    }
    for profile in (EXACT_B1_GREEDY_PROFILE, QUALIFIED_RUNTIME_PROFILE):
        bad_gate = write_json(
            tmp_path / f"gate-{profile}.json", gate_base | {"runtime_env": profile}
        )
        with pytest.raises(ValueError, match="frozen v1 gate"):
            Comparison.load(bad_gate)

    sampled_spec = write_json(
        tmp_path / "sampled-b1.json",
        base_raw
        | {
            "runtime_env": EXACT_B1_GREEDY_PROFILE,
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 0,
                "min_p": 0.0,
                "seeds": [8101],
                "qualification": None,
            },
        },
    )
    with pytest.raises(ValueError, match="exact greedy B1"):
        Comparison.load(sampled_spec)

    live_tier_spec = write_json(
        tmp_path / "live-tier-b1.json",
        base_raw | {"tier": "live", "runtime_env": EXACT_B1_GREEDY_PROFILE},
    )
    with pytest.raises(ValueError, match="live workflow"):
        Comparison.load(live_tier_spec)

    pilot_live_spec = write_json(
        tmp_path / "pilot-live-b1.json",
        base_raw | {"tier": "pilot", "runtime_env": EXACT_B1_GREEDY_PROFILE},
    )
    with pytest.raises(ValueError, match="live sandbox"):
        run_live(pilot_live_spec, tmp_path / "pilot-live-out")

    inexact_cal = write_json(
        tmp_path / "inexact-cal.json",
        {
            "schema": "depth-calibration-v1",
            "comparison": FilePin.capture(on_spec).to_record(),
            "drafter": record(sequence(base_raw["arms"])[1])["drafter"],
            "tasks": 2,
            "cost_tasks": 1,
            "survival_cap": 16,
            "cost_cap": 32,
            "max_depth": 3,
            "exact": False,
        },
    )
    with pytest.raises(ValueError, match="exact depth calibration"):
        Calibration.load(inexact_cal)

    loaded_on = Comparison.load(on_spec)
    with pytest.raises(ValueError, match="consistent=32"):
        with arm_session(loaded_on, loaded_on.arms[0], tmp_path / "bad-consistent", consistent=0):
            pass

    for idx, bad_env in enumerate(
        (
            exact_b1_greedy_runtime_env() | {"BITDRAFT_WIDE_MMVQ": "34"},
            exact_b1_greedy_runtime_env() | {"BITDRAFT_WIDE_MMVQ_MIN": "4"},
            exact_b1_greedy_runtime_env() | {"BITDRAFT_PACK_DRAFT": "1"},
            exact_b1_greedy_runtime_env() | {"GGML_CUDA_GRAPH_CHUNK_SIZE": "512"},
            {k: v for k, v in exact_b1_greedy_runtime_env().items() if k != "BITDRAFT_WIDE_MMVQ"},
            {"BITDRAFT_WIDE_MMVQ": "34"},
            {
                "BITDRAFT_PACK_DRAFT": "1",
                "BITDRAFT_PACK_FA_CONSISTENT": "1",
                "BITDRAFT_PACK_WSP_CONSISTENT": "1",
            },
        )
    ):
        bad_spec = write_json(tmp_path / f"bad-env-{idx}.json", base_raw | {"runtime_env": bad_env})
        with pytest.raises(ValueError, match="runtime_env"):
            Comparison.load(bad_spec)

    with pytest.raises(ValueError, match="runtime environment mismatch"):
        validate_runtime_env(exact_b1_greedy_runtime_env(), 1, speculative=True)

    # Verify real runtime-v15 pueue 1174 ON/OFF CUDA witness lines and wide-kernel rejection.
    q8_rs_cg0_spec_log = (
        "BITDRAFT_CUDA_WITNESS wide_nvfp4=0 wide_nvfp4_cols=0 wide_q6k=0 wide_q6k_cols=0 "
        "q8_hits=17333 q8_misses=20406 q8_invalid=3548 fa_kv_strm=0 fa_wide4=0 gdn_direct=4008\n"
    )
    q8_rs_cg0_tgt_log = (
        "BITDRAFT_CUDA_WITNESS wide_nvfp4=0 wide_nvfp4_cols=0 wide_q6k=0 wide_q6k_cols=0 "
        "q8_hits=8100 q8_misses=9200 q8_invalid=1200 fa_kv_strm=0 fa_wide4=0 gdn_direct=0\n"
    )
    ex_m9_cg0_log = (
        "BITDRAFT_CUDA_WITNESS wide_nvfp4=1225 wide_nvfp4_cols=2450 wide_q6k=10 wide_q6k_cols=20 "
        "q8_hits=17872 q8_misses=18632 q8_invalid=3595 fa_kv_strm=0 fa_wide4=0 gdn_direct=4008\n"
    )
    ctrl_zero_log = (
        "BITDRAFT_CUDA_WITNESS wide_nvfp4=0 wide_nvfp4_cols=0 wide_q6k=0 wide_q6k_cols=0 "
        "q8_hits=0 q8_misses=0 q8_invalid=0 fa_kv_strm=0 fa_wide4=0 gdn_direct=0\n"
    )
    parsed = verify_cuda_witness(loaded_on, q8_rs_cg0_spec_log, speculative=True)
    assert parsed is not None and parsed["q8_hits"] == 17333 and parsed["gdn_direct"] == 4008
    assert verify_cuda_witness(loaded_on, q8_rs_cg0_tgt_log, speculative=False) is not None
    with pytest.raises(ValueError, match="forbidden wide"):
        verify_cuda_witness(loaded_on, ex_m9_cg0_log, speculative=True)
    with pytest.raises(ValueError, match="q8_hits"):
        verify_cuda_witness(loaded_on, ctrl_zero_log, speculative=True)
    with pytest.raises(ValueError, match="gdn_direct"):
        verify_cuda_witness(loaded_on, q8_rs_cg0_tgt_log, speculative=True)
    with pytest.raises(ValueError, match="target-only gdn_direct"):
        verify_cuda_witness(loaded_on, q8_rs_cg0_spec_log, speculative=False)
    with pytest.raises(ValueError, match="missing BITDRAFT_CUDA_WITNESS"):
        verify_cuda_witness(
            replace(loaded_on, target_profile="bitdraft-1.3-nvfp4"),
            "no witness line\n",
            speculative=True,
        )
    loaded_off = Comparison.load(off_spec)
    assert verify_cuda_witness(loaded_off, ctrl_zero_log, speculative=True) is not None
    with pytest.raises(ValueError, match="unexpected optimization"):
        verify_cuda_witness(loaded_off, q8_rs_cg0_spec_log, speculative=True)


def test_live_execute_task_edits_sandbox_end_to_end(
    tmp_path: Path, fake_llama_server: Path, fake_nvidia_smi: Path
) -> None:
    target = tmp_path / "live-target.gguf"
    target.write_bytes(b"fake-live-target")
    port = port_number()
    argv = server_argv(fake_llama_server, target, port, context=2048)
    sandbox = Sandbox(
        tmp_path / "sandbox",
        {
            "schema": 1,
            "files": {"pkg/app.py": "def add(a: int, b: int) -> int:\n    return a - b\n"},
            "checks": (
                "import sys\n"
                "sys.path.insert(0, '/work')\n"
                "from pkg.app import add\n"
                "assert add(2, 3) == 5\n"
                "print('ACCEPTANCE_CHECKS_PASSED')\n"
            ),
        },
    )
    task: Record = {
        "id": "live-1",
        "messages": [{"role": "user", "content": "Fix add() in pkg/app.py."}],
        "output_cap": 64,
    }
    with launch_server(argv, fake_llama_server.parent, tmp_path / "live.log", port, device="cuda"):
        summary, _messages, responses = execute_task(
            port, task, sandbox, context=2048, speculative=False
        )
    assert summary["completed"] is True
    assert summary["turns"] == 2 and len(responses) == 2
    assert "return a + b" in sandbox.state()["pkg/app.py"]


def _approve(spec: Path, out: Path) -> None:
    report = isolation.audit(spec, out)
    assert report["pairs"] == 0
    decision = write_json(
        out / "review.json",
        dict(
            reviewer="test",
            semantic_review="clear",
            report_sha256=report["report"],
            false_positives={},
        ),
    )
    isolation.audit(spec, out / "approved", decision, True)


def _isolation_seam(
    root: Path, write_spec: Path, replay_spec: Path, corpus: Path, patch: pytest.MonkeyPatch
) -> None:
    target = sha256_file(root / "target.gguf")
    patch.setattr(isolation, "TARGET", target)
    patch.setattr(isolation, "CURRENT", root / "current.json")
    vocab = ["x"] * 50100
    vocab[200:218] = ["Ġanswer" + str(i) for i in range(18)]
    snapshot = root / "snapshot.jsonl"
    snapshot.write_bytes(
        canonical_json(
            dict(role="policy", row=dict(excluded=["heldout24"], suite=["reserved"], vocab=vocab))
        )
    )
    patch.setattr(isolation, "SNAPSHOT", sha256_file(snapshot))
    with pytest.raises(ValueError, match="missing active"):
        write_bank(write_spec, root / "written-out")
    spec = write_json(
        root / "audit.json",
        dict(
            schema=isolation.POLICY,
            snapshot=file_ref(snapshot),
            banks=[read_json(write_spec)["bank"]],
            streams=[],
            workloads=[],
            dev=[],
        ),
    )
    _approve(spec, root / "pre")
    assert write_bank(write_spec, root / "written-out")["status"] == "complete"
    with pytest.raises(ValueError, match="unaudited"):
        replay_tokens(replay_spec, root / "blocked")
    with pytest.raises(ValueError, match="unaudited"):
        label_frequencies(corpus)
    with pytest.raises(ValueError, match="unaudited"):
        TrainingCorpus(corpus, verify=True)
    first = record(sequence(read_json(corpus)["records"])[0])
    meta = resolve_ref(first["metadata"], corpus.parent, True)
    with pytest.raises(ValueError, match="unaudited"):
        load_wsp_capture(meta)
    post = write_json(
        root / "post.json", read_json(spec) | dict(streams=read_json(replay_spec)["streams"])
    )
    _approve(post, root / "post")
    assert replay_tokens(replay_spec, root / "verified")["records"] == 2
    assert label_frequencies(corpus)
    with TrainingCorpus(corpus, verify=True, min_labels=3) as dataset:
        assert len(dataset.rows) == 2
    assert load_wsp_capture(meta).anchors
    with pytest.raises(ValueError, match="screen purpose"):
        TrainingCorpus(corpus, verify=True, calibration_only=True)
    receipt = root / "written-out/shards/streams-00000.receipt"
    saved = receipt.read_bytes()
    receipt.write_bytes(saved + b" ")
    with pytest.raises(ValueError, match="pin mismatch"):
        label_frequencies(corpus)
    receipt.write_bytes(saved)
    original = read_json(meta)
    altered = original | dict(greedy_ids=[0] * len(sequence(original["greedy_ids"])))
    write_json(meta, altered)
    with pytest.raises(ValueError, match="supervision"):
        load_wsp_capture(meta)
    write_json(meta, original, indent=None)
    question = " ".join("answer" + str(i) for i in range(18))
    row = dict(
        role="confirmation",
        group="new",
        id="case",
        ancestry=dict(source_key="independent", source="import", token_sha256="1" * 64),
        messages=[dict(role="user", content=question)],
    )
    panel = write_json(root / "future.json", dict(schema=1, tasks=[row]))
    changed = write_json(root / "changed.json", read_json(post) | dict(workloads=[file_ref(panel)]))
    result = isolation.audit(changed, root / "future")
    assert result["pairs"] == 2
    report = read_json(root / "future/report.json")
    assert report["flagged_training"] == {"generated": 2}
    with pytest.raises(ValueError, match="cannot drop"):
        _approve(spec, root / "rollback")


def test_import_before_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_llama_server: Path
) -> None:
    spec = _comparison_spec(tmp_path, fake_llama_server, "candidate.gguf")
    comparison = Comparison.load(spec)
    comparison.verify()
    monkeypatch.setattr(isolation, "TARGET", comparison.target.sha256)
    monkeypatch.setattr(isolation, "CURRENT", tmp_path / "absent")
    with pytest.raises(ValueError, match="missing active"):
        comparison.verify()


@pytest.mark.parametrize("screened", [False, True])
def test_select_retrain_write_bank_and_replay_pipeline(
    screened: bool,
    tmp_path: Path,
    fake_llama_server: Path,
    fake_tokenizer: Path,
    fake_capture: Path,
    fake_nvidia_smi: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target-model")

    clean_questions = [f"Problem {k}: find {k + 3} * {k + 7} plus {k * 2 + 1}?" for k in range(30)]
    protected_q = "Protected math prompt that must never enter TRAIN or DEV."
    gate_q = "Gate benchmark prompt held out for confirmation testing."
    questions = [
        *clean_questions,
        clean_questions[0],
        clean_questions[0].upper(),
        "Send the solution to student@example.com immediately.",
        protected_q,
        gate_q,
    ]
    parquet_path = tmp_path / "orca-test.parquet"
    pq.write_table(pa.table({"question": questions}), parquet_path)

    repo, lic, rev, _adapter = ADAPTERS["orca-math"]
    monkeypatch.setitem(TRAINING_FILES["orca-math"], sha256_file(parquet_path), parquet_path.name)

    protected_key = canonical_identity({"orca-math": protected_q})
    exclusions_path = write_json(
        tmp_path / "exclusions.json",
        {"identities": ["heldout24", f"orca-math:{protected_key}"]},
    )
    gate_path = tmp_path / "gate.jsonl"
    gate_path.write_text(canonical_json({"text": gate_q}).decode("utf-8"), encoding="utf-8")
    select_spec = write_json(
        tmp_path / "select-spec.json",
        {
            "schema": "retrain-bank-v1",
            "target": file_ref(target, base=tmp_path),
            "tokenizer": file_ref(fake_tokenizer, base=tmp_path),
            "seed": 8101,
            "sources": [
                {
                    "kind": "orca-math",
                    "artifact": file_ref(parquet_path, base=tmp_path),
                    "repository": repo,
                    "revision": rev,
                    "license": lic,
                    "limit": len(questions),
                }
            ],
            "exclusions": [file_ref(exclusions_path, base=tmp_path)],
            "gate": [file_ref(gate_path, base=tmp_path)],
            "dev_permille": 250,
            "quotas": {"reasoning/arithmetic": 2},
            "dev_quotas": {"reasoning/arithmetic": 1},
            "thinking": {"reasoning": 0.0},
            "sampled": {"share": 0.0, "temperature": 0.7, "top_p": 0.9},
            "output_caps": {"default": 32},
            "conventions": ["native"],
            "maximum_input_tokens": 2048,
        },
    )
    bank_out = tmp_path / "bank-out"
    with monkeypatch.context() as scoped:
        scoped.setattr(isolation, "TARGET", sha256_file(target))
        with pytest.raises(ValueError, match="selection exclusions"):
            select_retrain(select_spec, tmp_path / "missing-gate")
        scoped.setattr(
            isolation,
            "SELECTION",
            {"exclusions": {sha256_file(exclusions_path)}, "gate": {sha256_file(gate_path)}},
        )
        proposed = tmp_path / "proposed"
        select_retrain(select_spec, proposed)
        candidates, _ = load_bank(proposed / "train.jsonl", "train", 8101)
        assert len(candidates) == 2 and all(
            record(r["screen"])["purpose"] == "fit" for r in candidates
        )
        assert len(load_bank(proposed / "dev.jsonl", "dev", 8101)[0]) == 1
    selected = select_retrain(select_spec, bank_out)
    assert selected["train"] == 2 and selected["dev"] == 1
    rejected = record(selected["rejected"])
    assert integer(rejected["protected"]) >= 1
    assert integer(rejected["contact_or_secret"]) >= 1
    assert integer(rejected["gate_overlap"]) >= 1
    assert integer(rejected["related_group"]) >= 1
    assert integer(rejected["duplicate_text"]) >= 1

    write_spec = write_json(
        tmp_path / "write-spec.json",
        {
            "schema": "bank-writing-v1",
            "binary": file_ref(fake_llama_server, base=tmp_path),
            "tokenizer": file_ref(fake_tokenizer, base=tmp_path),
            "target": file_ref(target, base=tmp_path),
            "bank": file_ref(bank_out / "bank.jsonl", base=tmp_path),
            "eog_ids": [99],
            "role": "train",
            "first": 0,
            "count": 2,
            "seed": 8101,
            "concurrency": 1,
            "slot_context": 1024,
            "shard_records": 2,
            "context_checkpoints": False,
        },
    )
    if screened:
        protection = canonical_identity(sorted(protected_names(bank_out / "protection.json")))
        rows_to_write = [
            screen_row(r, sha256_file(target), protection, "fit")
            for r in json_rows(bank_out / "bank.jsonl")
            if r["role"] == "train"
        ]
        selected_bank = bank_out / "screened.jsonl"
        selected_bank.write_bytes(b"".join(canonical_json(r) for r in rows_to_write))
        write_json(write_spec, read_json(write_spec) | {"bank": file_ref(selected_bank, tmp_path)})
        bad = bank_out / "forged.jsonl"
        bad.write_bytes(canonical_json(rows_to_write[0] | {"output_cap": 12}))
        wrong = write_json(
            tmp_path / "wrong.json",
            read_json(write_spec) | {"bank": file_ref(bad, tmp_path), "count": 1},
        )
        with pytest.raises(ValueError, match="screen"):
            write_bank(wrong, tmp_path / "invalid")
    written_out = tmp_path / "written-out"
    written = write_bank(write_spec, written_out)
    assert written["status"] == "complete"
    row_ids = [str(v) for v in sequence(written["row_ids"])]
    assert len(row_ids) == 2

    replay_spec = write_json(
        tmp_path / "replay-spec.json",
        {
            "schema": "token-replay-v1",
            "binary": file_ref(fake_capture, base=tmp_path),
            "target": file_ref(target, base=tmp_path),
            "streams": [file_ref(written_out / "shards" / "streams-00000.json", base=tmp_path)],
            "ids": row_ids,
            "feature_dtype": "float16",
            "context": 1024,
            "chunk": 32,
            "capture_limit_bytes": 64 * 1024 * 1024,
        },
    )
    replay_out = tmp_path / "replay-out"
    replayed = replay_tokens(replay_spec, replay_out)
    assert replayed["status"] == "complete" and replayed["records"] == 2
    assert (replay_out / "corpus.json").is_file()

    capture_spec = write_json(
        tmp_path / "capture-spec.json",
        {
            "schema": "native-hard-capture-v1",
            "binary": file_ref(fake_capture, tmp_path),
            "tokenizer": file_ref(fake_tokenizer, tmp_path),
            "target": file_ref(target, tmp_path),
            "bank": file_ref(bank_out / "bank.jsonl", tmp_path),
            "exclusions": file_ref(bank_out / "protection.json", tmp_path),
            "ids": row_ids,
            "feature_dtype": "float16",
            "context": 1024,
            "window_policy": "full15",
            "capture_limit_bytes": 64 * 1024 * 1024,
        },
    )
    capture(capture_spec, tmp_path / "direct")
    moved = tmp_path / "new" / "location"
    moved.mkdir(parents=True)
    for path in list(tmp_path.iterdir()):
        if path != moved.parent and path != fake_nvidia_smi.parent:
            path.rename(moved / path.name)
    replay_out = moved / replay_out.name
    replay_spec = moved / replay_spec.name
    direct = moved / "direct"
    relocated_bank = moved / bank_out.name
    for key in ("bank", "protection"):
        resolve_ref(read_json(relocated_bank / "result.json")[key], relocated_bank, True)
    assert write_bank(moved / write_spec.name, moved / written_out.name)["row_ids"] == row_ids
    capture(moved / capture_spec.name, direct)
    for root in (direct, replay_out):
        manifest = read_json(resolve_ref(read_json(root / "result.json")["corpus"], root, True))
        assert manifest["target_sha256"] == sha256_file(moved / target.name)
        assert [record(v)["id"] for v in sequence(manifest["records"])] == row_ids
        for entry in sequence(manifest["records"]):
            meta = resolve_ref(record(entry)["metadata"], root, True)
            assert meta.is_relative_to(root / "attempt-0")
            data = read_json(meta)
            resolve_ref(data["raw_capture"], meta.parent, True)
            if root == replay_out:
                resolve_ref(record(data["token_replay"])["source_metadata"], meta.parent, True)
    if screened:
        path = replay_out / "corpus.json"
        with monkeypatch.context() as patch:
            _isolation_seam(moved, moved / write_spec.name, replay_spec, path, patch)
        assert label_frequencies(path)
        with TrainingCorpus(path, verify=True, min_labels=3) as corpus:
            assert corpus.screened and len(corpus.rows) == 2
        for field, value in (("protected", ["heldout24"]), ("target_sha256", "a" * 64)):
            altered = write_json(replay_out / "changed.json", read_json(path) | {field: value})
            with pytest.raises(ValueError, match="screen|target"):
                label_frequencies(altered)
            with pytest.raises(ValueError, match="screen|target"):
                TrainingCorpus(altered, verify=True)
        receipt = moved / written_out.name / "shards" / "streams-00000.receipt"
        before = receipt.read_bytes()
        write_json(receipt, read_json(receipt) | {"binding": "wrong"})
        with pytest.raises(ValueError, match="shard"):
            replay_tokens(replay_spec, replay_out)
        receipt.write_bytes(before)
    saved = (direct / "progress.json").read_bytes()
    rows = sequence(read_json(direct / "progress.json")["records"])
    write_json(direct / "progress.json", {"records": rows[::-1]})
    with pytest.raises(ValueError, match="progress"):
        capture(moved / capture_spec.name, direct)
    first, second = (record(v) for v in rows)
    write_json(direct / "progress.json", {"records": [first | {"files": second["files"]}, second]})
    with pytest.raises(ValueError, match="selected bank row"):
        capture(moved / capture_spec.name, direct)
    (direct / "progress.json").write_bytes(saved)

    resumed = replay_tokens(replay_spec, replay_out)
    assert resumed["records"] == 2
    assert record(replayed["corpus"])["sha256"] == record(resumed["corpus"])["sha256"]
    assert len(list(replay_out.glob("attempt-*"))) == 2

    # Tampering with a materialized tap file must fail verification on resume.
    tap_file = replay_out / "attempt-0" / row_ids[0] / "layer-2.f16"
    tap_file.write_bytes(b"\xff" * 8)
    with pytest.raises(ValueError):
        replay_tokens(replay_spec, replay_out)


def test_reviewed_history_stays_in_one_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gzip

    from bitdraft.data.sources import COMPANIONS, candidate, reviewed_branches

    root = candidate(
        "oasst2",
        "tree",
        "tree",
        "conversation",
        "question",
        [{"role": "user", "content": "Initial prompt"}],
    )
    source = tmp_path / "trees.jsonl.gz"
    member = tmp_path / "train.parquet"
    kind = "oasst2-trees"
    pq.write_table(
        pa.table({"message_id": ["tree", "reply", "next"], "message_tree_id": ["tree"] * 3}), member
    )
    monkeypatch.setitem(COMPANIONS, kind, (member.name, sha256_file(member)))
    common: Record = {
        "synthetic": False,
        "model_name": None,
        "review_result": True,
        "deleted": False,
        "labels": {"pii": {"value": 0, "count": 2}},
    }
    follow = common | dict(
        message_id="next", role="prompter", text="Follow-up", parent_id="reply", replies=[]
    )
    reply = common | dict(
        message_id="reply",
        role="assistant",
        text="Answer",
        parent_id="tree",
        replies=[follow],
        rank=0,
    )

    def branch(change: Record) -> list[Record]:
        prompt = common | dict(
            message_id="tree",
            role="prompter",
            text="Initial prompt",
            parent_id=None,
            replies=[reply | change],
        )
        source.write_bytes(
            gzip.compress(canonical_json({"message_tree_id": "tree", "prompt": prompt}))
        )
        monkeypatch.setitem(TRAINING_FILES[kind], sha256_file(source), source.name)
        return list(reviewed_branches(source, {"tree": root}))

    (valid,) = branch({})
    assert valid["branch"] == ["tree", "reply", "next"] and len(sequence(valid["messages"])) == 3
    changes: tuple[Record, ...] = (
        {"review_result": None},
        {"parent_id": "other"},
        {"synthetic": True},
        {"deleted": True},
        {"role": "prompter"},
        {"labels": {}},
        {"rank": 1},
        {"message_id": "missing"},
        {"replies": [follow | {"parent_id": "wrong"}]},
        {"replies": [follow | {"model_name": "other"}]},
    )
    for change in changes:
        assert not branch(change)
    member.write_bytes(b"changed")
    with pytest.raises(ValueError, match="companion"):
        branch({})


def test_write_bank_opt_in_drafter_guards_and_replay_agreement(
    tmp_path: Path,
    fake_llama_server: Path,
    fake_tokenizer: Path,
    fake_capture: Path,
    fake_nvidia_smi: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target-weights")
    drafter = tmp_path / "w1m.gguf"
    drafter.write_bytes(b"fake-w1m-drafter")
    shortlist = tmp_path / "shortlist.i32"
    shortlist.write_bytes(b"fake-shortlist")

    bank_dir = tmp_path / "bank"
    bank_dir.mkdir()
    write_json(
        bank_dir / "protection.json",
        {"schema": "bank-protection-v1", "identities": ["heldout24"]},
    )
    repo, lic, rev, _adapter = ADAPTERS["oasst1"]
    approved_sha = next(iter(TRAINING_FILES["oasst1"]))
    rows: list[Record] = []
    with Tokenizer(fake_tokenizer, target, tmp_path / "prep-tok.log") as tok:
        for i in range(2):
            msgs: list[Record] = [{"role": "user", "content": f"Draft prompt {i}."}]
            rendered = tok.render(msgs, [], thinking=False)
            toks = tok.tokenize(rendered)
            rows.append(
                {
                    "id": f"train-{i}",
                    "group": f"grp-{i}",
                    "source": "oasst1",
                    "source_key": f"sk-{i}",
                    "source_sha256": approved_sha,
                    "source_license": lic,
                    "repository": repo,
                    "license": lic,
                    "revision": rev,
                    "category": "general",
                    "subtype": "conversation",
                    "convention": "native",
                    "role": "train",
                    "ancestry": "verified",
                    "split": f"sp-{i}",
                    "aliases": [f"al-{i}"],
                    "messages": msgs,
                    "tools": [],
                    "thinking": False,
                    "sampling": None,
                    "output_cap": 20,
                    "input_tokens": len(toks),
                    "token_sha256": canonical_identity({"tokens": list(toks)}),
                    "template_sha256": tok.template_sha256,
                }
            )
    greedy_bank = bank_dir / "greedy.jsonl"
    greedy_bank.write_text(
        "".join(canonical_json(row).decode("utf-8") for row in rows), encoding="utf-8"
    )
    sampled_bank = bank_dir / "sampled.jsonl"
    sampled_bank.write_text(
        "".join(
            canonical_json(
                row | {"sampling": {"temperature": 0.7, "top_p": 0.9, "seed": 9201}}
                if i == 1
                else row
            ).decode("utf-8")
            for i, row in enumerate(rows)
        ),
        encoding="utf-8",
    )

    base_spec: Record = {
        "schema": "bank-writing-v1",
        "binary": file_ref(fake_llama_server, base=tmp_path),
        "tokenizer": file_ref(fake_tokenizer, base=tmp_path),
        "target": file_ref(target, base=tmp_path),
        "bank": file_ref(greedy_bank, base=tmp_path),
        "eog_ids": [99],
        "role": "train",
        "first": 0,
        "count": 2,
        "seed": 8101,
        "concurrency": 1,
        "slot_context": 1024,
        "shard_records": 2,
        "context_checkpoints": False,
    }
    no_drafter_depth = write_json(tmp_path / "no-drafter.json", base_spec | {"depth": 3})
    with pytest.raises(ValueError, match="require a drafter"):
        write_bank(no_drafter_depth, tmp_path / "bad-no-drafter")

    spec_fields: Record = {
        "drafter": file_ref(drafter, base=tmp_path),
        "shortlist": file_ref(shortlist, base=tmp_path),
        "depth": 3,
        "speculation": "draft-dflash",
    }
    inexact = write_json(
        tmp_path / "inexact.json", base_spec | spec_fields | {"decode_consistent": False}
    )
    with pytest.raises(ValueError, match="decode_consistent"):
        write_bank(inexact, tmp_path / "bad-inexact")

    sampled_spec = write_json(
        tmp_path / "sampled.json",
        base_spec | spec_fields | {"bank": file_ref(sampled_bank, base=tmp_path)},
    )
    with pytest.raises(ValueError, match="greedy rows only"):
        write_bank(sampled_spec, tmp_path / "bad-sampled")

    for mode, reason in (("no-proposals", "no native draft"), ("extra-mode", "speculative mode")):
        faulty = tmp_path / f"{mode}.gguf"
        faulty.write_bytes(b"fake-drafter")
        fault_spec = write_json(
            tmp_path / f"{mode}.json", base_spec | {"drafter": file_ref(faulty, base=tmp_path)}
        )
        with pytest.raises(ValueError, match=reason):
            write_bank(fault_spec, tmp_path / mode)

    unwanted = tmp_path / "unwanted-draft.gguf"
    unwanted.write_bytes(target.read_bytes())
    bad_control = write_json(
        tmp_path / "bad-control.json", base_spec | {"target": file_ref(unwanted, base=tmp_path)}
    )
    with pytest.raises(ValueError, match="native draft counters"):
        write_bank(bad_control, tmp_path / "bad-control")
    monkeypatch.setenv("BITDRAFT_PREFILL", "1")
    monkeypatch.setenv("BITDRAFT_VECTOR", "1")
    multi = base_spec | {"concurrency": 2, "shard_records": 1}
    small = write_json(tmp_path / "small.json", multi | {"server_context": 2047})
    with pytest.raises(ValueError, match="separate KV slots"):
        write_bank(small, tmp_path / "too-small")
    assert not (tmp_path / "too-small").exists()
    control_spec = write_json(tmp_path / "control.json", multi)
    control = tmp_path / "control"
    with monkeypatch.context() as scoped:
        scoped.setattr(isolation, "TARGET", sha256_file(target))
        scoped.setattr(isolation, "CURRENT", tmp_path / "missing.json")
        scoped.delenv("BITDRAFT_VECTOR")
        with pytest.raises(ValueError, match="BITDRAFT_VECTOR"):
            write_bank(control_spec, control)
        scoped.setenv("BITDRAFT_VECTOR", "1")
        with pytest.raises(ValueError, match="missing active"):
            write_bank(control_spec, control)
    assert "draft_proposed" not in write_bank(control_spec, control)
    args = sequence(read_json(control / "server" / "command.json")["argv"])
    assert "--no-kv-unified" in args and "--cont-batching" in args and "-md" not in args
    assert args[args.index("--spec-type") + 1] == "none"
    initial = control / "server/command.json"
    first_command = initial.read_bytes()
    (control / "result.json").unlink()
    for suffix in ("json", "receipt"):
        (control / f"shards/streams-00001.{suffix}").unlink()
    retry = write_bank(control_spec, control)
    assert [record(s)["shard"] for s in sequence(retry["this_session"])] == [1]
    assert initial.read_bytes() == first_command
    assert (control / "server/attempt-1/server.log").is_file()
    assert (control / "server/attempt-1/command.json").is_file()
    spec_path = write_json(tmp_path / "draft-spec.json", base_spec | spec_fields)
    out = tmp_path / "draft-written"
    written = write_bank(spec_path, out)
    assert written["status"] == "complete"
    assert integer(written["draft_proposed"]) == 6 and integer(written["draft_accepted"]) == 4
    assert write_bank(spec_path, out) == written

    (out / "result.json").unlink()
    with monkeypatch.context() as scoped:
        scoped.setenv("BITDRAFT_VECTOR", "0")
        with pytest.raises(ValueError, match="runtime environment"):
            write_bank(spec_path, out)
    resumed = write_bank(spec_path, out)
    assert resumed["this_session"] == []
    assert not (out / "server/attempt-1").exists()
    assert resumed["draft_proposed"] == 6 and resumed["draft_accepted"] == 4
    cmd = read_json(out / "server" / "command.json")
    argv = [str(v) for v in sequence(cmd["argv"])]
    assert "-md" in argv and "--spec-draft-shortlist" in argv and "--spec-draft-n-max" in argv
    assert record(cmd["env"])["BITDRAFT_PREFILL"] == "1"
    assert record(cmd["env"])["BITDRAFT_VECTOR"] == "1"

    shard = read_json(out / "shards" / "streams-00000.json")
    origin = record(record(record(sequence(shard["records"])[0])["stream"])["origin"])
    assert origin["drafter_sha256"] == sha256_file(drafter)
    assert origin["shortlist_sha256"] == sha256_file(shortlist)
    assert origin["speculation"] == "draft-dflash" and integer(origin["depth"]) == 3

    row_ids = [str(v) for v in sequence(written["row_ids"])]
    replay_spec = write_json(
        tmp_path / "draft-replay-spec.json",
        {
            "schema": "token-replay-v1",
            "binary": file_ref(fake_capture, base=tmp_path),
            "target": file_ref(target, base=tmp_path),
            "streams": [file_ref(out / "shards" / "streams-00000.json", base=tmp_path)],
            "ids": row_ids,
            "feature_dtype": "float16",
            "context": 1024,
            "chunk": 32,
            "capture_limit_bytes": 64 * 1024 * 1024,
        },
    )
    replayed = replay_tokens(replay_spec, tmp_path / "draft-replay")
    strict = read_json(replay_spec) | {"strict_greedy": True}
    strict_spec = write_json(tmp_path / "strict.json", strict)
    assert replay_tokens(strict_spec, tmp_path / "strict")["records"] == 2
    assert replay_tokens(strict_spec, tmp_path / "strict")["records"] == 2
    for where in ("token", "eos"):
        drift = tmp_path / f"drift-{where}"
        drift.write_bytes(fake_capture.read_bytes())
        drift.chmod(0o700)
        bad_spec = write_json(
            tmp_path / f"strict-{where}.json", strict | {"binary": file_ref(drift)}
        )
        bad_out = tmp_path / f"strict-{where}"
        with pytest.raises(ValueError, match="greedy token or EOS disagreement"):
            replay_tokens(bad_spec, bad_out)
        assert not (bad_out / "corpus.json").exists()
        assert not (bad_out / "result.json").exists()
    sample_spec = write_json(
        tmp_path / "write-mixed.json", base_spec | {"bank": file_ref(sampled_bank)}
    )
    mixed = write_bank(sample_spec, tmp_path / "mixed")
    sampled_replay = write_json(
        tmp_path / "sample-replay.json",
        strict
        | {
            "streams": mixed["shards"],
            "ids": ["train-1"],
            "binary": file_ref(tmp_path / "drift-token"),
        },
    )
    sample = replay_tokens(sampled_replay, tmp_path / "sample-replay")
    assert record(sample["writer_agreement"])["sampled_differing_tokens"] == 1
    agreement = record(replayed["writer_agreement"])
    assert integer(agreement["greedy_records"]) == 2
    assert integer(agreement["greedy_transitions"]) == 36
    assert integer(agreement["greedy_differing_tokens"]) == 0
    assert number(agreement["greedy_disagreement_rate"]) == 0.0
    assert integer(agreement["greedy_eos_stops"]) == 2
    assert integer(agreement["greedy_eos_agreements"]) == 2
    assert integer(agreement["sampled_records"]) == 0
    assert integer(agreement["windows_full15"]) == 10
    assert integer(agreement["windows_min3"]) == 34


def test_replay_and_fuse_matches_two_step_and_resumes(
    tmp_path: Path, fake_llama_server: Path, fake_tokenizer: Path, fake_nvidia_smi: Path
) -> None:
    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path / "tiny", geometry=geom, records=1)
    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target-weights")

    tiny_capture = tmp_path / "tiny-capture"
    tiny_capture.write_text(
        "\n".join(
            [
                "#!/usr/bin/env python3",
                "import json, struct, sys",
                "from pathlib import Path",
                "TAPS = (2, 6, 10, 14, 18, 22, 26, 30)",
                f"HIDDEN = {geom.hidden}",
                "print(json.dumps({'ready': True}), flush=True)",
                "for raw in sys.stdin:",
                "    if not raw.strip(): continue",
                "    req = json.loads(raw)",
                "    out = Path(req['output'])",
                "    out.mkdir(parents=True, exist_ok=True)",
                "    tokens = [int(t) for t in req['tokens']]",
                "    spans = req['spans']",
                "    positions = [p for a, b in spans for p in range(int(a), int(b) + 1)]",
                "    greedy = [tokens[p + 1] if p + 1 < len(tokens) else 99 for p in positions]",
                "    for idx, tap in enumerate(TAPS):",
                "        vals = [((t + idx + c) % 17 - 8) * 0.125 for t in range(len(tokens)) for c in range(HIDDEN)]",
                "        (out / f'layer-{tap}.f16').write_bytes(struct.pack(f'<{len(vals)}e', *vals))",
                "    meta = {",
                "        'input_tokens': tokens, 'prompt_tokens': int(spans[0][0]) + 1,",
                "        'logit_positions': positions, 'greedy_ids': greedy, 'eog_ids': [99],",
                "        'taps': list(TAPS), 'feature_semantics': 'zero_based_pre_block_input_all_tokens',",
                "        'feature_dtype': 'float16', 'supervised_spans': spans, 'replay': req['replay'],",
                "    }",
                "    (out / 'capture.json').write_text(json.dumps(meta), encoding='utf-8')",
                "    print(json.dumps({'status': 'complete', 'output': str(out)}), flush=True)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tiny_capture.chmod(0o700)

    bank_dir = tmp_path / "bank"
    bank_dir.mkdir()
    write_json(
        bank_dir / "protection.json", {"schema": "bank-protection-v1", "identities": ["heldout24"]}
    )
    repo, lic, rev, _adapter = ADAPTERS["wildchat"]
    approved_sha = next(iter(TRAINING_FILES["wildchat"]))
    rows: list[Record] = []
    with Tokenizer(fake_tokenizer, target, tmp_path / "tok.log") as tok:
        for i in range(2):
            msgs: list[Record] = [{"role": "user", "content": f"Fuse parity item {i}."}]
            toks = tok.tokenize(tok.render(msgs, [], thinking=False))
            rows.append(
                {
                    "id": f"rf-{i}",
                    "group": f"g-{i}",
                    "source": "wildchat",
                    "source_key": f"sk-rf-{i}",
                    "source_sha256": approved_sha,
                    "source_license": lic,
                    "repository": repo,
                    "license": lic,
                    "revision": rev,
                    "category": "general",
                    "subtype": "conversation",
                    "convention": "native",
                    "role": "train",
                    "ancestry": "verified",
                    "split": f"sp-rf-{i}",
                    "aliases": [f"al-rf-{i}"],
                    "messages": msgs,
                    "tools": [],
                    "thinking": False,
                    "sampling": None,
                    "output_cap": 20,
                    "input_tokens": len(toks),
                    "token_sha256": canonical_identity({"tokens": list(toks)}),
                    "template_sha256": tok.template_sha256,
                }
            )
    (bank_dir / "bank.jsonl").write_text(
        "".join(canonical_json(r).decode("utf-8") for r in rows), encoding="utf-8"
    )
    write_spec = write_json(
        tmp_path / "write-rf.json",
        {
            "schema": "bank-writing-v1",
            "binary": file_ref(fake_llama_server, base=tmp_path),
            "tokenizer": file_ref(fake_tokenizer, base=tmp_path),
            "target": file_ref(target, base=tmp_path),
            "bank": file_ref(bank_dir / "bank.jsonl", base=tmp_path),
            "eog_ids": [99],
            "role": "train",
            "first": 0,
            "count": 2,
            "seed": 8101,
            "concurrency": 1,
            "slot_context": 1024,
            "shard_records": 2,
            "context_checkpoints": False,
        },
    )
    written_out = tmp_path / "written-rf"
    write_bank(write_spec, written_out)

    rf_spec = write_json(
        tmp_path / "rf-spec.json",
        {
            "schema": "token-replay-v1",
            "binary": file_ref(tiny_capture, base=tmp_path),
            "target": file_ref(target, base=tmp_path),
            "streams": [file_ref(written_out / "shards" / "streams-00000.json", base=tmp_path)],
            "ids": ["rf-0", "rf-1"],
            "feature_dtype": "float16",
            "context": 1024,
            "chunk": 32,
            "capture_limit_bytes": 64 * 1024 * 1024,
        },
    )
    kept_dir = tmp_path / "inline-kept"
    replay_and_fuse(
        rf_spec,
        inputs.baseline,
        kept_dir,
        dtype="f16",
        rows=8,
        device="cpu",
        geometry=geom,
        discard_raw=False,
    )
    raw_records: list[Record] = []
    for rid in ("rf-0", "rf-1"):
        raw_cell = kept_dir / "attempt-0" / rid
        raw_meta = read_json(raw_cell / "capture.json") | {
            "window_policy": "full15",
            "raw_capture": file_ref(raw_cell / "capture.json", raw_cell),
            "target_sha256": sha256_file(target),
        }
        meta_path = raw_cell / "training-metadata.json"
        write_json(meta_path, raw_meta)
        raw_files = [
            file_ref(p, kept_dir)
            for p in sorted(raw_cell.iterdir())
            if p.is_file() and p != meta_path
        ]
        raw_records.append(
            {
                "id": rid,
                "source": "wildchat",
                "group": f"g-{rid[-1]}",
                "topic": "general",
                "aliases": [f"al-{rid}"],
                "role": "train",
                "ancestry": "verified",
                "metadata": file_ref(meta_path, kept_dir),
                "files": raw_files,
            }
        )
    raw_manifest = write_json(
        kept_dir / "raw-corpus.json",
        {
            "schema": 1,
            "target_sha256": sha256_file(target),
            "protected": ["heldout24"],
            "expected_train": 2,
            "records": raw_records,
        },
    )
    two_step_dir = tmp_path / "two-step-fused"
    fuse_corpus(
        raw_manifest,
        inputs.baseline,
        two_step_dir,
        dtype="f16",
        rows=8,
        device="cpu",
        geometry=geom,
    )

    fused_dir = tmp_path / "inline-fused"
    summary = replay_and_fuse(
        rf_spec,
        inputs.baseline,
        fused_dir,
        dtype="f16",
        rows=8,
        device="cpu",
        geometry=geom,
        discard_raw=True,
    )
    assert summary["status"] == "complete"
    assert summary["arrays"] == 2
    assert not (fused_dir / "attempt-0" / "rf-0").exists()
    assert not (fused_dir / "attempt-0" / "rf-1").exists()

    two_rows = {
        str(record(r)["id"]): record(r)
        for r in sequence(read_json(two_step_dir / "corpus.json")["records"])
    }
    inline_rows = {
        str(record(r)["id"]): record(r)
        for r in sequence(read_json(fused_dir / "corpus.json")["records"])
    }
    assert set(two_rows) == set(inline_rows) == {"rf-0", "rf-1"}
    for rid in ("rf-0", "rf-1"):
        two_f = [
            resolve_ref(f, two_step_dir, verify=True)
            for f in sequence(two_rows[rid]["files"])
            if resolve_ref(f, two_step_dir).name == "fused.f16"
        ][0]
        in_f = [
            resolve_ref(f, fused_dir, verify=True)
            for f in sequence(inline_rows[rid]["files"])
            if resolve_ref(f, fused_dir).name == "fused.f16"
        ][0]
        assert two_f.read_bytes() == in_f.read_bytes()
        meta_path = resolve_ref(inline_rows[rid]["metadata"], fused_dir, verify=True)
        meta = read_json(meta_path)
        resolve_ref(meta["raw_capture"], meta_path.parent, verify=True)

    with TrainingCorpus(
        fused_dir / "corpus.json", shape=geom, slots=4, min_labels=3, verify=True
    ) as ds:
        assert len(ds.rows) == 2
        assert ds.load(0).fused and ds.load(1).fused

    # Crash-resume from partial progress.json (only rf-0 completed) must reproduce exact corpus & measurements.
    (fused_dir / "corpus.json").unlink()
    (fused_dir / "measurements.json").unlink()
    (fused_dir / "result.json").unlink()
    prog = read_json(fused_dir / "progress.json")
    write_json(fused_dir / "progress.json", {"records": [sequence(prog["records"])[0]]})
    resumed = replay_and_fuse(
        rf_spec,
        inputs.baseline,
        fused_dir,
        dtype="f16",
        rows=8,
        device="cpu",
        geometry=geom,
        discard_raw=True,
    )
    assert resumed["arrays"] == 2
    assert resumed["feature_bytes"] == summary["feature_bytes"]
    assert len(sequence(read_json(fused_dir / "measurements.json")["arrays"])) == 2


def test_swe_hero_and_rebench_cross_source_selection_isolation(
    tmp_path: Path,
    fake_tokenizer: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target.gguf"
    target.write_bytes(b"fake-target-model")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "execute_bash",
                "description": "Run shell command.",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
            },
        }
    ]
    sys_prompt = "OpenHands instructions openhands@all-hands.dev " + ("x" * 8500)

    def _traj(desc: str) -> list[Record]:
        return [
            {"role": "system", "content": sys_prompt, "tool_calls": None, "tool_call_id": None},
            {
                "role": "user",
                "content": f"Repo wrapper <issue_description>{desc}</issue_description>",
                "tool_calls": None,
                "tool_call_id": None,
            },
            {
                "role": "assistant",
                "content": "Checking files.",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "execute_bash", "arguments": '{"command":"ls"}'},
                    }
                ],
                "tool_call_id": None,
            },
            {"role": "tool", "content": "README.md", "tool_calls": None, "tool_call_id": "c1"},
            {"role": "assistant", "content": "Patching.", "tool_calls": None, "tool_call_id": None},
        ]

    rebench_dir = tmp_path / "rebench"
    hero_dir = tmp_path / "hero"
    rebench_dir.mkdir()
    hero_dir.mkdir()
    (rebench_dir / "tools.json").write_text(json.dumps(tools), encoding="utf-8")
    (hero_dir / "tools.json").write_text(json.dumps(tools), encoding="utf-8")

    # Shared duplicate issue present in both sources + distinct repos across train/dev
    rebench_rows = [
        ("org__shared-1", "org/shared", _traj("Shared issue version A with unique wording alpha.")),
        *[
            (
                f"org__rb{i}-1",
                f"org/rb{i}",
                _traj(f"Rebench unique bug number {i} in module alpha_{i}."),
            )
            for i in range(1, 16)
        ],
    ]
    hero_rows = [
        ("org__shared-1", "org/shared", _traj("Shared issue version B with reworded prompt beta.")),
        *[
            (
                f"org__hr{i}-1",
                f"org/hr{i}",
                _traj(f"Hero unique bug number {i} in module omega_{i}."),
            )
            for i in range(1, 16)
        ],
    ]
    rebench_pq = rebench_dir / "trajectories.parquet"
    hero_pq = hero_dir / "swe_hero.parquet"
    pq.write_table(
        pa.table(
            {
                "instance_id": [r[0] for r in rebench_rows],
                "repo": [r[1] for r in rebench_rows],
                "trajectory": [r[2] for r in rebench_rows],
            }
        ),
        rebench_pq,
    )
    pq.write_table(
        pa.table(
            {
                "instance_id": [r[0] for r in hero_rows],
                "repo": [r[1] for r in hero_rows],
                "messages": [r[2] for r in hero_rows],
            }
        ),
        hero_pq,
    )

    from bitdraft.data.sources import COMPANIONS

    monkeypatch.setitem(TRAINING_FILES["swe-rebench"], sha256_file(rebench_pq), rebench_pq.name)
    monkeypatch.setitem(
        COMPANIONS, "swe-rebench", ("tools.json", sha256_file(rebench_dir / "tools.json"))
    )
    monkeypatch.setitem(TRAINING_FILES["swe-hero"], sha256_file(hero_pq), hero_pq.name)
    monkeypatch.setitem(
        COMPANIONS, "swe-hero", ("tools.json", sha256_file(hero_dir / "tools.json"))
    )

    rb_repo, rb_lic, rb_rev, _ = ADAPTERS["swe-rebench"]
    hr_repo, hr_lic, hr_rev, _ = ADAPTERS["swe-hero"]
    exclusions = write_json(tmp_path / "exclusions.json", {"identities": ["heldout24", "sentinel"]})
    gate = tmp_path / "gate.jsonl"
    gate.write_text(
        canonical_json({"text": "Unrelated confirmation benchmark prompt."}).decode("utf-8"),
        encoding="utf-8",
    )
    spec = write_json(
        tmp_path / "agentic-spec.json",
        {
            "schema": "retrain-bank-v1",
            "target": file_ref(target, base=tmp_path),
            "tokenizer": file_ref(fake_tokenizer, base=tmp_path),
            "seed": 8101,
            "sources": [
                {
                    "kind": "swe-rebench",
                    "artifact": file_ref(rebench_pq, base=tmp_path),
                    "repository": rb_repo,
                    "revision": rb_rev,
                    "license": rb_lic,
                    "limit": len(rebench_rows),
                },
                {
                    "kind": "swe-hero",
                    "artifact": file_ref(hero_pq, base=tmp_path),
                    "repository": hr_repo,
                    "revision": hr_rev,
                    "license": hr_lic,
                    "limit": len(hero_rows),
                },
            ],
            "exclusions": [file_ref(exclusions, base=tmp_path)],
            "gate": [file_ref(gate, base=tmp_path)],
            "dev_permille": 300,
            "quotas": {"agentic/session_turn": 12},
            "dev_quotas": {"agentic/session_turn": 3},
            "thinking": {"agentic": 0.0},
            "sampled": {"share": 0.0, "temperature": 0.7, "top_p": 0.9},
            "output_caps": {"default": 64},
            "conventions": ["json"],
            "maximum_input_tokens": 16384,
        },
    )
    out = tmp_path / "agentic-bank"
    summary = select_retrain(spec, out)
    assert summary["train"] == 12 and summary["dev"] == 3

    train_rows, _ = load_bank(out / "bank.jsonl", "train", 8101)
    dev_rows, _ = load_bank(out / "bank.jsonl", "dev", 8101)
    all_rows = [*train_rows, *dev_rows]
    assert {str(r["source"]) for r in all_rows} == {"swe-rebench", "swe-hero"}
    assert all(r["convention"] == "native" for r in all_rows)

    train_repos = {str(r["split"]) for r in train_rows}
    dev_repos = {str(r["split"]) for r in dev_rows}
    assert train_repos.isdisjoint(dev_repos)
    shared_count = sum(1 for r in all_rows if r["source_key"] == "org__shared-1")
    assert shared_count <= 1


def test_cli_frozen_shortlist_and_verify_seam(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from bitdraft.cli import main as cli_main
    from bitdraft.io import atomic_write_bytes
    from bitdraft.model.export import export_w1m
    from bitdraft.model.shortlist import pack_shortlist_i32
    from bitdraft.model.weights import load_w1m
    from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry

    geom = tiny_geometry(layers=1)
    inputs = make_tiny_inputs(tmp_path, geometry=geom, vocab=32, mask=31, records=1)
    exp = tmp_path / "w1m.gguf"
    export_w1m(load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom), exp)
    sl_i32 = tmp_path / "frozen.i32"
    atomic_write_bytes(sl_i32, pack_shortlist_i32([0, 3, 7, 15, 20]))

    out_dir = tmp_path / "compact-out"
    rc = cli_main(
        [
            "shortlist",
            str(exp),
            str(out_dir),
            "--shortlist-i32",
            str(sl_i32),
            "--derived",
            "--no-full",
            "--no-rows-only",
            "--target",
            str(inputs.vocabulary),
        ]
    )
    assert rc == 0
    build_payload = json.loads(capsys.readouterr().out)
    assert build_payload["mode"] == "frozen"
    assert "drafter" not in build_payload and "rows_only" not in build_payload
    derived = out_dir / "drafter-shortlist-derived.gguf"
    assert derived.is_file()

    rc_v = cli_main(
        [
            "shortlist-verify",
            str(derived),
            "--source",
            str(exp),
            "--shortlist-i32",
            str(sl_i32),
            "--target",
            str(inputs.vocabulary),
            "--require-target-table",
        ]
    )
    assert rc_v == 0
    ver_payload = json.loads(capsys.readouterr().out)
    assert ver_payload["mode"] == "derived"
    assert ver_payload["rows"] == 5
    assert ver_payload["provenance"]["target_table"] is not None

    with pytest.raises(ValueError, match="cannot combine corpus ranking"):
        cli_main(
            [
                "shortlist",
                str(exp),
                str(inputs.corpus),
                str(tmp_path / "bad"),
                "--shortlist-i32",
                str(sl_i32),
            ]
        )


def test_fast_topp_runtime_env_keys_allowed() -> None:
    from bitdraft.eval.compare import APPROVED_RUNTIME_ENV_KEYS

    assert "BITDRAFT_FAST_TOPP" in APPROVED_RUNTIME_ENV_KEYS
    assert "BITDRAFT_FAST_TOPP_THREADS" in APPROVED_RUNTIME_ENV_KEYS
