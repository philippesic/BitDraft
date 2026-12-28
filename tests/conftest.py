from __future__ import annotations

import os
import stat
import sys
import textwrap
from pathlib import Path

import pytest


class _NoSkipGate:
    def __init__(self) -> None:
        self.collected = 0
        self.skipped: list[str] = []

    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        for item in items:
            if item.path.parent.name == "numerical":
                item.add_marker(pytest.mark.numerical)
        self.collected = len(items)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.skipped:
            self.skipped.append(report.nodeid)

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        if exitstatus != 0:
            return
        if self.collected == 0:
            print("NO_TESTS: pytest collected zero tests", file=sys.stderr)
            session.exitstatus = 1
        elif self.skipped:
            print(
                "SKIPPED_TESTS: skipped/xfailed tests are forbidden: "
                + ", ".join(sorted(set(self.skipped))),
                file=sys.stderr,
            )
            session.exitstatus = 1


def pytest_configure(config: pytest.Config) -> None:
    config.pluginmanager.register(_NoSkipGate(), "bitdraft_no_skip_gate")


def _write_executable(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body).lstrip(), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


@pytest.fixture()
def fake_nvidia_smi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir(exist_ok=True)
    script = _write_executable(
        bin_dir / "nvidia-smi",
        """
        import sys
        args = " ".join(sys.argv[1:])
        if "memory.used" in args:
            print("2048")
        else:
            print("Fake RTX 5080, 570.00, 16384 MiB, GPU-TEST-0000")
        """,
    )
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))
    return script


@pytest.fixture()
def fake_llama_server(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "runtime-bin"
    bin_dir.mkdir(exist_ok=True)
    return _write_executable(
        bin_dir / "llama-server",
        """
        import http.server
        import json
        import signal
        import sys
        from pathlib import Path

        argv = sys.argv[1:]
        port = int(argv[argv.index("--port") + 1])
        drafter = argv[argv.index("-md") + 1] if "-md" in argv else None
        spec_type = argv[argv.index("--spec-type") + 1] if "--spec-type" in argv else "none"
        mode = Path(drafter).stem if drafter else ""
        mismatch = drafter is not None and "mismatch" in Path(drafter).name
        if drafter is not None and Path(drafter).name == "change-target.gguf":
            target = Path(argv[argv.index("-m") + 1])
            assert target.read_bytes() == b"fake-target"
            target.write_bytes(b"fake-targEt")
        live_mode = "--live-fixture" in argv or (drafter is not None and "live" in Path(drafter).name)
        if not live_mode and "-m" in argv:
            live_mode = "live" in Path(argv[argv.index("-m") + 1]).name

        state = {"calls": 0, "gen_tokens": 0, "acc_tokens": 0}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def _send(self, payload: dict[str, object]) -> None:
                data = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send({"status": "ok"})
                    return
                self.send_error(404)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/apply-template":
                    msgs = body.get("messages", [])
                    rendered = "\\n".join(
                        f"{m.get('role')}:{m.get('content', '')}" for m in msgs
                    )
                    self._send({"prompt": rendered})
                    return
                if self.path == "/tokenize":
                    text = str(body.get("content", ""))
                    toks = [100 + (ord(c) % 40) for c in text[:24]] or [100]
                    if mode == "prompt-drift":
                        toks[0] += 1
                    self._send({"tokens": toks})
                    return
                if self.path == "/completion":
                    state["calls"] += 1
                    prompt = body.get("prompt", [])
                    n_predict = int(body.get("n_predict", 4))
                    if live_mode:
                        if state["calls"] == 1:
                            content = (
                                "<tool_call><function=replace_text>"
                                "<parameter=path>pkg/app.py</parameter>"
                                "<parameter=old>return a - b</parameter>"
                                "<parameter=new>return a + b</parameter>"
                                "</function></tool_call>"
                            )
                            tokens = [501, 502, 503, 99]
                        else:
                            content = "Fixed pkg/app.py and verified."
                            tokens = [504, 505, 99]
                    else:
                        if n_predict >= 20:
                            base = [*range(200, 218), 99]
                        else:
                            base = [10, 11, 12, 99]
                        if mismatch or (mode == "survival-drift" and n_predict == 16):
                            base = [10, 999, 12, 99]
                        tokens = base[: max(1, min(n_predict, len(base)))]
                        if tokens[-1] != 99 and len(tokens) < n_predict:
                            tokens.append(99)
                        content = " ".join(str(t) for t in tokens)
                    stop_type = "eos" if tokens[-1] == 99 else "limit"
                    if mode == "sampled-variant":
                        tokens = [14, 15, 16, 17, 99]
                        content = "another sample"
                    draft_n = 3 if drafter is not None else 0
                    draft_acc = 2 if drafter is not None else 0
                    if mode == "no-proposals":
                        draft_n = draft_acc = 0
                    if drafter is None and Path(argv[argv.index("-m") + 1]).stem == "unwanted-draft":
                        draft_n = 1
                    if drafter is not None:
                        state["gen_tokens"] += draft_n
                        state["acc_tokens"] += draft_acc
                        print(
                            f"#calls(b,g,a) = {state['calls']} {state['calls']} {state['calls']}, "
                            f"#gen drafts = {state['calls']}, #acc drafts = {state['calls']}, "
                            f"#gen tokens = {state['gen_tokens']}, #acc tokens = {state['acc_tokens']}, "
                            f"dur(b,g,a) = 0, {state['calls']}, 0 ms",
                            flush=True,
                        )
                    self._send(
                        {
                            "tokens": tokens,
                            "content": content,
                            "stop_type": stop_type,
                            "stopping_word": "",
                            "truncated": mode == "truncated",
                            "stop": mode != "unfinished",
                            "tokens_predicted": len(tokens) + (mode == "prediction-count"),
                            "tokens_evaluated": len(prompt) + (mode == "input-count"),
                            "generation_settings": {
                                "seed": body.get("seed", 0),
                                "top_k": body.get("top_k", 0),
                                "n_predict": n_predict,
                                "temperature": body.get("temperature", 0.0),
                                "top_p": body.get("top_p", 1.0),
                                "min_p": body.get("min_p", 0.0),
                                "ignore_eos": False,
                                "grammar": "",
                                "repeat_penalty": 1.0,
                                "frequency_penalty": 0.0,
                                "presence_penalty": 0.0,
                                "dynatemp_range": 0.0,
                                "speculative.types": spec_type + ",draft-mtp" if mode == "extra-mode" else spec_type,
                            },
                            "timings": {
                                "draft_n": draft_n,
                                "draft_n_accepted": draft_acc,
                                "prompt_ms": 2.0,
                                "predicted_ms": -1.0 if mode == "negative-time" else 8.0,
                                "cache_n": int(mode == "cached"),
                                "prompt_n": len(prompt),
                                "predicted_n": len(tokens) + (mode == "timing-count"),
                            },
                        }
                    )
                    return
                self.send_error(404)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)

        def _stop(*_args: object) -> None:
            raise SystemExit(0)

        signal.signal(signal.SIGTERM, _stop)
        try:
            server.serve_forever(poll_interval=0.05)
        except (KeyboardInterrupt, SystemExit):
            pass
        finally:
            server.server_close()
        """,
    )


@pytest.fixture()
def fake_tokenizer(tmp_path: Path) -> Path:
    return _write_executable(
        tmp_path / "fake-tokenizer",
        """
        import json
        import sys
        import zlib

        print(
            json.dumps(
                {
                    "ready": True,
                    "native_chat_template": True,
                    "template": "fake-template-v1",
                }
            ),
            flush=True,
        )
        for raw in sys.stdin:
            if not raw.strip():
                continue
            req = json.loads(raw)
            if "messages" in req:
                prompt = "\\n".join(
                    f"{m.get('role')}:{m.get('content', '')}" for m in req["messages"]
                )
            else:
                prompt = str(req.get("text", ""))
            words = prompt.split() or ["empty"]
            toks = [100 + (zlib.crc32(w.encode("utf-8")) % 50000) for w in words]
            print(
                json.dumps({"prompt": prompt, "tokens": toks, "n_tokens": len(toks)}),
                flush=True,
            )
        """,
    )


@pytest.fixture()
def fake_capture(tmp_path: Path) -> Path:
    return _write_executable(
        tmp_path / "fake-capture",
        """
        import json
        import sys
        from pathlib import Path

        TAPS = (2, 6, 10, 14, 18, 22, 26, 30)
        HIDDEN = 2560

        print(json.dumps({"ready": True}), flush=True)
        for raw in sys.stdin:
            if not raw.strip():
                continue
            req = json.loads(raw)
            out = Path(req["output"])
            out.mkdir(parents=True, exist_ok=True)
            tokens = [int(t) for t in req["tokens"]]
            spans = req.get("spans", [[len(tokens) - 1, len(tokens) - 1]])
            dtype = str(req["feature_dtype"])
            width = 2 if dtype == "float16" else 4
            suffix = "f16" if dtype == "float16" else "f32"
            positions = [p for first, last in spans for p in range(int(first), int(last) + 1)]
            greedy = [
                tokens[p + 1] if p + 1 < len(tokens) else 99
                for p in positions
            ]
            if Path(sys.argv[0]).name == "drift-token":
                greedy[0] = 42
            if Path(sys.argv[0]).name == "drift-eos":
                greedy[-1] = 42
            payload = bytes(len(tokens) * HIDDEN * width)
            for tap in TAPS:
                (out / f"layer-{tap}.{suffix}").write_bytes(payload)
            meta = {
                "input_tokens": tokens,
                "prompt_tokens": int(spans[0][0]) + 1,
                "logit_positions": positions,
                "greedy_ids": greedy,
                "eog_ids": [99],
                "taps": list(TAPS),
                "feature_semantics": "zero_based_pre_block_input_all_tokens",
                "feature_dtype": dtype,
            }
            if "spans" in req:
                meta["supervised_spans"] = spans
            if "replay" in req:
                meta["replay"] = req["replay"]
            (out / "capture.json").write_text(json.dumps(meta), encoding="utf-8")
            print(json.dumps({"status": "complete", "output": str(out)}), flush=True)
        """,
    )
