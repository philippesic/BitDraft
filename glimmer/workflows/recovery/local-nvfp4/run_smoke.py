#!/usr/bin/env python3
from __future__ import annotations

import concurrent.futures
import ctypes
import hashlib
import json
import os
import pathlib
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT_DIR = pathlib.Path(__file__).resolve().parent
PINS_PATH = REPO_ROOT / "artifacts" / "recovery" / "cloud" / "pins-glimmer-nvfp4-gguf.json"
MODEL_PATH = OUT_DIR / "models" / "Muse-Glimmer-1.5-30B-NVFP4.gguf"
SERVER_BIN = REPO_ROOT / "artifacts" / "qwen4" / "runtime" / "build" / "bin" / "llama-server"
RUNS_DIR = OUT_DIR / "runs_v2"
RESULTS_JSON = OUT_DIR / "smoke_results.json"

MAX_TOTAL_GPU_SECONDS = 540.0  # Hard cap at 9.0 min (< 10 GPU min budget)
N_PREDICT = 128

SYNTHETIC_PROMPTS: list[dict[str, str]] = [
    {
        "id": "synth_01_arith",
        "text": (
            "Solve step by step and give the final integer at the end.\n"
            "Problem: A warehouse has 14 shelves. Each shelf holds 9 boxes, and each box holds 12 bolts. "
            "If 275 bolts are shipped out and 48 new bolts arrive, how many bolts remain?\n"
            "Solution:\n"
        ),
    },
    {
        "id": "synth_02_code",
        "text": (
            "Write a clean, self-contained Python function `merge_intervals(intervals)` that merges "
            "overlapping closed integer intervals and returns them sorted by start.\n\n"
            "```python\n"
            "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        ),
    },
    {
        "id": "synth_03_json",
        "text": (
            "Convert the following synthetic sensor specification into valid JSON with keys "
            "`device_id`, `sample_hz`, `channels` (list of strings), and `thresholds` (object).\n"
            "Spec: Device S-402 samples at 250 Hz across channels temp_c, pressure_kpa, and flow_lpm. "
            "Alert thresholds are temp_c=85.5, pressure_kpa=410, flow_lpm=12.0.\n"
            "JSON:\n"
        ),
    },
    {
        "id": "synth_04_logic",
        "text": (
            "Read the synthetic rules and answer concisely.\n"
            "Rules:\n"
            "1. Every amber crate weighs more than every cobalt crate.\n"
            "2. Crate X is amber. Crate Y is cobalt. Crate Z weighs the same as Crate X.\n"
            "Question: Does Crate Z weigh more than Crate Y? Explain briefly.\n"
            "Answer:\n"
        ),
    },
    {
        "id": "synth_05_sql",
        "text": (
            "Given a synthetic table `shipments(id INT, region TEXT, weight_kg REAL, delivered BOOL)`, "
            "write one SQL query that returns each region's total delivered weight_kg sorted descending, "
            "excluding regions whose delivered total is under 100.\n"
            "```sql\n"
        ),
    },
    {
        "id": "synth_06_debug",
        "text": (
            "Find the bug in this synthetic binary search function and provide the corrected version.\n"
            "```python\n"
            "def lower_bound(arr, target):\n"
            "    lo, hi = 0, len(arr) - 1\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] <= target:\n"
            "            lo = mid\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return lo\n"
            "```\n"
            "Bug and fix:\n"
        ),
    },
    {
        "id": "synth_07_summary",
        "text": (
            "Summarize the following synthetic incident log in three bullet points:\n"
            "09:00 Worker pool W3 reported queue depth 420.\n"
            "09:04 Downstream cache node C2 timed out on 18% of reads due to a stale TLS cert.\n"
            "09:09 On-call rotated the cert on C2 and drained stale connections.\n"
            "09:12 Queue depth returned to 12 and error rate dropped to 0.0%.\n"
            "Summary:\n-"
        ),
    },
    {
        "id": "synth_08_list",
        "text": (
            "Explain three distinct advantages of fixed-size ring buffers in embedded telemetry "
            "collectors. Number each point 1 to 3 and keep each point to two sentences.\n"
            "1."
        ),
    },
]

WARMUP_PROMPT = "Count from 1 to 10 separated by commas:\n1,"


def set_pdeathsig() -> None:
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, signal.SIGTERM)
    except Exception:
        pass


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def query_gpu_mem(server_pid: int | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            out["gpu_used_mib"] = int(parts[0])
            out["gpu_free_mib"] = int(parts[1])
            out["gpu_total_mib"] = int(parts[2])
            out["gpu_util_pct"] = int(parts[3])
    except Exception:
        pass

    if server_pid is not None:
        proc_vram = 0
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if res.returncode == 0:
                for line in res.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == server_pid:
                        proc_vram = int(parts[1])
        except Exception:
            pass
        out["proc_vram_mib"] = proc_vram

        try:
            status = pathlib.Path(f"/proc/{server_pid}/status").read_text(encoding="utf-8")
            for key, field in (("VmRSS", "proc_rss_mib"), ("VmHWM", "proc_hwm_mib")):
                m = re.search(rf"^{key}:\s+(\d+)\s+kB$", status, re.MULTILINE)
                if m:
                    out[field] = round(int(m.group(1)) / 1024.0, 2)
        except Exception:
            pass
    return out


class MemoryMonitor:
    def __init__(self, pid: int, interval_s: float = 0.25) -> None:
        self.pid = pid
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.samples: list[dict[str, Any]] = []

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=3.0)
        if not self.samples:
            return {}
        return {
            "sample_count": len(self.samples),
            "peak_gpu_used_mib": max(s.get("gpu_used_mib", 0) for s in self.samples),
            "min_gpu_free_mib": min(s.get("gpu_free_mib", 999999) for s in self.samples),
            "peak_proc_vram_mib": max(s.get("proc_vram_mib", 0) for s in self.samples),
            "peak_proc_rss_mib": max(s.get("proc_rss_mib", 0.0) for s in self.samples),
            "peak_proc_hwm_mib": max(s.get("proc_hwm_mib", 0.0) for s in self.samples),
            "peak_gpu_util_pct": max(s.get("gpu_util_pct", 0) for s in self.samples),
        }

    def _run(self) -> None:
        while not self._stop.is_set():
            snap = query_gpu_mem(self.pid)
            if snap:
                self.samples.append(snap)
            self._stop.wait(self.interval_s)


def http_json(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 180.0) -> tuple[dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = resp.read().decode("utf-8")
    dt = time.monotonic() - t0
    return json.loads(body), dt


def fetch_metrics(base_url: str) -> dict[str, float]:
    with urllib.request.urlopen(f"{base_url}/metrics", timeout=15) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    parsed: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("llamacpp:") and "{" not in line:
            parts = line.split()
            if len(parts) == 2:
                try:
                    parsed[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    return parsed


def wait_for_health(base_url: str, proc: subprocess.Popen[Any], timeout_s: float = 180.0) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s")


def parse_server_log(log_text: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "offloaded_layers": None,
        "buffers": [],
        "memory_breakdown_lines": [],
        "fit_lines": [],
        "token_embd_lines": [],
        "spec_lines": [],
        "oom_or_error_lines": [],
    }
    for line in log_text.splitlines():
        m = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU", line)
        if m:
            info["offloaded_layers"] = f"{m.group(1)}/{m.group(2)}"
        if "buffer size =" in line or "model buffer size" in line or "KV buffer size" in line or "compute buffer size" in line:
            info["buffers"].append(line.strip())
        if "memory breakdown" in line or re.search(r"\|\s+-\s+(CUDA|Host|CPU)", line):
            info["memory_breakdown_lines"].append(line.strip())
        if "params_fit" in line or "fit_params" in line or "common_params_fit" in line or "projected to use" in line or "will leave" in line or "cannot meet" in line:
            info["fit_lines"].append(line.strip())
        if "token_embd" in line or "tensor override" in line.lower() or "tensor_buft_overrides" in line:
            info["token_embd_lines"].append(line.strip())
        if "speculat" in line.lower() or "draft" in line.lower():
            info["spec_lines"].append(line.strip())
        if re.search(r"out of memory|cudaMalloc failed|failed to allocate|error:", line, re.IGNORECASE):
            info["oom_or_error_lines"].append(line.strip())
    return info


def run_completion(base_url: str, prompt_text: str, n_predict: int = N_PREDICT) -> dict[str, Any]:
    payload = {
        "prompt": prompt_text,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "seed": 42,
        "cache_prompt": False,
        "return_tokens": True,
    }
    t_start = time.monotonic()
    body, http_wall_s = http_json(f"{base_url}/completion", payload, timeout_s=240.0)
    t_end = time.monotonic()
    timings = body.get("timings") or {}
    return {
        "t_start": t_start,
        "t_end": t_end,
        "http_wall_s": http_wall_s,
        "content": body.get("content", ""),
        "tokens": body.get("tokens", []),
        "tokens_evaluated": body.get("tokens_evaluated"),
        "tokens_predicted": body.get("tokens_predicted"),
        "tokens_cached": body.get("tokens_cached"),
        "stop": body.get("stop"),
        "stop_type": body.get("stop_type"),
        "stopped_eos": body.get("stopped_eos"),
        "stopped_limit": body.get("stopped_limit"),
        "timings": timings,
    }


def extract_draft_counters(metrics: dict[str, float]) -> dict[str, float | None]:
    keys = [
        "llamacpp:spec_decode_num_draft_tokens_total",
        "llamacpp:spec_decode_num_accepted_tokens_total",
        "llamacpp:spec_decode_num_drafts_total",
        "llamacpp:prompt_tokens_total",
        "llamacpp:prompt_tokens_cached_total",
        "llamacpp:tokens_predicted_total",
        "llamacpp:n_decode_total",
        "llamacpp:kv_preemptions_total",
        "llamacpp:kv_preempted_tokens_total",
        "llamacpp:n_busy_slots_per_decode",
    ]
    return {k: metrics.get(k) for k in keys}


def diff_metrics(after: dict[str, float], before: dict[str, float]) -> dict[str, float | None]:
    delta: dict[str, float | None] = {}
    for k in (
        "llamacpp:spec_decode_num_draft_tokens_total",
        "llamacpp:spec_decode_num_accepted_tokens_total",
        "llamacpp:spec_decode_num_drafts_total",
        "llamacpp:prompt_tokens_total",
        "llamacpp:prompt_tokens_cached_total",
        "llamacpp:tokens_predicted_total",
        "llamacpp:n_decode_total",
        "llamacpp:kv_preemptions_total",
        "llamacpp:kv_preempted_tokens_total",
    ):
        if k in after and k in before:
            delta[k] = after[k] - before[k]
        else:
            delta[k] = None
    delta["llamacpp:n_busy_slots_per_decode"] = after.get("llamacpp:n_busy_slots_per_decode")
    return delta


def compare_against_ref(
    results_by_id: dict[str, dict[str, Any]],
    ref_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    comparisons: list[dict[str, Any]] = []
    exact_token_matches = 0
    exact_text_matches = 0
    exact_stop_matches = 0
    for pid, res in results_by_id.items():
        if pid not in ref_by_id:
            continue
        ref = ref_by_id[pid]
        tok_a = res["tokens"]
        tok_b = ref["tokens"]
        tok_eq = tok_a == tok_b
        txt_eq = res["content"] == ref["content"]
        stop_eq = (res.get("stop_type") == ref.get("stop_type")) and (
            res.get("tokens_predicted") == ref.get("tokens_predicted")
        )
        first_diff_idx = None
        if not tok_eq:
            for i in range(min(len(tok_a), len(tok_b))):
                if tok_a[i] != tok_b[i]:
                    first_diff_idx = i
                    break
            if first_diff_idx is None:
                first_diff_idx = min(len(tok_a), len(tok_b))
        if tok_eq:
            exact_token_matches += 1
        if txt_eq:
            exact_text_matches += 1
        if stop_eq:
            exact_stop_matches += 1
        comparisons.append(
            {
                "id": pid,
                "token_exact_match": tok_eq,
                "text_exact_match": txt_eq,
                "stop_and_len_match": stop_eq,
                "first_diff_token_idx": first_diff_idx,
                "ref_tokens_predicted": ref.get("tokens_predicted"),
                "cand_tokens_predicted": res.get("tokens_predicted"),
                "ref_tokens_evaluated": ref.get("tokens_evaluated"),
                "cand_tokens_evaluated": res.get("tokens_evaluated"),
                "ref_stop_type": ref.get("stop_type"),
                "cand_stop_type": res.get("stop_type"),
            }
        )
    total = len(comparisons)
    return {
        "compared_prompts": total,
        "exact_token_matches": exact_token_matches,
        "exact_text_matches": exact_text_matches,
        "exact_stop_matches": exact_stop_matches,
        "all_exact_match": total > 0 and exact_token_matches == total and exact_text_matches == total and exact_stop_matches == total,
        "per_prompt": comparisons,
    }


def run_scenario(
    name: str,
    batch_size: int,
    ctx_per_slot: int,
    extra_args: list[str],
    prompts: list[dict[str, str]],
    repeat_ids: list[str] | None = None,
    startup_only: bool = False,
) -> dict[str, Any]:
    sdir = RUNS_DIR / name
    sdir.mkdir(parents=True, exist_ok=True)
    log_path = sdir / "llama-server.log"
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    total_ctx = batch_size * ctx_per_slot

    cmd = [
        str(SERVER_BIN),
        "-m",
        str(MODEL_PATH),
        "-np",
        str(batch_size),
        "-c",
        str(total_ctx),
        "--no-kv-unified",
        "-fa",
        "on",
        "--cache-type-k",
        "f16",
        "--cache-type-v",
        "f16",
        "--cache-ram",
        "0",
        "--spec-type",
        "none",
        "--metrics",
        "--no-webui",
        "--no-warmup",
        "-t",
        "8",
        "-b",
        "512",
        "-ub",
        "512",
        "-lv",
        "4",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ] + extra_args

    env = os.environ.copy()
    env["GGML_CUDA_DECODE_CONSISTENT"] = "32"

    print(f"\n=== [{name}] starting (B={batch_size}, ctx/slot={ctx_per_slot}, total_ctx={total_ctx}) ===", flush=True)
    print(f"CMD: {' '.join(cmd)}", flush=True)

    scenario_t0 = time.monotonic()
    mem_before = query_gpu_mem(None)

    result: dict[str, Any] = {
        "name": name,
        "batch_size": batch_size,
        "ctx_per_slot": ctx_per_slot,
        "total_ctx": total_ctx,
        "cmd": cmd,
        "env_GGML_CUDA_DECODE_CONSISTENT": env["GGML_CUDA_DECODE_CONSISTENT"],
        "mem_before_launch": mem_before,
        "status": "unknown",
    }

    log_f = log_path.open("w", encoding="utf-8")
    proc: subprocess.Popen[Any] | None = None
    monitor: MemoryMonitor | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
            preexec_fn=set_pdeathsig,
        )
        monitor = MemoryMonitor(proc.pid, interval_s=0.25)
        monitor.start()

        load_s = wait_for_health(base_url, proc, timeout_s=180.0)
        result["load_seconds"] = round(load_s, 3)
        result["mem_after_load"] = query_gpu_mem(proc.pid)
        metrics_after_load = fetch_metrics(base_url)

        if startup_only:
            result["status"] = "loaded_ok"
            result["metrics_after_load"] = extract_draft_counters(metrics_after_load)
            return result

        # Warmup (unmeasured)
        if batch_size == 1:
            _ = run_completion(base_url, WARMUP_PROMPT, n_predict=16)
        else:
            barrier = threading.Barrier(batch_size)
            def _warm(_: int) -> dict[str, Any]:
                barrier.wait()
                return run_completion(base_url, WARMUP_PROMPT, n_predict=16)
            with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as ex:
                list(ex.map(_warm, range(batch_size)))

        metrics_before_meas = fetch_metrics(base_url)

        measured_by_id: dict[str, dict[str, Any]] = {}
        waves_info: list[dict[str, Any]] = []

        if batch_size == 1:
            for p in prompts:
                r = run_completion(base_url, p["text"], n_predict=N_PREDICT)
                r["id"] = p["id"]
                measured_by_id[p["id"]] = r
                print(
                    f"  [{name}] {p['id']}: in={r['tokens_evaluated']} out={r['tokens_predicted']} "
                    f"wall={r['http_wall_s']:.3f}s stop={r['stop_type']} "
                    f"gen_tps={r['timings'].get('predicted_per_second', 0):.2f}",
                    flush=True,
                )
            total_emitted = sum(int(r["tokens_predicted"] or 0) for r in measured_by_id.values())
            total_prompt = sum(int(r["tokens_evaluated"] or 0) for r in measured_by_id.values())
            total_http_wall = sum(float(r["http_wall_s"]) for r in measured_by_id.values())
            complete_tps = total_emitted / max(total_http_wall, 1e-9)
            result["throughput"] = {
                "mode": "B1_sequential",
                "num_requests": len(measured_by_id),
                "total_prompt_tokens": total_prompt,
                "total_emitted_tokens": total_emitted,
                "total_http_wall_s": round(total_http_wall, 4),
                "complete_request_tok_s": round(complete_tps, 3),
                "mean_predicted_per_second": round(
                    sum(float(r["timings"].get("predicted_per_second", 0.0)) for r in measured_by_id.values())
                    / max(len(measured_by_id), 1),
                    3,
                ),
                "mean_prompt_per_second": round(
                    sum(float(r["timings"].get("prompt_per_second", 0.0)) for r in measured_by_id.values())
                    / max(len(measured_by_id), 1),
                    3,
                ),
            }
        else:
            assert len(prompts) % batch_size == 0
            num_waves = len(prompts) // batch_size
            for w_idx in range(num_waves):
                wave_prompts = prompts[w_idx * batch_size : (w_idx + 1) * batch_size]
                barrier = threading.Barrier(batch_size)

                def _call(p_item: dict[str, str]) -> dict[str, Any]:
                    barrier.wait()
                    r = run_completion(base_url, p_item["text"], n_predict=N_PREDICT)
                    r["id"] = p_item["id"]
                    return r

                wave_t0 = time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as ex:
                    wave_res = list(ex.map(_call, wave_prompts))
                wave_t1 = time.monotonic()
                wave_span_s = wave_t1 - wave_t0

                max_start = max(r["t_start"] for r in wave_res)
                min_end = min(r["t_end"] for r in wave_res)
                overlap_s = min_end - max_start
                wave_emitted = sum(int(r["tokens_predicted"] or 0) for r in wave_res)
                wave_prompt = sum(int(r["tokens_evaluated"] or 0) for r in wave_res)

                for r in wave_res:
                    measured_by_id[r["id"]] = r

                waves_info.append(
                    {
                        "wave": w_idx,
                        "prompt_ids": [p["id"] for p in wave_prompts],
                        "wave_wall_s": round(wave_span_s, 4),
                        "overlap_s": round(overlap_s, 4),
                        "all_overlapped": overlap_s > 0.0,
                        "wave_prompt_tokens": wave_prompt,
                        "wave_emitted_tokens": wave_emitted,
                        "wave_aggregate_tok_s": round(wave_emitted / max(wave_span_s, 1e-9), 3),
                        "per_request_http_wall_s": {r["id"]: round(r["http_wall_s"], 4) for r in wave_res},
                    }
                )
                print(
                    f"  [{name}] wave {w_idx}: out={wave_emitted} wall={wave_span_s:.3f}s "
                    f"agg={wave_emitted / max(wave_span_s, 1e-9):.2f} tok/s overlap={overlap_s:.3f}s",
                    flush=True,
                )

            total_emitted = sum(w["wave_emitted_tokens"] for w in waves_info)
            total_prompt = sum(w["wave_prompt_tokens"] for w in waves_info)
            sum_wave_wall = sum(w["wave_wall_s"] for w in waves_info)
            req_latencies = sorted(r["http_wall_s"] for r in measured_by_id.values())
            result["waves"] = waves_info
            result["throughput"] = {
                "mode": f"B{batch_size}_synchronized_waves",
                "num_waves": len(waves_info),
                "num_requests": len(measured_by_id),
                "all_waves_overlapped": all(w["all_overlapped"] for w in waves_info),
                "total_prompt_tokens": total_prompt,
                "total_emitted_tokens": total_emitted,
                "sum_wave_wall_s": round(sum_wave_wall, 4),
                "aggregate_complete_tok_s": round(total_emitted / max(sum_wave_wall, 1e-9), 3),
                "per_slot_mean_tok_s": round((total_emitted / max(sum_wave_wall, 1e-9)) / batch_size, 3),
                "http_latency_min_s": round(req_latencies[0], 4),
                "http_latency_median_s": round(req_latencies[len(req_latencies) // 2], 4),
                "http_latency_max_s": round(req_latencies[-1], 4),
            }

        metrics_after_meas = fetch_metrics(base_url)

        # Optional B1 repeatability check (after measured metrics captured so throughput stays pure)
        if repeat_ids:
            repeat_by_id: dict[str, dict[str, Any]] = {}
            prompt_map = {p["id"]: p["text"] for p in prompts}
            for pid in repeat_ids:
                r = run_completion(base_url, prompt_map[pid], n_predict=N_PREDICT)
                r["id"] = pid
                repeat_by_id[pid] = r
            result["b1_self_repeat_parity"] = compare_against_ref(repeat_by_id, measured_by_id)

        metrics_final = fetch_metrics(base_url)

        result["status"] = "ok"
        result["metrics_measured_delta"] = diff_metrics(metrics_after_meas, metrics_before_meas)
        result["metrics_final_totals"] = extract_draft_counters(metrics_final)
        result["responses"] = measured_by_id

        # Explicitly check draft-off invariants
        m_tot = result["metrics_final_totals"]
        result["draft_off_verified"] = (
            m_tot.get("llamacpp:spec_decode_num_draft_tokens_total") == 0.0
            and m_tot.get("llamacpp:spec_decode_num_accepted_tokens_total") == 0.0
            and m_tot.get("llamacpp:spec_decode_num_drafts_total") == 0.0
        )
        result["uncached_prompt_verified"] = (
            m_tot.get("llamacpp:prompt_tokens_cached_total") == 0.0
        )
        return result

    except Exception as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(f"  [{name}] ERROR: {result['error']}", flush=True)
        return result
    finally:
        if monitor is not None:
            result["mem_peak_during_run"] = monitor.stop()
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        log_f.close()
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        result["parsed_log"] = parse_server_log(log_text)
        result["log_path"] = str(log_path)
        result["scenario_wall_s"] = round(time.monotonic() - scenario_t0, 3)
        # Brief pause so GPU releases VRAM cleanly before next scenario
        time.sleep(1.5)


def main() -> int:
    t_global = time.monotonic()
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    pins = json.loads(PINS_PATH.read_text(encoding="utf-8"))
    target_pin = next(f for f in pins["files"] if f["role"] == "target")
    assert MODEL_PATH.exists(), f"Missing model: {MODEL_PATH}"
    assert MODEL_PATH.stat().st_size == int(target_pin["size"]), "Model size mismatch"
    assert SERVER_BIN.exists(), f"Missing server binary: {SERVER_BIN}"

    runtime_dir = SERVER_BIN.parent
    inventory = {
        "server_bin": str(SERVER_BIN),
        "server_sha256": sha256_file(SERVER_BIN),
        "libllama_sha256": sha256_file(runtime_dir / "libllama.so"),
        "libggml_cuda_sha256": sha256_file(runtime_dir / "libggml-cuda.so"),
        "model_path": str(MODEL_PATH),
        "model_size_bytes": MODEL_PATH.stat().st_size,
        "model_pinned_sha256": target_pin["sha256"],
        "n_predict": N_PREDICT,
        "num_synthetic_prompts": len(SYNTHETIC_PROMPTS),
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    scenarios: dict[str, dict[str, Any]] = {}

    def elapsed() -> float:
        return time.monotonic() - t_global

    # 1. Primary B1: CPU-mapped embedding + automatic fit, 2048 ctx/slot
    s_b1_cpu = run_scenario(
        name="b1_cpu_embd_fit_c2048",
        batch_size=1,
        ctx_per_slot=2048,
        extra_args=["-ot", r"token_embd\.weight=CPU", "-fit", "on", "-fitt", "512", "-fitc", "2048"],
        prompts=SYNTHETIC_PROMPTS,
        repeat_ids=["synth_01_arith", "synth_02_code"],
    )
    scenarios[s_b1_cpu["name"]] = s_b1_cpu

    # 2. Primary B4: CPU-mapped embedding + automatic fit, 2048 ctx/slot (8192 total)
    if elapsed() < MAX_TOTAL_GPU_SECONDS - 90:
        s_b4_cpu = run_scenario(
            name="b4_cpu_embd_fit_c2048",
            batch_size=4,
            ctx_per_slot=2048,
            extra_args=["-ot", r"token_embd\.weight=CPU", "-fit", "on", "-fitt", "512", "-fitc", "8192"],
            prompts=SYNTHETIC_PROMPTS,
        )
        if s_b1_cpu["status"] == "ok" and s_b4_cpu["status"] == "ok":
            s_b4_cpu["parity_vs_b1_cpu_embd"] = compare_against_ref(
                s_b4_cpu["responses"], s_b1_cpu["responses"]
            )
        scenarios[s_b4_cpu["name"]] = s_b4_cpu

    # 3. Comparison B1: automatic fit ONLY (no explicit -ot CPU embedding)
    if elapsed() < MAX_TOTAL_GPU_SECONDS - 120:
        subset = SYNTHETIC_PROMPTS if s_b1_cpu.get("scenario_wall_s", 999) < 75 else SYNTHETIC_PROMPTS[:4]
        s_b1_fit = run_scenario(
            name="b1_auto_fit_only_c2048",
            batch_size=1,
            ctx_per_slot=2048,
            extra_args=["-fit", "on", "-fitt", "512", "-fitc", "2048"],
            prompts=subset,
        )
        if s_b1_cpu["status"] == "ok" and s_b1_fit["status"] == "ok":
            s_b1_fit["parity_vs_b1_cpu_embd"] = compare_against_ref(
                s_b1_fit["responses"], s_b1_cpu["responses"]
            )
        scenarios[s_b1_fit["name"]] = s_b1_fit

    # 4. Comparison B4: automatic fit ONLY (no explicit -ot CPU embedding)
    if elapsed() < MAX_TOTAL_GPU_SECONDS - 120:
        subset_b4 = SYNTHETIC_PROMPTS if elapsed() < MAX_TOTAL_GPU_SECONDS - 220 else SYNTHETIC_PROMPTS[:4]
        s_b4_fit = run_scenario(
            name="b4_auto_fit_only_c2048",
            batch_size=4,
            ctx_per_slot=2048,
            extra_args=["-fit", "on", "-fitt", "512", "-fitc", "8192"],
            prompts=subset_b4,
        )
        if s_b1_cpu["status"] == "ok" and s_b4_fit["status"] == "ok":
            s_b4_fit["parity_vs_b1_cpu_embd"] = compare_against_ref(
                s_b4_fit["responses"], s_b1_cpu["responses"]
            )
        if scenarios.get("b1_auto_fit_only_c2048", {}).get("status") == "ok" and s_b4_fit["status"] == "ok":
            s_b4_fit["parity_vs_b1_auto_fit"] = compare_against_ref(
                s_b4_fit["responses"], scenarios["b1_auto_fit_only_c2048"]["responses"]
            )
        scenarios[s_b4_fit["name"]] = s_b4_fit

    # 5. Stretch probe: B4 at 4096 ctx/slot (16384 total) with CPU-mapped embedding + fit
    if elapsed() < MAX_TOTAL_GPU_SECONDS - 100:
        s_b4_4k = run_scenario(
            name="b4_cpu_embd_fit_c4096",
            batch_size=4,
            ctx_per_slot=4096,
            extra_args=["-ot", r"token_embd\.weight=CPU", "-fit", "on", "-fitt", "512", "-fitc", "16384"],
            prompts=SYNTHETIC_PROMPTS[:4],
        )
        if s_b1_cpu["status"] == "ok" and s_b4_4k["status"] == "ok":
            s_b4_4k["parity_vs_b1_cpu_embd"] = compare_against_ref(
                s_b4_4k["responses"], s_b1_cpu["responses"]
            )
        scenarios[s_b4_4k["name"]] = s_b4_4k

    # 6. Explicit no-fit control: -ngl 99 -fit off at B1 c2048 (no -ot) to verify default tensor placement
    if elapsed() < MAX_TOTAL_GPU_SECONDS - 40:
        s_probe = run_scenario(
            name="b1_all_gpu_no_fit_c2048",
            batch_size=1,
            ctx_per_slot=2048,
            extra_args=["-ngl", "99", "-fit", "off"],
            prompts=SYNTHETIC_PROMPTS[:2],
        )
        if s_b1_cpu["status"] == "ok" and s_probe["status"] == "ok":
            s_probe["parity_vs_b1_cpu_embd"] = compare_against_ref(
                s_probe["responses"], s_b1_cpu["responses"]
            )
        scenarios[s_probe["name"]] = s_probe

    total_s = elapsed()
    output = {
        "inventory": inventory,
        "total_gpu_wall_seconds": round(total_s, 2),
        "within_10_gpu_min_budget": total_s <= 600.0,
        "scenarios": scenarios,
        "finished_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    RESULTS_JSON.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"\nSMOKE_COMPLETE total_wall_s={total_s:.2f} budget_ok={total_s <= 600.0}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
