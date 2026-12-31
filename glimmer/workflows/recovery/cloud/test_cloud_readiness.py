#!/usr/bin/env python3
"""Offline local proof suite for Glimmer NVFP4 cloud readiness.

Proves locally (zero cloud spend, zero data upload):
  1. Glimmer NVFP4 bootstrap manifests (GGUF and official safetensors) pass strict validation,
     synthetic artifact verify, corruption/missing detection, path traversal refusal,
     mutable revision refusal, and IQ3-in-NVFP4-manifest refusal.
  2. Cloud specs pass bitdraft.ops.cloud validation (GCP Spot g4-standard-48 + Hyperdisk
     Balanced within live quotas & $390 kill-switch ceiling; Colab bounded chunk spec).
  3. Persistent checkpointing + preemption-triggered backup + CAS remote sync + conflict
     rejection + clean-directory restore pass byte-for-byte via bitdraft.ops.
"""

from __future__ import annotations

import hashlib
import http.server
import json
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bitdraft.io import write_json  # noqa: E402
from bitdraft.ops.backup import BackupStore  # noqa: E402
from bitdraft.ops.cloud import (  # noqa: E402
    GcpPreemptionWatcher,
    validate_cloud_spec_file,
)
from bitdraft.ops.manifest import (  # noqa: E402
    PLAN_SCHEMA,
    ArtifactSelection,
    stage_workspace,
)
from bitdraft.ops.remote import (  # noqa: E402
    PreconditionFailedError,
    RemoteConflictError,
    RemoteObject,
    RemoteSyncer,
)

CLOUD_DIR = Path(__file__).resolve().parent


class InMemoryCasTransport:
    """In-memory RemoteTransport implementing GCS-style generation-matched CAS."""

    def __init__(self) -> None:
        self._objects: dict[str, tuple[bytes, int, str]] = {}
        self._next_gen = 1

    def stat(self, key: str) -> RemoteObject | None:
        item = self._objects.get(key)
        if item is None:
            return None
        payload, gen, digest = item
        return RemoteObject(key=key, generation=str(gen), size=len(payload), sha256=digest)

    def read_bytes(self, key: str) -> tuple[bytes, str]:
        item = self._objects.get(key)
        if item is None:
            raise FileNotFoundError(key)
        payload, gen, _ = item
        return payload, str(gen)

    def put_bytes(
        self,
        payload: bytes,
        key: str,
        *,
        if_generation_match: str | None = None,
    ) -> RemoteObject:
        cur = self._objects.get(key)
        cur_gen = "0" if cur is None else str(cur[1])
        if if_generation_match is not None and if_generation_match != cur_gen:
            raise PreconditionFailedError(
                f"generation mismatch for {key}: expected {if_generation_match}, got {cur_gen}"
            )
        gen = self._next_gen
        self._next_gen += 1
        digest = hashlib.sha256(payload).hexdigest()
        self._objects[key] = (payload, gen, digest)
        return RemoteObject(key=key, generation=str(gen), size=len(payload), sha256=digest)

    def put_file(
        self,
        local_path: Path,
        key: str,
        *,
        if_generation_match: str | None = None,
    ) -> RemoteObject:
        return self.put_bytes(
            local_path.read_bytes(),
            key,
            if_generation_match=if_generation_match,
        )

    def list_prefix(self, prefix: str) -> list[str]:
        return sorted(k for k in self._objects if k.startswith(prefix))


class TestGlimmerBootstrap(unittest.TestCase):
    def test_manifests_and_bootstrap_guards(self) -> None:
        script = [sys.executable, str(CLOUD_DIR / "bootstrap.py")]
        for pins_name in ("pins-glimmer-nvfp4-gguf.json", "pins-glimmer-nvfp4-official.json"):
            res = subprocess.run(
                script + ["plan", "--pins", str(CLOUD_DIR / pins_name)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Muse-Glimmer-1.5-30B NVFP4", res.stdout)

        deps_res = subprocess.run(
            script + ["deps"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn('"python"', deps_res.stdout)

        with TemporaryDirectory(dir=CLOUD_DIR) as td:
            folder = Path(td)
            data = json.loads((CLOUD_DIR / "pins-glimmer-nvfp4-gguf.json").read_text())
            cfg = folder / "pins.json"

            def check(mode: str, expect_ok: bool, expected: str) -> None:
                cfg.write_text(json.dumps(data))
                p = subprocess.run(
                    script + [mode, "--root", td, "--pins", str(cfg)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(p.returncode == 0, expect_ok, p.stdout + p.stderr)
                self.assertIn(expected, p.stdout + p.stderr)

            for idx, entry in enumerate(data["files"]):
                payload = bytes([(idx + 1) * 17]) * 128
                local_name = entry.get("local_name") or Path(entry["name"]).name
                (folder / local_name).write_bytes(payload)
                entry["size"] = len(payload)
                entry["sha256"] = hashlib.sha256(payload).hexdigest()

            check("verify", True, "verified")

            # Corrupt second artifact
            second = folder / Path(data["files"][1]["name"]).name
            second.write_bytes(b"\x00" * 128)
            check("verify", False, "invalid or missing")

            # Missing artifact
            second.unlink()
            check("verify", False, "invalid or missing")

            # Reject development-only IQ3 in NVFP4 manifest
            bad_iq3 = json.loads(json.dumps(data))
            bad_iq3["files"][0]["name"] = "Muse-Glimmer-1.5-30B-IQ3_XXS.gguf"
            cfg.write_text(json.dumps(bad_iq3))
            p = subprocess.run(script + ["plan", "--pins", str(cfg)], capture_output=True, text=True)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("development-only quant", p.stdout + p.stderr)

            # Reject path traversal
            data["files"][0]["name"] = "../escape.gguf"
            check("plan", False, "invalid artifact path")

            # Reject mutable branch revision
            data["files"][0]["name"] = "Muse-Glimmer-1.5-30B-NVFP4.gguf"
            data["revision"] = "main"
            check("plan", False, "immutable default revision")


class TestCloudSpecs(unittest.TestCase):
    def test_validate_gcp_and_colab_specs(self) -> None:
        gcp_spec = CLOUD_DIR / "gcp-glimmer-nvfp4-launch-spec.json"
        colab_spec = CLOUD_DIR / "colab-glimmer-nvfp4-chunk-spec.json"

        gcp_out = validate_cloud_spec_file(gcp_spec)
        self.assertEqual(gcp_out["status"], "valid")
        self.assertEqual(gcp_out["provider"], "gcp")
        self.assertEqual(gcp_out["machine_type"], "g4-standard-48")
        self.assertEqual(gcp_out["aggregate_gpus"], 1)
        self.assertLessEqual(float(gcp_out["conservative_spend_usd"]), float(gcp_out["max_spend_usd"]))

        colab_out = validate_cloud_spec_file(colab_spec)
        self.assertEqual(colab_out["status"], "valid")
        self.assertEqual(colab_out["provider"], "colab")

        # Also prove CLI entrypoint works cleanly
        for spec in (gcp_spec, colab_spec):
            p = subprocess.run(
                [sys.executable, "-m", "bitdraft.ops", "validate-cloud", str(spec)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            parsed = json.loads(p.stdout)
            self.assertEqual(parsed["status"], "valid")


class TestPersistentCheckpointingAndPreemption(unittest.TestCase):
    def test_preemption_backup_remote_sync_and_restore(self) -> None:
        with TemporaryDirectory(dir=CLOUD_DIR) as td:
            base = Path(td)
            repo = base / "repo"
            (repo / "bitdraft").mkdir(parents=True)
            (repo / "bitdraft" / "__init__.py").write_text("VERSION = 'glimmer-drill'\n")
            (repo / "pyproject.toml").write_text('[project]\nname = "bitdraft"\n')
            (repo / "uv.lock").write_text("version = 1\n")

            cfg_src = base / "glimmer-train-config.json"
            cfg_src.write_text(json.dumps({"updates": 1000}) + "\n", encoding="utf-8")

            plan = {
                "schema": PLAN_SCHEMA,
                "run_id": "glimmer-nvfp4-ckpt-drill",
                "description": "Local persistent checkpointing and preemption drill",
                "inputs": [
                    {
                        "name": "train-config",
                        "source": str(cfg_src),
                        "dest": "configs/glimmer.json",
                        "mode": "copy",
                    }
                ],
                "steps": [
                    {
                        "id": "train-glimmer",
                        "kind": "train",
                        "output": "out-train",
                        "config": "configs/glimmer.json",
                    }
                ],
                "backup": {
                    "artifacts": {
                        "include": ["configs/**", "out-train/**"],
                        "exclude": ["**/*.f16"],
                        "required": ["ops/stage-manifest.json"],
                        "latest_only": {"out-train/checkpoints/step-*.pt": 1},
                    },
                    "keep_generations": 2,
                    "on_checkpoint": True,
                    "poll_seconds": 0.1,
                },
                "policy": {"threads": 2, "grace_seconds": 5.0},
            }
            work = base / "work"
            stage_workspace(write_json(base / "plan.json", plan), work, repo_root=repo)

            ckpt_dir = work / "out-train" / "checkpoints"
            ckpt_dir.mkdir(parents=True)
            ckpt1 = ckpt_dir / "step-0000100.pt"
            ckpt1.write_bytes(b"glimmer-nvfp4-state-step-100" * 64)

            store = BackupStore(base / "backup-store")
            sel = ArtifactSelection(
                include=("configs/**", "out-train/**"),
                exclude=("**/*.f16",),
                required=("ops/stage-manifest.json",),
                latest_only={"out-train/checkpoints/step-*.pt": 1},
            )
            transport = InMemoryCasTransport()
            syncer = RemoteSyncer(store, transport)

            # Generation 1 backup + remote sync
            gen1 = store.backup(work, selection=sel, reason="checkpoint-100")
            sync1 = syncer.sync_generation(str(gen1["gen_id"]))
            self.assertEqual(sync1["status"], "synced")
            teardown1 = syncer.require_synced_before_teardown()
            self.assertEqual(teardown1["status"], "teardown_safe")

            # Simulate GCP 120s Spot preemption notice via local loopback metadata server
            preempt_flag = {"preempted": False}

            class Handler(http.server.BaseHTTPRequestHandler):
                def do_GET(self) -> None:
                    self.send_response(200)
                    self.end_headers()
                    body = b"TRUE\n" if preempt_flag["preempted"] else b"FALSE\n"
                    self.wfile.write(body)

                def log_message(self, format: str, *args: object) -> None:
                    return

            server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
            port = server.server_address[1]
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()
            fired = threading.Event()
            reasons: list[str] = []
            watcher = GcpPreemptionWatcher(
                metadata_url=f"http://127.0.0.1:{port}/computeMetadata/v1/instance/preempted",
                timeout_seconds=2.0,
                retry_seconds=0.05,
            )
            try:
                watcher.start(lambda reason: (reasons.append(reason), fired.set()))
                # Write step 200 checkpoint then flip preemption signal
                ckpt2 = ckpt_dir / "step-0000200.pt"
                ckpt2.write_bytes(b"glimmer-nvfp4-state-step-200" * 64)
                preempt_flag["preempted"] = True
                self.assertTrue(fired.wait(timeout=3.0), "GCP preemption watcher did not fire")
                self.assertEqual(reasons, ["gcp-metadata-preempted"])
            finally:
                watcher.stop()
                server.shutdown()
                server.server_close()

            # Preemption flush -> generation 2 -> CAS pointer advance
            gen2 = store.backup(work, selection=sel, reason="preemption-flush")
            sync2 = syncer.sync_generation(str(gen2["gen_id"]))
            self.assertEqual(sync2["status"], "synced")
            verified_remote = syncer.verify_remote()
            self.assertEqual(verified_remote["gen_id"], gen2["gen_id"])
            self.assertEqual(verified_remote["previous_gen_id"], gen1["gen_id"])

            # Stale generation sync is safely skipped without regressing remote pointer
            stale = syncer.sync_generation(str(gen1["gen_id"]))
            self.assertEqual(stale["status"], "stale_skipped")

            # Clean-host restore proves exact byte-for-byte recovery of latest checkpoint
            restored_work = base / "fresh-host-work"
            restore_rec = store.restore(restored_work, repo_root=repo)
            self.assertEqual(restore_rec["gen_id"], gen2["gen_id"])
            restored_ckpt = restored_work / "out-train" / "checkpoints" / "step-0000200.pt"
            self.assertTrue(restored_ckpt.is_file())
            self.assertEqual(restored_ckpt.read_bytes(), ckpt2.read_bytes())
            # latest_only=1 should keep only step-0000200.pt, not step-0000100.pt
            self.assertFalse((restored_work / "out-train" / "checkpoints" / "step-0000100.pt").exists())

            # Divergent remote pointer corruption must raise RemoteConflictError
            ptr_bytes, ptr_gen = transport.read_bytes("pointer.json")
            doc = json.loads(ptr_bytes.decode())
            doc["current"]["content_sha256"] = "0" * 64
            transport.put_bytes(json.dumps(doc).encode(), "pointer.json", if_generation_match=ptr_gen)
            with self.assertRaises(RemoteConflictError):
                syncer.verify_remote()


if __name__ == "__main__":
    unittest.main(verbosity=2)
