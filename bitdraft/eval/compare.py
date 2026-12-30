import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import bitdraft.data.isolation as isolation
from bitdraft.clock import now
from bitdraft.config import (
    EXACT_B1_GREEDY_PROFILE,
    QUALIFIED_RUNTIME_PROFILE,
    exact_b1_greedy_runtime_env,
    project_root,
    qualified_runtime_env,
)
from bitdraft.data.protection import has_heldout_identity, has_heldout_record_identity
from bitdraft.eval.metrics import (
    by_scenario,
    compact_json,
    json_sha256,
    reconcile,
    relative_speed,
    reported_band,
    selection_order,
    server_seconds,
    signature,
    task_scenario,
    totals,
    verify_completion,
)
from bitdraft.eval.stats import against_baseline, paired, partitions
from bitdraft.eval.verifier import mapped_files, validate_sampler_result
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    integer,
    number,
    read_json,
    record,
    sequence,
    sha256_file,
    string,
    write_json,
)
from bitdraft.runtime.server import (
    DEFAULT_SPECULATION,
    LIVE_SECONDS,
    LIVE_TURNS,
    SPECULATION_TYPES,
    completion_payload,
    cuda_identity,
    launch_server,
    parse_resident_memory,
    port_number,
    process_owner,
    process_runtime_env,
    request,
    server_argv,
)

NVFP4_PROFILE = "bitdraft-1.3-nvfp4"
NVFP4_SHA256 = "5447bdb8596601fa20f41e849da0a15fca7da389d3ffdab6d0aeb64634064fa5"
APPROVED_RUNTIME_ENV_KEYS: frozenset[str] = frozenset(
    {
        *qualified_runtime_env(1, speculative=True, consistent_fa=True),
        *qualified_runtime_env(2, speculative=True),
        "BITDRAFT_BATCH_TRACE",
        "BITDRAFT_GPU_TOP1_TRACE",
        "BITDRAFT_FAST_TOPP",
        "BITDRAFT_FAST_TOPP_THREADS",
    }
)
B1_FORBIDDEN_ACTIVE_ENV_KEYS: frozenset[str] = frozenset(
    {
        "BITDRAFT_WIDE_MMVQ",
        "BITDRAFT_WIDE_MMVQ_MIN",
        "BITDRAFT_WIDE_Q6K",
        "BITDRAFT_WIDE_NVFP4_3W",
        "BITDRAFT_WIDE_SPLIT_SMALL",
        "BITDRAFT_BATCH_PACK",
        "BITDRAFT_PACK_DRAFT",
        "BITDRAFT_PACK_PROCESS",
        "BITDRAFT_PACK_W1WIDE",
        "BITDRAFT_PACK_SHORTLIST",
    }
)

LIVE_TIERS: frozenset[str] = frozenset(
    {"live", "agentic-slice", "agentic-suite", "agentic-confirmation"}
)
MULTI_BLOCK_TIERS: frozenset[str] = frozenset({"full", "harness", "comparison", "prefix"})
VALID_ROLES: frozenset[str] = frozenset({"dev", "confirmation", "train"})
REQUIRED_FIELDS: frozenset[str] = frozenset(
    {
        "schema",
        "source",
        "binary",
        "libraries",
        "target",
        "arms",
        "workload",
        "repeats",
        "warmups",
        "context",
        "depth",
        "role",
        "tier",
    }
)
OPTIONAL_FIELDS: frozenset[str] = frozenset(
    {
        "exclusions",
        "diagnostic",
        "sampling",
        "calibration",
        "depths",
        "speculation",
        "shortlists",
        "paired_control",
        "target_profile",
        "runtime_env",
    }
)
TASK_REQUIRED: frozenset[str] = frozenset(
    {"id", "group", "role", "category", "messages", "output_cap"}
)
TASK_OPTIONAL: frozenset[str] = frozenset(
    {
        "tools",
        "harness",
        "ancestry",
        "fixture",
        "followup",
        "thinking",
        "scenario",
        "project",
        "style",
        "task_kind",
    }
)


@dataclass(frozen=True)
class FilePin:
    path: Path
    sha256: str
    size: int

    @classmethod
    def parse(cls, raw: object, root: Path) -> "FilePin":
        if isinstance(raw, str):
            candidate = Path(raw)
            resolved = (candidate if candidate.is_absolute() else root / candidate).resolve()
            if not resolved.is_file():
                raise ValueError(f"missing referenced file: {resolved}")
            return cls.capture(resolved)
        entry = record(raw)
        if set(entry) != {"path", "sha256", "bytes"}:
            raise ValueError("unsupported artifact record")
        candidate = Path(string(entry["path"]))
        resolved = (candidate if candidate.is_absolute() else root / candidate).resolve()
        return cls(resolved, string(entry["sha256"]), integer(entry["bytes"]))

    @classmethod
    def capture(cls, path: Path) -> "FilePin":
        resolved = path.resolve()
        return cls(resolved, sha256_file(resolved), resolved.stat().st_size)

    def verify(self) -> None:
        if not self.path.is_file():
            raise ValueError(f"missing artifact file: {self.path}")
        if self.path.stat().st_size != self.size:
            raise ValueError(f"artifact size mismatch: {self.path}")
        if sha256_file(self.path) != self.sha256:
            raise ValueError(f"artifact sha256 mismatch: {self.path}")

    def to_record(self) -> Record:
        return {"path": str(self.path), "sha256": self.sha256, "bytes": self.size}


@dataclass(frozen=True)
class Arm:
    name: str
    drafter: FilePin | None


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    seeds: tuple[int, ...] = (8101,)
    qualification: FilePin | None = None


def routine_sampled(sampling: Sampling) -> bool:
    return (sampling.temperature, sampling.top_p, sampling.top_k, sampling.min_p) == (
        0.7,
        0.9,
        0,
        0.0,
    )


@dataclass(frozen=True)
class Comparison:
    source: FilePin
    binary: FilePin
    libraries: tuple[FilePin, ...]
    target: FilePin
    arms: tuple[Arm, ...]
    workload: FilePin
    tasks: tuple[Record, ...]
    repeats: int
    warmups: int
    context: int
    depth: int
    role: str
    tier: str
    protected: frozenset[str]
    diagnostic: bool = False
    sampling: Sampling = Sampling()
    depths: tuple[tuple[str, int], ...] = ()
    speculation: tuple[tuple[str, str], ...] = ()
    shortlists: tuple[tuple[str, FilePin], ...] = ()
    paired_control: str | None = None
    target_profile: str | None = None
    runtime_env: tuple[tuple[str, str], ...] | None = None

    @classmethod
    def load(cls, path: Path) -> "Comparison":
        raw = read_json(path)
        if set(raw) - OPTIONAL_FIELDS != REQUIRED_FIELDS or raw["schema"] != "native-comparison-v1":
            raise ValueError("unsupported comparison specification")
        root = path.resolve().parent
        if type(raw.get("diagnostic", False)) is not bool:
            raise ValueError("diagnostic must be an explicit boolean")
        sampling = Sampling()
        if "sampling" in raw:
            settings = record(raw["sampling"])
            if set(settings) != {
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "seeds",
                "qualification",
            }:
                raise ValueError("explicit complete sampling settings required")
            sampling = Sampling(
                number(settings["temperature"]),
                number(settings["top_p"]),
                integer(settings["top_k"]),
                number(settings["min_p"]),
                tuple(integer(v) for v in sequence(settings["seeds"])),
                FilePin.parse(settings["qualification"], root)
                if settings["qualification"] is not None
                else None,
            )
            if (
                not 0 < sampling.temperature <= 2
                or not 0 < sampling.top_p <= 1
                or not 0 <= sampling.min_p <= 1
                or not 0 <= sampling.top_k <= 1000
                or not 1 <= len(sampling.seeds) <= 5
                or len(set(sampling.seeds)) != len(sampling.seeds)
                or any(not 0 <= seed < 2**32 - 1 for seed in sampling.seeds)
            ):
                raise ValueError("sampling parameters outside supported bounds")
        protected = {"heldout24"}
        if "exclusions" in raw:
            exclusion = FilePin.parse(raw["exclusions"], root)
            exclusion.verify()
            protected.update(
                string(value) for value in sequence(read_json(exclusion.path)["identities"])
            )
        arms: list[Arm] = []
        for value in sequence(raw["arms"]):
            row = record(value)
            if set(row) != {"name", "drafter"}:
                raise ValueError("unsupported comparison arm")
            name = string(row["name"])
            if not name.replace("-", "").replace("_", "").isalnum():
                raise ValueError("unsafe arm identifier")
            arms.append(
                Arm(
                    name,
                    FilePin.parse(row["drafter"], root) if row["drafter"] is not None else None,
                )
            )
        arm_names = [a.name for a in arms]
        calibration = raw.get("calibration")
        if calibration is not None and (
            calibration != "target-only"
            or raw["tier"] != "pilot"
            or raw["role"] != "dev"
            or arms != [Arm("target", None)]
        ):
            raise ValueError("calibration requires an explicit target-only DEV pilot")
        if (
            len(set(arm_names)) != len(arm_names)
            or not arms
            or (len(arm_names) < 2 and calibration is None)
        ):
            raise ValueError("unique target and speculative arms required")
        if sum(a.drafter is None for a in arms) != 1 or arms[0] != Arm("target", None):
            raise ValueError("first arm must be target-only, named target")
        workload = FilePin.parse(raw["workload"], root)
        workload.verify()
        panel = read_json(workload.path)
        if set(panel) != {"schema", "tasks"} or panel["schema"] != 1:
            raise ValueError("unsupported workload schema")
        tasks = tuple(record(v) for v in sequence(panel["tasks"]))
        role, tier = string(raw["role"]), string(raw["tier"])
        if role not in VALID_ROLES or not tier.replace("-", "").replace("_", "").isalnum():
            raise ValueError("explicit workload role/tier required")
        if role == "train" and (tier != "screen" or calibration is not None):
            raise ValueError("TRAIN prompts run only as a fresh screen-shaped comparison")
        if tier == "gate" and (role != "confirmation" or calibration is not None):
            raise ValueError("release gate workloads run fresh as confirmation")
        if (
            tier == "gate"
            and sampling.temperature > 0
            and (
                len(sampling.seeds) != 3
                or sampling.qualification is None
                or not routine_sampled(sampling)
            )
        ):
            raise ValueError(
                "sampled gate requests require three seeds, routine sampling and native verifier qualification"
            )
        if not tasks or len(tasks) > 600:
            raise ValueError("workload must hold between 1 and 600 tasks")
        seen: set[str] = set()
        for task in tasks:
            if set(task) - TASK_OPTIONAL != TASK_REQUIRED:
                raise ValueError("unsupported workload task fields")
            identity = string(task["id"])
            if identity in seen or not identity.replace("-", "").replace("_", "").isalnum():
                raise ValueError("duplicate or unsafe task identity")
            seen.add(identity)
            if task["role"] != role or integer(task["output_cap"]) < 1:
                raise ValueError("workload role or output cap mismatch")
            ancestry = record(task.get("ancestry", {}))
            names = {
                identity,
                string(task["group"]),
                string(ancestry.get("source_key", identity)),
                *(string(v) for v in sequence(ancestry.get("aliases", []))),
            }
            if (
                names & protected
                or has_heldout_identity(names)
                or has_heldout_record_identity(task)
            ):
                raise ValueError("protected heldout identity in evaluation workload")
            string(task["category"])
            if "thinking" in task and type(task["thinking"]) is not bool:
                raise ValueError("thinking must be an explicit boolean")
            for field in ("scenario", "project", "style", "task_kind"):
                if field in task:
                    string(task[field])
            messages = sequence(task["messages"])
            if not messages:
                raise ValueError("empty conversation")
            for value in messages:
                message = record(value)
                string(message["role"])
                if not isinstance(message.get("content"), str):
                    raise ValueError("message content must be text")
        repeats, warmups = integer(raw["repeats"]), integer(raw["warmups"])
        context, depth = integer(raw["context"]), integer(raw["depth"])
        if (
            not 1 <= repeats <= 20
            or not 0 <= warmups <= 20
            or not 16 <= context <= 65536
            or not 1 <= depth <= 15
        ):
            raise ValueError("comparison execution bounds invalid")
        drafting = {a.name for a in arms if a.drafter is not None}
        if "depths" in raw and not record(raw["depths"]):
            raise ValueError("declared per-arm depths must name at least one arm")
        depths = tuple(
            sorted((name, integer(value)) for name, value in record(raw.get("depths", {})).items())
        )
        if any(name not in drafting or not 1 <= value <= 15 for name, value in depths):
            raise ValueError("per-arm depth requires a drafting arm and a depth from 1 to 15")
        if "speculation" in raw and not record(raw["speculation"]):
            raise ValueError("declared per-arm speculation must name at least one arm")
        speculation = tuple(
            sorted(
                (name, string(value)) for name, value in record(raw.get("speculation", {})).items()
            )
        )
        if any(
            name not in drafting or value not in SPECULATION_TYPES for name, value in speculation
        ):
            raise ValueError(
                "per-arm speculation requires a drafting arm and a supported speculative type"
            )
        if "shortlists" in raw and not record(raw["shortlists"]):
            raise ValueError("declared per-arm shortlists must name at least one arm")
        shortlists = tuple(
            sorted(
                (name, FilePin.parse(value, root))
                for name, value in record(raw.get("shortlists", {})).items()
            )
        )
        if any(
            name not in drafting
            or dict(speculation).get(name, DEFAULT_SPECULATION) != DEFAULT_SPECULATION
            for name, _ in shortlists
        ):
            raise ValueError("a per-arm shortlist requires a measured draft-dflash arm")
        control = string(raw["paired_control"]) if "paired_control" in raw else None
        if control is not None and (
            control not in drafting
            or len(drafting) < 2
            or sampling.temperature > 0
            or tier in LIVE_TIERS
        ):
            raise ValueError(
                "paired_control requires fresh greedy comparisons with two measured drafters"
            )
        target = FilePin.parse(raw["target"], root)
        profile = string(raw["target_profile"]) if "target_profile" in raw else None
        if profile is not None:
            if profile != NVFP4_PROFILE or target.sha256 != NVFP4_SHA256:
                raise ValueError("expected the pinned BitDraft 1.3 NVFP4 target")
            if tier == "gate":
                raise ValueError("the 1.3 target profile is separate from the frozen v1 gate")
            if any(mode == "draft-mtp" for _, mode in speculation):
                raise ValueError("the NVFP4 target profile requires built-in MTP off")
        runtime_env: tuple[tuple[str, str], ...] | None = None
        if "runtime_env" in raw and tier == "gate":
            raise ValueError("runtime_env is not permitted on the frozen v1 gate")
        if "runtime_env" in raw and raw["runtime_env"] is not None:
            raw_env = raw["runtime_env"]
            exact_b1_env = exact_b1_greedy_runtime_env()
            if raw_env == QUALIFIED_RUNTIME_PROFILE:
                env_map = qualified_runtime_env(1, speculative=True)
            elif raw_env == EXACT_B1_GREEDY_PROFILE:
                env_map = exact_b1_env
            else:
                env_rec = record(raw_env)
                if not env_rec or any(
                    not k.strip() or not isinstance(v, str) for k, v in env_rec.items()
                ):
                    raise ValueError("runtime_env must map nonempty names to string values")
                env_map = {k: str(v) for k, v in env_rec.items()}
                if "GGML_CUDA_GRAPH_CHUNK_SIZE" in env_map:
                    if env_map != exact_b1_env:
                        raise ValueError(
                            "runtime_env with GGML_CUDA_GRAPH_CHUNK_SIZE must exactly match "
                            f"{EXACT_B1_GREEDY_PROFILE!r}"
                        )
                else:
                    bad_keys = sorted(k for k in env_map if k not in APPROVED_RUNTIME_ENV_KEYS)
                    if bad_keys:
                        raise ValueError(
                            "runtime_env only permits approved BITDRAFT_* variables, rejected: "
                            + ", ".join(bad_keys)
                        )
                    packing = any(
                        env_map.get(key) not in (None, "", "0")
                        for key in ("BITDRAFT_PACK_DRAFT", "BITDRAFT_PACK_PROCESS")
                    )
                    if packing and (
                        env_map.get("BITDRAFT_PACK_FA_CONSISTENT") != "1"
                        or env_map.get("BITDRAFT_PACK_WSP_CONSISTENT") != "1"
                    ):
                        raise ValueError("unsafe p1f0 runtime_env rejected")
                    active_wide_packed = sorted(
                        k
                        for k in B1_FORBIDDEN_ACTIVE_ENV_KEYS
                        if env_map.get(k) not in (None, "", "0")
                    )
                    if active_wide_packed:
                        raise ValueError(
                            "runtime_env forbids wide/packed B>1 flags on B1 comparisons: "
                            + ", ".join(active_wide_packed)
                        )
            if env_map == exact_b1_env:
                if sampling.temperature > 0:
                    raise ValueError(
                        f"{EXACT_B1_GREEDY_PROFILE} is restricted to exact greedy B1 comparisons"
                    )
                if tier in LIVE_TIERS:
                    raise ValueError(
                        f"{EXACT_B1_GREEDY_PROFILE} is not permitted on live workflow tiers"
                    )
            runtime_env = tuple(sorted(env_map.items()))
        return cls(
            FilePin.parse(raw["source"], root),
            FilePin.parse(raw["binary"], root),
            tuple(FilePin.parse(v, root) for v in sequence(raw["libraries"])),
            target,
            tuple(arms),
            workload,
            tasks,
            repeats,
            warmups,
            context,
            depth,
            role,
            tier,
            frozenset(protected),
            raw.get("diagnostic", False) is True,
            sampling,
            depths,
            speculation,
            shortlists,
            control,
            profile,
            runtime_env,
        )

    def env_dict(self) -> dict[str, str] | None:
        return dict(self.runtime_env) if self.runtime_env is not None else None

    def uses_exact_b1_greedy(self) -> bool:
        return (
            self.runtime_env is not None and dict(self.runtime_env) == exact_b1_greedy_runtime_env()
        )

    def depth_of(self, name: str) -> int:
        return dict(self.depths).get(name, self.depth)

    def speculation_of(self, name: str) -> str:
        return dict(self.speculation).get(name, DEFAULT_SPECULATION)

    def shortlist_of(self, name: str) -> FilePin | None:
        return dict(self.shortlists).get(name)

    def shortlist_path(self, name: str) -> Path | None:
        shortlist = self.shortlist_of(name)
        return shortlist.path if shortlist is not None else None

    def arm_depths(self) -> Record:
        return {
            arm.name: self.depth_of(arm.name) if arm.drafter is not None else None
            for arm in self.arms
        }

    def serving_identity(self, depth: int | None = None) -> tuple[str, ...]:
        return (
            self.source.sha256,
            self.binary.sha256,
            self.target.sha256,
            *sorted(ref.sha256 for ref in self.libraries),
            str(self.context),
            str(self.depth if depth is None else depth),
            self.role,
        )

    def runtime_identity(self) -> tuple[str, ...]:
        identity = self.serving_identity()
        return identity[:-2] + identity[-1:]

    def block_count(self) -> int:
        return min(len(self.arms), len(self.tasks)) if self.tier in MULTI_BLOCK_TIERS else 1

    def server_args(self, arm: Arm, port: int) -> list[str]:
        return server_argv(
            self.binary.path,
            self.target.path,
            port,
            self.context,
            drafter=arm.drafter.path if arm.drafter is not None else None,
            depth=self.depth_of(arm.name),
            speculation=self.speculation_of(arm.name),
            shortlist=self.shortlist_path(arm.name),
        )

    def arm_protocol(self, name: str) -> Record:
        depth = self.depth_of(name)
        shortlist = self.shortlist_of(name)
        return {
            "policy": "native-sampled-request-v3"
            if self.sampling.temperature
            else "native-greedy-request-v3"
            if self.tier not in LIVE_TIERS
            else "native-live-v3",
            "target_arguments": server_argv(
                Path("server"), Path("target"), 0, self.context, None, depth
            ),
            "draft_arguments": server_argv(
                Path("server"),
                Path("target"),
                0,
                self.context,
                Path("drafter"),
                depth,
                speculation=self.speculation_of(name),
                shortlist=Path("shortlist") if shortlist is not None else None,
            ),
            "request": completion_payload(
                [],
                0,
                8101,
                self.sampling.temperature,
                self.sampling.top_p,
                self.sampling.top_k,
                self.sampling.min_p,
            ),
            "serving": list(self.serving_identity(depth)),
            "tasks": list(self.tasks),
            "sampling": [
                self.sampling.temperature,
                self.sampling.top_p,
                self.sampling.top_k,
                self.sampling.min_p,
                *self.sampling.seeds,
            ],
            "live": {
                "turns": LIVE_TURNS,
                "seconds": LIVE_SECONDS,
                "cache_followups": True,
            }
            if self.tier in LIVE_TIERS
            else None,
            **({"shortlist": shortlist.sha256} if shortlist is not None else {}),
            **({"runtime_env": dict(self.runtime_env)} if self.runtime_env is not None else {}),
        }

    def reference_protocol(self) -> Record:
        protocol = self.arm_protocol("target")
        if self.depths:
            protocol["arm_depths"] = {name: value for name, value in self.depths}
        if self.speculation:
            protocol["arm_speculation"] = {name: value for name, value in self.speculation}
        if self.shortlists:
            protocol["arm_shortlists"] = {name: value.sha256 for name, value in self.shortlists}
        return protocol

    def result_metadata(self) -> Record:
        return {
            "protocol": self.reference_protocol(),
            **(
                {"target_profile": self.target_profile, "target_sha256": self.target.sha256}
                if self.target_profile is not None
                else {}
            ),
            **({"runtime_env": dict(self.runtime_env)} if self.runtime_env is not None else {}),
            "paired_control": self.paired_control,
            "arm_depths": self.arm_depths(),
            "diagnostic": self.diagnostic,
            "sampled": self.sampling.temperature > 0,
            "distribution_qualified": self.sampling.qualification is not None,
            **(
                {"qualification_sha256": self.sampling.qualification.sha256}
                if self.sampling.qualification is not None
                else {}
            ),
            "temperature": self.sampling.temperature,
            "seeds": list(self.sampling.seeds),
            "role": self.role,
            "tier": self.tier,
        }

    def verify(self) -> None:
        for ref in (
            self.source,
            self.binary,
            self.target,
            self.workload,
            *self.libraries,
            *(arm.drafter for arm in self.arms if arm.drafter is not None),
            *(shortlist for _, shortlist in self.shortlists),
        ):
            ref.verify()
        if any(
            arm.drafter is not None
            and arm.drafter.sha256 == self.target.sha256
            and self.speculation_of(arm.name) != "draft-mtp"
            for arm in self.arms
        ):
            raise ValueError("target and external drafter files must be distinct")
        if not self.libraries:
            raise ValueError("explicit native library identities required")
        built = read_json(self.source.path)
        if built.get("verification_trace", False) != self.diagnostic:
            raise ValueError(
                "instrumented runtime must be explicitly diagnostic; primary timings require the clean runtime"
            )
        produced = [
            FilePin.parse(value, self.source.path.parent) for value in sequence(built["artifacts"])
        ]
        if not any(
            ref.sha256 == self.binary.sha256
            and ref.size == self.binary.size
            and ref.path.name == "llama-server"
            for ref in produced
        ) or {ref.sha256 for ref in produced if ".so" in ref.path.name} != {
            ref.sha256 for ref in self.libraries
        }:
            raise ValueError("comparison server/libraries do not match the authenticated build")
        if self.sampling.qualification is not None:
            self.sampling.qualification.verify()
            qualification = read_json(self.sampling.qualification.path)
            if (
                qualification.get("target_sha256") != self.target.sha256
                or qualification.get("runtime_source_sha256") != self.source.sha256
            ):
                raise ValueError("sampled verifier qualification does not bind this target/runtime")
            spec_path = self.sampling.qualification.path.with_name("specification.json")
            if self.sampling.qualification.path.name == "result.json" and spec_path.is_file():
                sampler_spec = read_json(spec_path)
                spec_device = string(sampler_spec.get("device", "cuda"))
                if spec_device != "cuda":
                    raise ValueError("sampled verifier qualification requires cuda device")
                validate_sampler_result(qualification, spec_device, integer(sampler_spec["trials"]))
            else:
                validate_sampler_result(qualification, "cuda")
            if self.target_profile is not None or "library_sha256" in qualification:
                libraries = {ref.path.name: ref.sha256 for ref in self.libraries}
                required = {
                    name
                    for name in libraries
                    if name.startswith(("libggml", "libllama-common.", "libllama.so"))
                }
                observed = record(qualification.get("library_sha256", {}))
                if (
                    not observed
                    or not required <= observed.keys()
                    or any(libraries.get(name) != digest for name, digest in observed.items())
                ):
                    raise ValueError(
                        "sampled verifier libraries differ from the comparison runtime"
                    )

        if self.target.sha256 == isolation.TARGET:
            isolation.Clearance().require("workloads", self.workload.sha256)


def code_digest(root: Path | None = None) -> str:
    base = project_root() if root is None else root.resolve()
    hashes: dict[str, str] = {}
    candidates = sorted((base / "bitdraft").rglob("*.py"))
    if (base / "native").is_dir():
        candidates.extend(sorted((base / "native").rglob("*")))
    for name in ("pyproject.toml", "uv.lock"):
        candidate = base / name
        if candidate.is_file():
            candidates.append(candidate)
    for path in candidates:
        if path.is_file() and not path.is_symlink():
            hashes[path.relative_to(base).as_posix()] = sha256_file(path)
    return json_sha256(hashes)


def execution_blocks(
    spec: Comparison,
) -> list[tuple[int, int, tuple[Record, ...], tuple[Arm, ...], int]]:
    count = spec.block_count()
    ordered = tuple(sorted(spec.tasks, key=selection_order)) if count > 1 else spec.tasks
    blocks: list[tuple[int, int, tuple[Record, ...], tuple[Arm, ...], int]] = []
    for rep in range(spec.repeats):
        for group in range(count):
            shift = (rep + group) % len(spec.arms)
            arms = spec.arms[shift:] + spec.arms[:shift]
            blocks.extend(
                (rep, group, ordered[group::count], arms, seed) for seed in spec.sampling.seeds
            )
    return blocks


def cell_name(spec: Comparison, rep: int, group: int, seed: int, arm: Arm) -> str:
    sampled = f"{seed}-" if spec.sampling.temperature else ""
    return f"{rep}-{group}-{sampled}{arm.name}"


def command_identity(spec: Comparison, arm: Arm, port: int, consistent: int = 32) -> Record:
    shortlist = spec.shortlist_of(arm.name)
    env = spec.env_dict()
    return {
        "argv": spec.server_args(arm, port),
        "binary": spec.binary.to_record(),
        "target": spec.target.to_record(),
        "drafter": arm.drafter.to_record() if arm.drafter is not None else None,
        "decode_consistent": str(consistent),
        **({"shortlist": shortlist.to_record()} if shortlist is not None else {}),
        **({"runtime_env": env} if env is not None else {}),
    }


def launch_receipt(spec: Comparison, arm: Arm, folder: Path, port: int) -> Record:
    command = read_json(folder / "command.json")
    if not 0 < port < 65536 or compact_json(command) != compact_json(
        command_identity(spec, arm, port)
    ):
        raise ValueError("native launch differs from comparison")
    receipt: Record = {
        "arm": arm.name,
        "cell": folder.name,
        "port": port,
        "model_sha256": (arm.drafter or spec.target).sha256,
        "command_sha256": json_sha256(command),
    }
    if spec.runtime_env is not None:
        receipt["observed_runtime_env"] = read_json(folder / "runtime-env.json")
    return receipt


def measurement_receipt(position: int, index: int, query: Record, response: Record) -> Record:
    return {
        "launch": position,
        "request_index": index,
        "request_sha256": json_sha256(query),
        "response_sha256": json_sha256(response),
    }


def save_inputs(spec_path: Path, spec: Comparison, output_dir: Path) -> Record:
    saved = output_dir / "specification.json"
    atomic_write_bytes(saved, spec_path.read_bytes())
    atomic_write_bytes(output_dir / "workload.json", spec.workload.path.read_bytes())
    digest = sha256_file(saved)
    if (
        Comparison.load(spec_path) != spec
        or sha256_file(spec_path) != digest
        or sha256_file(output_dir / "workload.json") != spec.workload.sha256
    ):
        raise ValueError("comparison inputs changed before launch")
    return {
        "specification_sha256": digest,
        "workload_sha256": spec.workload.sha256,
        "gpu_sha256": sha256_file(output_dir / "gpu.txt"),
    }


def prompt_tokens(port: int, task: Record, cap: int, context: int) -> list[int]:
    rendered = request(
        port,
        "apply-template",
        {
            "messages": task["messages"],
            "tools": task.get("tools", []),
            **(
                {"chat_template_kwargs": {"enable_thinking": task["thinking"]}}
                if "thinking" in task
                else {}
            ),
        },
    )
    identifiers = [
        integer(tok)
        for tok in sequence(
            request(
                port,
                "tokenize",
                {
                    "content": string(rendered["prompt"]),
                    "add_special": True,
                    "parse_special": True,
                },
            )["tokens"]
        )
    ]
    if not identifiers or min(identifiers) < 0:
        raise ValueError("invalid native prompt tokens")
    ancestry = record(task.get("ancestry", {}))
    if (
        "token_sha256" in ancestry
        and json_sha256({"tokens": identifiers}) != ancestry["token_sha256"]
    ):
        raise ValueError("native serving template/tokenizer differs from the frozen workload")
    if len(identifiers) + cap > context:
        raise ValueError("task exceeds context; preserve workload and revise explicitly")
    return identifiers


def scientific_scope(sampling: Sampling) -> str:
    if not sampling.temperature:
        return "matched request panel only; live workflow and harness claims require their panels"
    if sampling.qualification is None:
        return "unqualified sampled pilot; no distribution or throughput claim"
    return "sampled throughput with qualified target distribution; fixed seeds do not require equal paths or establish response-quality equivalence"


def parse_cuda_witness(log_text: str) -> dict[str, int] | None:
    witness: dict[str, int] | None = None
    for line in log_text.splitlines():
        if "BITDRAFT_CUDA_WITNESS " not in line:
            continue
        parsed: dict[str, int] = {}
        for item in line.split("BITDRAFT_CUDA_WITNESS ", 1)[1].split():
            if "=" not in item:
                continue
            key, value = item.split("=", 1)
            parsed[key] = int(value)
        if parsed:
            witness = parsed
    return witness


def verify_cuda_witness(
    spec: Comparison, log_text: str, *, speculative: bool
) -> dict[str, int] | None:
    witness = parse_cuda_witness(log_text)
    if spec.runtime_env is None:
        return witness
    if witness is None:
        if spec.uses_exact_b1_greedy() and spec.target_profile is not None:
            raise ValueError(f"{EXACT_B1_GREEDY_PROFILE} missing BITDRAFT_CUDA_WITNESS in log")
        return None
    if spec.uses_exact_b1_greedy():
        if (
            witness.get("wide_nvfp4", 0) != 0
            or witness.get("wide_q6k", 0) != 0
            or witness.get("fa_wide4", 0) != 0
        ):
            raise ValueError(
                f"{EXACT_B1_GREEDY_PROFILE} observed forbidden wide CUDA kernel witness"
            )
        if witness.get("q8_hits", 0) <= 0:
            raise ValueError(f"{EXACT_B1_GREEDY_PROFILE} expected positive q8_hits CUDA witness")
        if speculative and witness.get("gdn_direct", 0) <= 0:
            raise ValueError(f"{EXACT_B1_GREEDY_PROFILE} expected positive gdn_direct CUDA witness")
        if not speculative and witness.get("gdn_direct", 0) != 0:
            raise ValueError(f"{EXACT_B1_GREEDY_PROFILE} unexpected target-only gdn_direct witness")
    elif dict(spec.runtime_env) == qualified_runtime_env(1, speculative=True):
        if any(
            witness.get(key, 0) != 0
            for key in ("q8_hits", "gdn_direct", "wide_nvfp4", "wide_q6k", "fa_wide4")
        ):
            raise ValueError("qualified B1 runtime observed unexpected optimization witness")
    return witness


@contextmanager
def arm_session(spec: Comparison, arm: Arm, cell_dir: Path, consistent: int = 32) -> Iterator[int]:
    if spec.uses_exact_b1_greedy() and consistent != 32:
        raise ValueError(
            f"{EXACT_B1_GREEDY_PROFILE} requires exact decode consistency (consistent=32)"
        )
    port = port_number()
    cell_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(
        cell_dir / "command.json", compact_json(command_identity(spec, arm, port, consistent))
    )
    argv = spec.server_args(arm, port)
    env = spec.env_dict()
    strict_runtime = spec.target_profile is not None or spec.runtime_env is not None
    with launch_server(
        argv,
        spec.binary.path.parent,
        cell_dir / "server.log",
        port,
        device="cuda",
        consistent=consistent,
        extra_env=env,
    ) as active_port:
        if strict_runtime:
            loaded = mapped_files((cell_dir / "library-maps.txt").read_bytes())
            if any(ref.path not in loaded for ref in spec.libraries):
                raise ValueError("native server did not map the pinned runtime libraries")
        if env is not None:
            owner = read_json(cell_dir / "server-owner.json")
            observed = process_runtime_env(integer(owner["pid"]))
            expected = {
                **env,
                **({"GGML_CUDA_DECODE_CONSISTENT": str(consistent)} if consistent >= 0 else {}),
            }
            if observed != expected:
                raise ValueError("native server runtime environment differs from runtime_env")
            atomic_write_bytes(cell_dir / "runtime-env.json", compact_json(observed))
        yield active_port
    if strict_runtime:
        release = read_json(cell_dir / "release.json")
        if release != {"returncode": 0, "reaped": True}:
            raise ValueError("native server did not shut down cleanly")


def run_comparison(spec_path: Path, output_dir: Path) -> Record:
    spec = Comparison.load(spec_path)
    spec.verify()
    if output_dir.exists():
        raise ValueError("comparison output must be new; preserve prior attempts")
    return _run_leased(spec_path, output_dir, spec)


def _run_leased(spec_path: Path, output_dir: Path, spec: Comparison) -> Record:
    began_panel = now()
    isolation_digest: str | None = None
    if spec.target.sha256 == isolation.TARGET:
        clearance = isolation.Clearance()
        clearance.require("workloads", spec.workload.sha256)
        isolation_digest = clearance.digest
    output_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_bytes(output_dir / "gpu.txt", cuda_identity().encode("utf-8"))
    code_identity = code_digest()
    inputs = save_inputs(spec_path, spec, output_dir)
    write_json(output_dir / "owner.json", process_owner(os.getpid()))
    launches: list[Record] = []
    rows: list[Record] = []
    arm_elapsed = {arm.name: 0.0 for arm in spec.arms}
    references: dict[str, Record] = {}
    prompts: dict[str, str] = {}
    measurements: dict[Path, list[Record]] = {}
    pending: dict[str, list[tuple[Record, Record | None]]] = {}
    try:
        for rep, group, selected, arms, seed in execution_blocks(spec):
            for arm in arms:
                cell_dir = output_dir / cell_name(spec, rep, group, seed, arm)
                start = len(rows)
                position = len(launches)
                responses: list[Record] = []
                began_arm = now()
                with arm_session(spec, arm, cell_dir) as port:
                    launches.append(launch_receipt(spec, arm, cell_dir, port))
                    tasks = [selected[i % len(selected)] for i in range(spec.warmups)] + list(
                        selected
                    )
                    for index, task in enumerate(tasks):
                        cap = integer(task["output_cap"])
                        identifiers = prompt_tokens(port, task, cap, spec.context)
                        key = string(task["id"])
                        digest = json_sha256(identifiers)
                        if prompts.setdefault(key, digest) != digest:
                            raise ValueError("tokenized prompt changed between requests: " + key)
                        query = completion_payload(
                            identifiers,
                            cap,
                            seed,
                            spec.sampling.temperature,
                            spec.sampling.top_p,
                            spec.sampling.top_k,
                            spec.sampling.min_p,
                        )
                        atomic_write_bytes(cell_dir / f"{index}-request.json", compact_json(query))
                        began = now()
                        response = request(port, "completion", query, timeout=900.0)
                        elapsed = now() - began
                        atomic_write_bytes(
                            cell_dir / f"{index}-response.json", compact_json(response)
                        )
                        metrics = verify_completion(
                            response,
                            query,
                            arm.drafter is not None,
                            spec.speculation_of(arm.name),
                        )
                        responses.append(response)
                        current = signature(response)
                        if arm.name == "target" and not spec.sampling.temperature:
                            if key in references and references[key] != current:
                                raise ValueError("target-only generation is not repeatable")
                            references[key] = current
                            for observed, prior_row in pending.pop(key, []):
                                if observed != current:
                                    raise ValueError(
                                        "greedy output/stopping mismatch before target reference: "
                                        + key
                                    )
                                if prior_row is not None:
                                    prior_row["correct"] = True
                        correct = (
                            True
                            if spec.sampling.temperature
                            else references[key] == current
                            if key in references
                            else None
                        )
                        row: Record | None = None
                        if index >= spec.warmups:
                            row = {
                                **measurement_receipt(position, index, query, response),
                                "rep": rep,
                                "seed": seed,
                                "order_group": group,
                                "arm": arm.name,
                                "task": key,
                                "group": task["group"],
                                "category": task["category"],
                                "scenario": task_scenario(
                                    task, sampled=spec.sampling.temperature > 0
                                ),
                                **{
                                    field: task[field]
                                    for field in ("project", "style")
                                    if field in task
                                },
                                "input_tokens": len(identifiers),
                                "length_band": reported_band(len(identifiers)),
                                "harness": task.get("harness", "default"),
                                "stop_type": response["stop_type"],
                                "cap_hit": response["stop_type"] == "limit",
                                "tokens": len(sequence(response["tokens"])),
                                "wall_seconds": elapsed,
                                "correct": correct,
                                "native": metrics,
                                **server_seconds([response]),
                            }
                            rows.append(row)
                            atomic_write_bytes(
                                output_dir / "progress.json", compact_json({"rows": rows})
                            )
                        if correct is None:
                            pending.setdefault(key, []).append((current, row))
                        if correct is False:
                            raise ValueError(
                                "greedy token/text/stopping mismatch: " + arm.name + "/" + key
                            )
                measurements[cell_dir] = rows[start:]
                arm_elapsed[arm.name] += now() - began_arm
                log_text = (cell_dir / "server.log").read_text(encoding="utf-8", errors="replace")
                if spec.runtime_env is not None:
                    witness = verify_cuda_witness(
                        spec, log_text, speculative=arm.drafter is not None
                    )
                    if witness is not None:
                        launches[-1]["cuda_witness"] = witness
                if arm.drafter is not None:
                    verified = reconcile(log_text, responses, spec.warmups)
                    for measurement, count in zip(measurements[cell_dir], verified, strict=True):
                        measurement["verification_rounds"] = count
        if pending:
            raise ValueError("unverified requests remain without a target-only reference")
        for folder, measured in measurements.items():
            atomic_write_bytes(
                folder / "measurements.json", compact_json({"rows_sha256": json_sha256(measured)})
            )
        if code_digest() != code_identity:
            raise ValueError(
                "executed source changed during comparison; preserve and rerun affected evidence"
            )
        names = [arm.name for arm in spec.arms]
        depths = spec.arm_depths()
        aggregate = relative_speed(
            {
                name: {
                    **totals([row for row in rows if row["arm"] == name]),
                    "depth": depths[name],
                }
                for name in names
            },
            paired_control=spec.paired_control,
        )
        resident_gpu_mib: Record = {
            arm.name: max(
                parse_resident_memory(
                    (output_dir / string(launch["cell"]) / "resident-memory.txt").read_text(
                        encoding="utf-8"
                    )
                )
                for launch in launches
                if launch["arm"] == arm.name
            )
            for arm in spec.arms
        }
        arm_bytes = {
            arm.name: arm.drafter.size if arm.drafter is not None else 0 for arm in spec.arms
        }
        paired_target: Record = {
            arm.name: paired(rows, arm.name, "target") for arm in spec.arms if arm.name != "target"
        }
        result: Record = {
            "status": "complete",
            **spec.result_metadata(),
            **inputs,
            "launches": launches,
            "rows": rows,
            "elapsed_seconds": now() - began_panel,
            "arm_elapsed_seconds": arm_elapsed,
            "summary": aggregate,
            "resident_gpu_mib": resident_gpu_mib,
            "memory_scope": "device-wide resident memory after model load; includes target, KV, drafter and desktop; not peak inference allocation",
            "by_scenario": by_scenario(
                rows,
                spec.tasks,
                sampled=spec.sampling.temperature > 0,
                arm_bytes=arm_bytes,
                resident_gpu_mib=resident_gpu_mib,
                paired_control=spec.paired_control,
            ),
            "by_category": partitions(
                rows,
                "category",
                lambda values: {
                    name: totals([row for row in values if row["arm"] == name]) for name in names
                },
            ),
            "by_length": partitions(
                rows,
                "length_band",
                lambda values: {
                    name: totals([row for row in values if row["arm"] == name]) for name in names
                },
            ),
            "paired_against_target": paired_target,
            "paired_against_baseline": {}
            if spec.sampling.temperature
            else against_baseline(rows, spec.paired_control),
            "code_sha256": code_identity,
            **({"isolation_sha256": isolation_digest} if isolation_digest is not None else {}),
            "scientific": scientific_scope(spec.sampling),
        }
        spec.verify()
        if isolation_digest is not None and isolation.Clearance().digest != isolation_digest:
            raise ValueError("active 1.3 isolation clearance changed during comparison")
        atomic_write_bytes(output_dir / "result.json", compact_json(result))
        return result
    except BaseException as error:
        atomic_write_bytes(
            output_dir / "failure.json",
            compact_json(
                {"status": "failed", "error": str(error), "completed_requests": len(rows)}
            ),
        )
        raise
