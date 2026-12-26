from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from benchmarks.coverage import FULL, SHORT, length_band
from benchmarks.runtime_policy import (
    DEFAULT_SPECULATION,
    LIVE_SECONDS,
    LIVE_TIERS,
    LIVE_TURNS,
    SPECULATION_TYPES,
    arguments,
    payload,
)
from benchmarks.sandbox import TOOLS
from bitdraft.contracts import Record, integer, number, record, sequence, string
from bitdraft.data import Artifact
from bitdraft.records import artifact, read, reference


@dataclass(frozen=True)
class Arm:
    name: str
    drafter: Artifact | None


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    seeds: tuple[int, ...] = (8101,)
    qualification: Artifact | None = None


@dataclass(frozen=True)
class Comparison:
    source: Artifact
    binary: Artifact
    libraries: tuple[Artifact, ...]
    target: Artifact
    arms: tuple[Arm, ...]
    workload: Artifact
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
    references: tuple[tuple[str, Artifact], ...] = ()
    depths: tuple[tuple[str, int], ...] = ()
    speculation: tuple[tuple[str, str], ...] = ()
    shortlists: tuple[tuple[str, Artifact], ...] = ()
    paired_control: str | None = None

    @classmethod
    def load(cls, path: Path) -> "Comparison":
        raw = read(path)
        if (
            set(raw)
            - {
                "exclusions",
                "diagnostic",
                "sampling",
                "references",
                "calibration",
                "depths",
                "speculation",
                "shortlists",
                "paired_control",
            }
            != {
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
            or raw["schema"] != "native-comparison-v1"
        ):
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
                artifact(settings["qualification"], root)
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
            exclusion = artifact(raw["exclusions"], root)
            exclusion.verify()
            protected.update(
                string(value) for value in sequence(read(exclusion.path)["identities"])
            )
        arms = []
        for value in sequence(raw["arms"]):
            row = record(value)
            if set(row) != {"name", "drafter"}:
                raise ValueError("unsupported comparison arm")
            name = string(row["name"])
            if not name.replace("-", "").replace("_", "").isalnum():
                raise ValueError("unsafe arm identifier")
            arms.append(
                Arm(name, artifact(row["drafter"], root) if row["drafter"] is not None else None)
            )
        references = tuple(
            (name, artifact(value, root))
            for name, value in record(raw.get("references", {})).items()
        )
        arm_names = [a.name for a in arms] + [name for name, _ in references]
        calibration = raw.get("calibration")
        if calibration is not None and (
            calibration != "target-only"
            or raw["tier"] != "pilot"
            or raw["role"] != "dev"
            or arms != [Arm("target", None)]
            or references
        ):
            raise ValueError("calibration requires an explicit target-only DEV pilot")
        if (
            len(set(arm_names)) != len(arm_names)
            or not arms
            or (len(arm_names) < 2 and calibration is None)
        ):
            raise ValueError("unique target and speculative arms required")
        if references and (
            "target" not in dict(references) or any(a.drafter is None for a in arms)
        ):
            raise ValueError("cached execution requires a saved target and speculative-only arms")
        if not references and (
            sum(a.drafter is None for a in arms) != 1 or arms[0] != Arm("target", None)
        ):
            raise ValueError("first arm must be target-only, named target")
        workload = artifact(raw["workload"], root)
        workload.verify()
        panel = read(workload.path)
        if set(panel) != {"schema", "tasks"} or panel["schema"] != 1:
            raise ValueError("unsupported workload schema")
        tasks = tuple(record(v) for v in sequence(panel["tasks"]))
        role, tier = string(raw["role"]), string(raw["tier"])
        if role == "train" and (tier != "screen" or references or calibration is not None):
            raise ValueError("TRAIN prompts run only as a fresh screen-shaped comparison")
        if role not in {"dev", "confirmation", "train"} or tier not in {
            "pilot",
            "short",
            "full",
            "harness",
            "live",
            "sampled",
            "screen",
            "screen-v2",
            "comparison",
            "prefix",
            "agentic-slice",
            "agentic-suite",
            "agentic-confirmation",
            "thinking-slice",
            "thinking-suite",
            "sampled-slice",
            "sampled-suite",
            "gate",
        }:
            raise ValueError("explicit workload role/tier required")
        if tier == "gate" and (role != "confirmation" or references or calibration is not None):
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
        if sampling.temperature > 0 and tier not in {
            "pilot",
            "sampled",
            "sampled-slice",
            "sampled-suite",
            "gate",
        }:
            raise ValueError("sampled requests require an explicit sampled tier or pilot")
        if tier in {"sampled", "sampled-slice", "sampled-suite"} and (
            sampling.temperature <= 0
            or len(sampling.seeds) != (2 if tier == "sampled-slice" else 3)
            or sampling.qualification is None
        ):
            raise ValueError(
                "sampled cohorts require their fixed seed count and native verifier qualification"
            )
        if tier in {"sampled-slice", "sampled-suite"} and not routine_sampled(sampling):
            raise ValueError(
                "routine sampled cohorts require temperature 0.7, top-p 0.9 and no top-k/min-p filter"
            )
        expected = {
            "short": 120,
            "full": 600,
            "harness": 90,
            "live": 12 if role == "dev" else 24,
            "sampled": 120,
            "screen": 60,
            "screen-v2": 60,
            "comparison": 120,
            "prefix": 18,
            "agentic-slice": 12,
            "agentic-suite": 60,
            "agentic-confirmation": 15,
            "thinking-slice": 12,
            "thinking-suite": 40,
            "sampled-slice": 12,
            "sampled-suite": 40,
        }
        if not tasks or len(tasks) > 600 or (tier in expected and len(tasks) != expected[tier]):
            raise ValueError("workload count differs from declared tier")
        if tier.startswith("agentic-") and role != (
            "confirmation" if tier == "agentic-confirmation" else "dev"
        ):
            raise ValueError("agentic tier and role disagree")
        seen: set[str] = set()
        for task in tasks:
            if set(task) - {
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
            } != {
                "id",
                "group",
                "role",
                "category",
                "messages",
                "output_cap",
            }:
                raise ValueError("unsupported workload task fields")
            if task.get("harness") == "json-tools" and (
                role != "dev" or tier != "pilot" or "fixture" not in task
            ):
                raise ValueError("JSON tool calls require a live DEV pilot fixture")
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
            if names & protected:
                raise ValueError("protected heldout identity in evaluation workload")
            string(task["group"])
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
        require_cohort(tier, tasks)
        require_agentic(tier, tasks)
        context, depth = integer(raw["context"]), integer(raw["depth"])
        if (
            not 1 <= repeats <= 20
            or not 0 <= warmups <= 20
            or not 16 <= context <= 65536
            or not 1 <= depth <= 15
        ):
            raise ValueError("comparison execution bounds invalid")
        if (references and repeats != 1) or (
            tier in SCREENS and (repeats != 1 or sampling.temperature)
        ):
            raise ValueError("lean/cached panels require one greedy pass")
        drafting = {a.name for a in arms if a.drafter is not None} | {
            name for name, _ in references if name != "target"
        }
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
                (name, artifact(value, root))
                for name, value in record(raw.get("shortlists", {})).items()
            )
        )
        measured = {a.name for a in arms if a.drafter is not None}
        if any(
            name not in measured
            or dict(speculation).get(name, DEFAULT_SPECULATION) != DEFAULT_SPECULATION
            for name, _ in shortlists
        ):
            raise ValueError("a per-arm shortlist requires a measured draft-dflash arm")
        control = string(raw["paired_control"]) if "paired_control" in raw else None
        if control is not None and (
            control not in measured
            or len(measured) < 2
            or references
            or sampling.temperature
            or tier in LIVE_TIERS
        ):
            raise ValueError(
                "paired_control requires fresh greedy comparisons with two measured drafters"
            )
        return cls(
            artifact(raw["source"], root),
            artifact(raw["binary"], root),
            tuple(artifact(v, root) for v in sequence(raw["libraries"])),
            artifact(raw["target"], root),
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
            references,
            depths,
            speculation,
            shortlists,
            control,
        )

    def depth_of(self, name: str) -> int:
        return dict(self.depths).get(name, self.depth)

    def speculation_of(self, name: str) -> str:
        return dict(self.speculation).get(name, DEFAULT_SPECULATION)

    def shortlist_of(self, name: str) -> Artifact | None:
        return dict(self.shortlists).get(name)

    def shortlist_path(self, name: str) -> Path | None:
        shortlist = self.shortlist_of(name)
        return shortlist.path if shortlist is not None else None

    def arm_depths(self) -> Record:
        return {
            **{
                arm.name: self.depth_of(arm.name) if arm.drafter is not None else None
                for arm in self.arms
            },
            **{
                name: self.depth_of(name) if name != "target" else None
                for name, _ in self.references
            },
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
        if not self.libraries:
            raise ValueError("explicit native library identities required")
        built = read(self.source.path)
        if built.get("verification_trace", False) != self.diagnostic:
            raise ValueError(
                "instrumented runtime must be explicitly diagnostic; primary timings require the clean runtime"
            )
        produced = [
            artifact(value, self.source.path.parent) for value in sequence(built["artifacts"])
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
            qualification = read(self.sampling.qualification.path)
            if (
                qualification.get("status") != "passed"
                or qualification.get("eos_stopped") is not True
                or qualification.get("target_sha256") != self.target.sha256
                or qualification.get("runtime_source_sha256") != self.source.sha256
                or {string(v) for v in sequence(qualification.get("functions_tested", []))}
                != {"sample-and-match", "rejection"}
            ):
                raise ValueError("sampled verifier qualification does not bind this target/runtime")
        if self.references:
            self.cached()

    def result_metadata(self) -> Record:
        return {
            "protocol": self.reference_protocol(),
            "paired_control": self.paired_control,
            "arm_depths": self.arm_depths(),
            "diagnostic": self.diagnostic,
            "sampled": self.sampling.temperature > 0,
            "distribution_qualified": self.sampling.qualification is not None,
            "temperature": self.sampling.temperature,
            "seeds": list(self.sampling.seeds),
            "role": self.role,
            "tier": self.tier,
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

    def arm_protocol(self, name: str) -> Record:
        depth = self.depth_of(name)
        return {
            "policy": "native-sampled-request-v3"
            if self.sampling.temperature
            else "native-greedy-request-v3"
            if self.tier not in LIVE_TIERS
            else "native-live-v3",
            "target_arguments": arguments(
                Path("server"), Path("target"), None, self.context, depth, 0
            ),
            "draft_arguments": arguments(
                Path("server"),
                Path("target"),
                Path("drafter"),
                self.context,
                depth,
                0,
                speculation=self.speculation_of(name),
                shortlist=Path("shortlist") if self.shortlist_of(name) is not None else None,
            ),
            "request": payload(
                [],
                0,
                self.sampling.temperature,
                self.sampling.top_p,
                self.sampling.top_k,
                self.sampling.min_p,
                8101,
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
                "tools": TOOLS,
                "cache_followups": True,
                **(
                    {
                        "stop_repeated_assistant": "exact-consecutive-content-v1",
                        "loop_accounting": "exclude-detection-call-from-primary; retain-raw-wall",
                        "workspace_state": "all-regular-files-sha256-v1",
                    }
                    if self.tier.startswith("agentic-")
                    else {}
                ),
            }
            if self.tier in LIVE_TIERS
            else None,
            **(
                {"shortlist": shortlist.sha256}
                if (shortlist := self.shortlist_of(name)) is not None
                else {}
            ),
        }

    def cached(self) -> dict[str, Record]:
        found: dict[str, Record] = {}
        for name, ref in self.references:
            ref.verify()
            value = read(ref.path, 16 * 1024 * 1024)
            if (
                value.get("schema") != "benchmark-reference-v1"
                or value.get("protocol") != self.arm_protocol(name)
                or value.get("status") != "complete"
            ):
                raise ValueError(
                    "reference protocol/target/workload differs or is incomplete: " + name
                )
            for key in ("result", "specification"):
                source = artifact(value[key], ref.path.parent)
                source.verify()
            result_source = artifact(value["result"], ref.path.parent)
            result = read(result_source.path, 64 * 1024 * 1024)
            source_spec = Comparison.load(artifact(value["specification"], ref.path.parent).path)
            source_protocol = source_spec.arm_protocol(string(value["source_arm"]))
            desired_protocol = self.arm_protocol(name)
            original_tasks = {string(task["id"]): task for task in source_spec.tasks}
            source_arm = next(
                (arm for arm in source_spec.arms if arm.name == value["source_arm"]), None
            )
            recorded_model = (
                artifact(value["drafter"], ref.path.parent)
                if value["drafter"] is not None
                else None
            )
            if (
                not protocol_covers(source_protocol, desired_protocol)
                or source_arm is None
                or (source_arm.drafter.sha256 if source_arm.drafter else None)
                != (recorded_model.sha256 if recorded_model else None)
                or any(original_tasks.get(string(task["id"])) != task for task in self.tasks)
                or source_spec.diagnostic
            ):
                raise ValueError("reference model/workload identity differs from its source")
            wanted = {task["id"] for task in self.tasks}
            recorded = [
                row
                for row in sequence(result["rows"])
                if record(row)["arm"] == value["source_arm"]
                and record(row)["rep"] == value["source_repeat"]
                and record(row)["task"] in wanted
                and record(row).get("seed", 8101) in self.sampling.seeds
            ]
            if (
                result.get("status") != "complete"
                or recorded != value["rows"]
                or (result_source.path.parent / "gpu.txt").read_text() != value["gpu"]
            ):
                raise ValueError("reference facts differ from their source execution")
            for receipt in sequence(value["raw"]):
                artifact(receipt, ref.path.parent).verify()
            rows = [record(row) for row in sequence(value["rows"])]
            if (
                len(rows) != len(self.tasks) * len(self.sampling.seeds)
                or {row["task"] for row in rows} != {task["id"] for task in self.tasks}
                or any(row.get("correct") is not True for row in rows)
                or set(record(value["signatures"]))
                != {
                    string(task["id"]) + ("/" + str(seed) if self.sampling.temperature else "")
                    for task in self.tasks
                    for seed in self.sampling.seeds
                }
            ):
                raise ValueError(
                    "reference must contain one complete verified observation per task"
                )
            drafter = value["drafter"]
            if (name == "target") != (drafter is None):
                raise ValueError(
                    "target reference must be target-only; competitors require drafters"
                )
            if drafter is not None:
                artifact(drafter, ref.path.parent)
            for row in rows:
                counts = record(row["native"])
                if (
                    not 0 <= integer(counts["accepted"]) <= integer(counts["proposed"])
                    or number(row["wall_seconds"]) <= 0
                ):
                    raise ValueError("invalid reference counters or timing")
            found[name] = {
                **value,
                "reference": reference(ref),
                "rows": [{**row, "arm": name, "rep": 0} for row in rows],
            }
        if found and ("target" not in found or "baseline" not in found):
            raise ValueError(
                "cached evaluation requires established target and baseline references"
            )
        if (
            found
            and not self.sampling.temperature
            and any(
                value["signatures"] != found["target"]["signatures"] for value in found.values()
            )
        ):
            raise ValueError("cached competitors disagree with target output signatures")
        if len({string(value["gpu"]) for value in found.values()}) > 1:
            raise ValueError("cached references come from different hardware/driver conditions")
        return found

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
        return (
            min(len(self.arms), len(self.tasks))
            if self.tier in {"full", "harness", "comparison", "prefix"}
            else 1
        )


def task_scenario(task: Record, sampled: bool = False) -> str:
    if sampled:
        return "sampled"
    if task.get("thinking") is True:
        return "thinking-on"
    if "scenario" in task:
        return string(task["scenario"])
    return {
        "code": "coding-requests",
        "conversation": "chat-writing",
        "writing": "chat-writing",
        "reasoning": "reasoning",
        "documents": "long-documents",
        "structured": "structured-tools",
    }.get(string(task["category"]), "unclassified")


SCREENS = frozenset({"screen", "screen-v2"})
SCREEN_V2 = {
    "thinking-on": 14,
    "agentic-coding": 12,
    "chat-writing": 16,
    "reasoning": 6,
    "coding-requests": 6,
    "long-documents": 6,
}


def require_cohort(tier: str, tasks: tuple[Record, ...]) -> None:
    if tier == "screen-v2":
        observed = Counter(task_scenario(task) for task in tasks)
        if observed != SCREEN_V2:
            raise ValueError(
                "screen-v2 requires scenarios "
                + ", ".join(f"{name} {count}" for name, count in SCREEN_V2.items())
                + "; found "
                + ", ".join(f"{name} {count}" for name, count in sorted(observed.items()))
            )
        if len({string(task["group"]) for task in tasks}) != len(tasks):
            raise ValueError("screen-v2 requires one independent group per request")
        if any(
            task.get("output_cap") != (256 if task.get("thinking") is True else 128)
            for task in tasks
        ):
            raise ValueError("screen-v2 requires 256-token thinking caps and 128-token other caps")
        if any(
            (task.get("thinking") is True)
            != (task.get("scenario", task_scenario(task)) == "thinking-on")
            for task in tasks
        ):
            raise ValueError("screen-v2 requires thinking exactly in thinking-on requests")
    if tier in {"thinking-slice", "thinking-suite", "sampled-slice", "sampled-suite"}:
        count = 6 if tier.endswith("slice") else 20
        thinking = tier.startswith("thinking-")
        if (
            Counter(string(task["category"]) for task in tasks)
            != {"code": count, "reasoning": count}
            or len({string(task["group"]) for task in tasks}) != 2 * count
            or any(
                task.get("thinking", False) is not thinking or task["output_cap"] != 2048
                for task in tasks
            )
        ):
            raise ValueError(
                "scenario cohort requires balanced independent coding/reasoning requests, matching thinking policy and 2048-token caps"
            )
    if tier in {"short", "full", "sampled", "screen", "comparison"}:
        categories = ("code", "reasoning", "documents", "conversation", "structured", "writing")
        counts = (15, 10, 12, 10, 8, 5) if tier == "screen" else FULL if tier == "full" else SHORT
        bands = (
            (30, 18, 9, 3)
            if tier == "screen"
            else (300, 180, 90, 30)
            if tier == "full"
            else (60, 36, 18, 6)
        )
        observed = Counter(string(task["category"]) for task in tasks)
        lengths = Counter(
            length_band(integer(record(task["ancestry"])["input_tokens"])) for task in tasks
        )
        if (
            observed != dict(zip(categories, counts, strict=True))
            or lengths != dict(enumerate(bands))
            or len({string(task["group"]) for task in tasks}) != len(tasks)
        ):
            raise ValueError(
                "declared request cohort violates category, length or independent-group coverage"
            )
        if tier == "screen" and any(task.get("output_cap") != 128 for task in tasks):
            raise ValueError("training screen requires 128-token output caps")
    if tier in {"harness", "prefix"}:
        groups: dict[str, list[str]] = {}
        for task in tasks:
            groups.setdefault(string(task["group"]), []).append(string(task["harness"]))
        if len(groups) != (6 if tier == "prefix" else 30) or any(
            sorted(values) != ["coding", "minimal", "tools"] for values in groups.values()
        ):
            raise ValueError("harness requires declared groups with all three configurations")


def require_agentic(tier: str, tasks: tuple[Record, ...]) -> None:
    if not tier.startswith("agentic-"):
        return
    projects = Counter(string(task.get("project")) for task in tasks)
    expected = 2 if tier == "agentic-slice" else 10
    if tier != "agentic-confirmation" and (
        len(projects) != 6 or set(projects.values()) != {expected}
    ):
        raise ValueError("agentic DEV cohorts require balanced coverage of six projects")
    for task in tasks:
        if (
            task.get("scenario") != "agentic-coding"
            or task.get("style") not in {"minimal", "coding", "tools"}
            or task.get("group") != "project:" + string(task.get("project"))
            or "fixture" not in task
        ):
            raise ValueError("agentic tasks require project groups, scenario, style and fixture")
    if {task["style"] for task in tasks} != {"minimal", "coding", "tools"}:
        raise ValueError("agentic cohorts require all three instruction styles")
    if tier == "agentic-slice" and any(
        len({task["style"] for task in tasks if task["project"] == project}) != 2
        for project in projects
    ):
        raise ValueError("agentic slice requires two styles per project")


def protocol_covers(source: Record, desired: Record) -> bool:
    left, right = dict(source), dict(desired)
    left.pop("tasks")
    right.pop("tasks")
    source_sampling = sequence(left.pop("sampling"))
    desired_sampling = sequence(right.pop("sampling"))
    return (
        left == right
        and source_sampling[:4] == desired_sampling[:4]
        and set(desired_sampling[4:]) <= set(source_sampling[4:])
    )


def routine_sampled(sampling: Sampling) -> bool:
    return (sampling.temperature, sampling.top_p, sampling.top_k, sampling.min_p) == (
        0.7,
        0.9,
        0,
        0.0,
    )
