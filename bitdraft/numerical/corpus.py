import bisect
import math
import random
from array import array
from collections.abc import Sequence
from dataclasses import replace

from bitdraft.contracts import Record, integer, number, record, sequence, string
from bitdraft.data import (
    Artifact,
    CaptureRow,
    Dataset,
    Ledger,
    Prompt,
    Role,
    Supervision,
    capture_supervision,
    optional_topic,
    position_count,
    prior_use,
    supervision_positions,
)
from bitdraft.model import Geometry
from bitdraft.numerical.captures import (
    FUSED_SEMANTICS,
    TAP_SEMANTICS,
    TAPS,
    Capture,
    CaptureCache,
    CaptureSpec,
)
from bitdraft.records import artifact, identity, read, reference
from bitdraft.sampling import TaskSampler
from bitdraft.training import MAXIMUM_SLOTS, Blocks, Grouping, Shape


def reachable_positions(row: CaptureRow, widths: tuple[int, ...]) -> int:
    if row.label_lengths:
        widths = tuple(
            min(width, length) for width, length in zip(widths, row.label_lengths, strict=True)
        )
    return position_count(row.anchors, widths)


class Corpus:
    def __init__(
        self,
        manifest: Artifact | Dataset,
        seed: int,
        byte_budget: int,
        hidden: int = 2560,
        sampling: Artifact | None = None,
        grouping: Grouping = Grouping(),
        shape: Shape | None = None,
        blocks: Blocks = Blocks(),
        fused: bool = False,
        *,
        replay_view: bool = False,
        logical_windows: int | None = None,
    ) -> None:
        if type(byte_budget) is not int or byte_budget < 1 or type(seed) is not int or seed < 0:
            raise ValueError("positive memory budget and nonnegative seed required")
        self.shape: Shape = Geometry(hidden=hidden) if shape is None else shape
        if self.shape.hidden != hidden:
            raise ValueError("corpus feature width and model geometry differ")
        if logical_windows is not None and (
            type(logical_windows) is not int
            or not 1 <= logical_windows <= 128
            or blocks.fixed != 4
            or not fused
            or sampling is not None
        ):
            raise ValueError("logical windows require shuffled four-slot fused training")
        self.logical_windows = logical_windows
        self.grouping = grouping
        self.blocks = blocks
        if blocks.sizes[-1] > self.shape.slots:
            raise ValueError("block sizes exceed the model's slots")
        if blocks.fixed is None and sampling is not None:
            raise ValueError("random block sizes require plain shuffled groups")
        self.sampling = sampling
        self.task_sampler: TaskSampler | None = None
        self.fusion: str | None = None
        self.legacy_views: frozenset[str] = frozenset()
        if replay_view and (
            isinstance(manifest, Dataset) or not fused or blocks.fixed != 4 or sampling is not None
        ):
            raise ValueError("replay view requires direct fused four-slot shuffled training")
        if isinstance(manifest, Dataset):
            self.dataset = manifest.source.sha256
            if (manifest.fusion is not None) != fused:
                raise ValueError("declared fused input and dataset feature format differ")
            self.fusion = manifest.fusion
            Ledger(tuple(row.prompt for row in manifest.rows), manifest.protected).admit_training(
                len(manifest.rows)
            )
            self.target = manifest.target
            self.rows = manifest.rows
            self._index(seed, byte_budget, hidden, manifest.metadata_bytes)
            return
        manifest.verify()
        raw = read(manifest.path, min(byte_budget // 8, 64 * 1024 * 1024))
        if replay_view:
            if set(raw) != {"schema", "source"} or raw["schema"] != "fused-replay-min3-v1":
                raise ValueError("expected authenticated minimum-three replay view")
            self.legacy_views = frozenset({manifest.sha256})
            manifest = artifact(raw["source"], manifest.path.parent)
            manifest.verify()
            raw = read(manifest.path, min(byte_budget // 8, 64 * 1024 * 1024))
        self.dataset = manifest.sha256
        if fused:
            self.legacy_views |= frozenset(
                {identity({"schema": "fused-replay-min3-v1", "source": reference(manifest)})}
            )
            if (
                set(raw)
                != {
                    "schema",
                    "target_sha256",
                    "protected",
                    "expected_train",
                    "fusion",
                    "source",
                    "records",
                }
                or raw["schema"] != "fused-corpus-v1"
            ):
                raise ValueError("fused input requires a fused-corpus-v1 manifest")
            self.fusion = fusion_sha256(record(raw["fusion"]))
        elif set(raw) != {"schema", "target_sha256", "protected", "expected_train", "records"}:
            raise ValueError("unsupported corpus fields")
        elif type(raw["schema"]) is not int or raw["schema"] != 1:
            raise ValueError("supported corpus schema is 1; preserve originals on migration")
        self.target = string(raw["target_sha256"])
        if len(self.target) != 64 or any(c not in "0123456789abcdef" for c in self.target):
            raise ValueError("target identity required")
        rows: list[CaptureRow] = []
        prompts: list[Prompt] = []
        inputs: list[tuple[Prompt, Record]] = []
        metadata_bytes = manifest.size * 16
        retained_bytes = 0
        for value in sequence(raw["records"]):
            item = record(value)
            if set(item) - {"prior_use"} != {
                "id",
                "source",
                "group",
                "topic",
                "aliases",
                "role",
                "ancestry",
                "metadata",
                "files",
            }:
                raise ValueError("unsupported corpus row")
            role_text = string(item["role"])
            if replay_view and role_text != "train":
                raise ValueError("replay view requires TRAIN only")
            roles: dict[str, Role] = {
                "train": "train",
                "dev": "dev",
                "calibration": "calibration",
                "heldout": "heldout",
            }
            if role_text not in roles:
                raise ValueError("unknown data role")
            prompt = Prompt(
                string(item["id"]),
                string(item["source"]),
                string(item["group"]),
                optional_topic(item["topic"]),
                tuple(string(v) for v in sequence(item["aliases"])),
                roles[role_text],
                string(item["ancestry"]),
                prior_use(item.get("prior_use", "unknown")),
            )
            prompts.append(prompt)
            inputs.append((prompt, item))
        ledger = Ledger(
            tuple(prompts),
            frozenset({"heldout24", *(string(v) for v in sequence(raw["protected"]))}),
        )
        admitted = ledger.admit_training(integer(raw["expected_train"]))
        for prompt, item in inputs:
            if prompt.role != "train":
                continue
            root = manifest.path.parent
            spec = CaptureSpec(
                prompt.identity,
                artifact(item["metadata"], root),
                tuple(artifact(v, root) for v in sequence(item["files"])),
                replay_view,
            )
            metadata_bytes = max(metadata_bytes, spec.metadata.size * 32)
            if metadata_bytes >= byte_budget // 2:
                raise ValueError("corpus metadata exceeds memory budget")
            spec.metadata.verify()
            metadata = read(spec.metadata.path, min(byte_budget // 32, 16 * 1024 * 1024))
            if metadata.get("taps") != list(TAPS) or metadata.get("feature_semantics") != (
                TAP_SEMANTICS if self.fusion is None else FUSED_SEMANTICS
            ):
                raise ValueError("capture semantics mismatch")
            if metadata.get("fusion_sha256") != self.fusion:
                raise ValueError("record and corpus fusion table identities differ")
            if metadata.get("target_sha256", self.target) != self.target:
                raise ValueError("individual capture and corpus target identities differ")
            selected = capture_supervision(prompt.identity, metadata, replay_view=spec.replay_view)
            anchors = tuple(window.anchor for window in selected)
            retained_bytes += (
                len(anchors) * 40
                + 1024
                + sum(len(str(ref.path).encode()) * 4 + 512 for ref in spec.files)
            )
            metadata_bytes = max(metadata_bytes, retained_bytes)
            if metadata_bytes >= byte_budget // 2:
                raise ValueError("corpus windows exceed memory budget")
            rows.append(
                CaptureRow(
                    prompt,
                    spec,
                    anchors,
                    supervision_positions(selected),
                    tuple(len(window.labels) for window in selected),
                )
            )
        if {p.identity for p in admitted} != {r.prompt.identity for r in rows}:
            raise ValueError("ledger and reader disagree")
        self.rows = tuple(rows)
        self._index(seed, byte_budget, hidden, retained_bytes)

    def _index(self, seed: int, byte_budget: int, hidden: int, metadata_bytes: int) -> None:
        ends: list[int] = []
        for row in self.rows:
            ends.append((ends[-1] if ends else 0) + len(row.anchors))
        if not ends or not ends[-1]:
            raise ValueError("training corpus has no supervised windows")
        self.ends = tuple(ends)
        self.count = self.ends[-1]
        self.stored_positions = sum(row.unique_positions for row in self.rows)
        metadata_bytes += self.count * 40
        if metadata_bytes >= byte_budget // 2:
            raise ValueError("sampler metadata exceeds memory budget")
        self.cache = CaptureCache(byte_budget - metadata_bytes, hidden, self.fusion)
        self.seed = seed
        self.block_limits = {
            size: tuple(
                min(
                    len(row.anchors),
                    self.logical_windows
                    or self.grouping.windows(self.shape, row.anchors[-1], size),
                )
                if row.anchors
                else 1
                for row in self.rows
            )
            for size in self.blocks.sizes
        }
        self.limits = self.block_limits[self.blocks.sizes[-1]]
        self.order = array("Q")
        self.members = (
            array("H") if max(len(row.anchors) for row in self.rows) <= 65536 else array("Q")
        )
        self.starts = array("Q")
        self.group_slots = bytearray()
        fixed = self.blocks.fixed
        self.unique_positions = self.stored_positions
        if fixed is None:
            self.partition()
            self.groups_per_pass = len(self.order)
        else:
            if fixed < MAXIMUM_SLOTS:
                self.unique_positions = sum(
                    reachable_positions(row, (fixed - 1,) * len(row.anchors)) for row in self.rows
                )
            self.limits = self.block_limits[fixed]
            self.groups_per_pass = sum(
                math.ceil(len(row.anchors) / limit)
                for row, limit in zip(self.rows, self.limits, strict=True)
            )
        self.windows_per_update = max(
            limit
            for limits in self.block_limits.values()
            for row, limit in zip(self.rows, limits, strict=True)
            if row.anchors
        )
        self.labels_per_update = max(
            (size - 1)
            * max(limit for row, limit in zip(self.rows, limits, strict=True) if row.anchors)
            for size, limits in self.block_limits.items()
        )
        if self.sampling is not None:
            self.sampling.verify()
            configuration = read(self.sampling.path)
            if (
                set(configuration) != {"schema", "policy", "burst", "weights", "strata"}
                or configuration["schema"] != 1
                or configuration["policy"] != "task-position-v1"
            ):
                raise ValueError("unsupported sampling specification")
            strata = record(configuration["strata"])
            if set(strata) != {row.prompt.identity for row in self.rows}:
                raise ValueError("sampling strata must cover the exact admitted corpus")
            weights = {
                name: number(value) for name, value in record(configuration["weights"]).items()
            }
            self.task_sampler = TaskSampler(
                tuple(len(row.anchors) for row in self.rows),
                tuple(string(strata[row.prompt.identity]) for row in self.rows),
                weights,
                seed,
                integer(configuration["burst"]),
                self.limits,
            )
            self.windows_per_update = max(
                self.task_sampler.size(index) for index, row in enumerate(self.rows) if row.anchors
            )
            self.labels_per_update = (self.blocks.sizes[-1] - 1) * self.windows_per_update

    def partition(self) -> None:
        generator = random.Random(self.seed)
        fixed = self.blocks.fixed
        reachable = 0
        for index, row in enumerate(self.rows):
            count = len(row.anchors)
            members = list(range(count))
            generator.shuffle(members)
            start = len(self.members)
            self.members.fromlist(members)
            if fixed is not None:
                parts = math.ceil(count / self.limits[index])
                for part in range(parts):
                    self.starts.append(start + part * count // parts)
                continue
            widths = [0] * count
            taken = 0
            while taken < count:
                slots = self.blocks.draw(generator)
                remaining = count - taken
                size = math.ceil(remaining / math.ceil(remaining / self.block_limits[slots][index]))
                self.starts.append(start + taken)
                self.group_slots.append(slots)
                for offset in range(taken, taken + size):
                    widths[members[offset]] = slots - 1
                taken += size
            reachable += reachable_positions(row, tuple(widths))
        if fixed is None:
            self.unique_positions = reachable
        self.order.extend(range(len(self.starts)))
        self.starts.append(len(self.members))
        generator.shuffle(self.order)

    def slots(self, cursor: int) -> int:
        if type(cursor) is not int or cursor < 0:
            raise ValueError("nonnegative sampler cursor required")
        fixed = self.blocks.fixed
        if fixed is not None:
            return fixed
        return self.group_slots[self.order[cursor % self.groups_per_pass]]

    def _positions(self, cursor: int) -> tuple[CaptureRow, Sequence[int]]:
        if type(cursor) is not int or cursor < 0:
            raise ValueError("nonnegative sampler cursor required")
        if self.task_sampler is not None:
            row_index, positions = self.task_sampler.locate(cursor)
            return self.rows[row_index], positions
        if not self.order:
            self.partition()
        group = self.order[cursor % self.groups_per_pass]
        start = self.starts[group]
        row_index = bisect.bisect_right(self.ends, start)
        return self.rows[row_index], self.members[start : self.starts[group + 1]]

    def locate(self, cursor: int) -> tuple[CaptureRow, tuple[int, ...]]:
        row, positions = self._positions(cursor)
        return row, tuple(row.anchors[index] for index in sorted(positions))

    def sample(self, cursor: int) -> tuple[Capture, tuple[Supervision, ...]]:
        row, positions = self._positions(cursor)
        capture = self.cache.get(row.capture)
        if len(capture.windows) != len(row.anchors):
            raise ValueError("admitted and materialized window disagreement")
        windows = []
        for index in sorted(positions):
            window = capture.windows[index]
            length = row.label_lengths[index] if row.label_lengths else MAXIMUM_SLOTS - 1
            if window.anchor != row.anchors[index] or len(window.labels) != length:
                raise ValueError("admitted and materialized window disagreement")
            windows.append(window)
        upcoming, _ = self._positions(cursor + 1)
        self.cache.prefetch(upcoming.capture)
        if self.logical_windows is not None:
            limit = self.grouping.windows(self.shape, row.anchors[-1], self.slots(cursor))
            capture = replace(capture, piece_limit=limit)
        return capture, tuple(windows)

    def exposure(self, updates: int) -> dict[str, int | float]:
        if type(updates) is not int or updates < 0:
            raise ValueError("invalid planned updates")
        return {
            "sequences": len(self.rows),
            "eligible_sequences": sum(bool(row.anchors) for row in self.rows),
            "zero_window_sequences": sum(not row.anchors for row in self.rows),
            "historical_training_sequences": sum(
                row.prompt.prior_use == "historical-training" for row in self.rows
            ),
            "unknown_prior_use_sequences": sum(
                row.prompt.prior_use == "unknown" for row in self.rows
            ),
            "unobserved_prior_use_sequences": sum(
                row.prompt.prior_use == "unobserved" for row in self.rows
            ),
            "windows": self.count,
            "stored_distinct_positions": self.stored_positions,
            "distinct_positions": self.unique_positions,
            "windows_per_update_max": self.windows_per_update,
            "groups_per_pass": self.groups_per_pass,
            "label_exposures_upper_bound": updates * self.labels_per_update,
            "mean_visits_upper_bound": updates * self.labels_per_update / self.unique_positions,
            "window_passes_upper_bound": updates * self.windows_per_update / self.count,
            "maximum_position_visits_bound": updates * min(15, self.windows_per_update)
            if self.task_sampler is not None
            else math.ceil(updates / self.groups_per_pass) * 15,
            "sampling_with_replacement": int(self.task_sampler is not None),
        }


def fusion_sha256(fusion: Record) -> str:
    value = string(fusion.get("sha256"))
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("fused corpus requires its fusion table identity")
    return value
