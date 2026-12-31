from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

from bitdraft.data.protection import canonical_identity, tool_families
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    atomic_write_jsonl,
    canonical_json,
    file_ref,
    integer,
    parse_json,
    record,
    sequence,
    string,
)

from .spec import (
    GLIMMER_EOG_IDS,
    GLIMMER_GGUF_TAPS,
    GLIMMER_SPECIAL_TOKENS,
    GLIMMER_TAP_SEMANTICS,
    GLIMMER_TEMPLATE_SHA256,
    GlimmerGeometry,
)
from .template import GlimmerTemplateRenderer, reasoning_effort_for_row
from .writer import PreparedItem

_SPECIAL_PATTERN = re.compile(
    "|".join(re.escape(tok) for tok in sorted(GLIMMER_SPECIAL_TOKENS, key=len, reverse=True))
)
_WORD_PATTERN = re.compile(r"\S+\s*|\s+")


class SyntheticGlimmerTokenizer:
    """Deterministic CPU Glimmer tokenizer backed by the REAL official Jinja2 template.

    Maps Glimmer special tokens to their verified GGUF IDs (200000, 200001, 200007, 200008,
    200022, 200023, ...) and ordinary text pieces deterministically into [100, 199000).
    """

    def __init__(self, renderer: GlimmerTemplateRenderer | None = None) -> None:
        self.renderer = renderer or GlimmerTemplateRenderer()
        self.template_sha256 = self.renderer.template_sha256

    def render(
        self,
        messages: list[Record],
        tools: list[Record],
        *,
        reasoning_effort: str = "low",
    ) -> str:
        return self.renderer.render(
            messages, tools, reasoning_effort=reasoning_effort, add_generation_prompt=True
        )

    def tokenize(self, rendered: str) -> tuple[int, ...]:
        tokens: list[int] = []
        pos = 0
        for match in _SPECIAL_PATTERN.finditer(rendered):
            if match.start() > pos:
                tokens.extend(self._encode_plain(rendered[pos : match.start()]))
            tokens.append(GLIMMER_SPECIAL_TOKENS[match.group(0)])
            pos = match.end()
        if pos < len(rendered):
            tokens.extend(self._encode_plain(rendered[pos:]))
        return tuple(tokens)

    @staticmethod
    def _encode_plain(text: str) -> list[int]:
        out: list[int] = []
        for piece in _WORD_PATTERN.findall(text):
            digest = hashlib.blake2b(piece.encode("utf-8"), digest_size=4).digest()
            out.append(100 + (int.from_bytes(digest, "little") % 198000))
        return out


def deterministic_next_token(prefix: tuple[int, ...] | list[int], position: int, seed: int = 0) -> int:
    """Deterministic teacher next-token function shared by synthetic writer and synthetic capture."""
    h = hashlib.blake2b(
        f"glimmer-synth:{seed}:{position}:{list(prefix[-8:])}".encode("utf-8"),
        digest_size=8,
    ).digest()
    val = int.from_bytes(h, "little")
    # Emit realistic interior <|eom|> + <|start|> + <|message|> transitions without ever emitting forbidden IDs.
    if position == 18:
        return GLIMMER_SPECIAL_TOKENS["<|eom|>"]
    if position == 19:
        return GLIMMER_SPECIAL_TOKENS["<|start|>"]
    if position == 20:
        return GLIMMER_SPECIAL_TOKENS["<|message|>"]
    return 1000 + (val % 50000)


class SyntheticGlimmerBackend:
    """Deterministic CPU completion backend matching the synthetic five-tap capture teacher."""

    def __init__(
        self,
        tokenizer: SyntheticGlimmerTokenizer,
        *,
        eos_after: int = 36,
        inject_forbidden_for_id: str | None = None,
        inject_greedy_drift_for_id: str | None = None,
    ) -> None:
        self._tok = tokenizer
        self.eos_after = eos_after
        self.inject_forbidden_for_id = inject_forbidden_for_id
        self.inject_greedy_drift_for_id = inject_greedy_drift_for_id
        self.calls: list[str] = []

    def tokenizer(self) -> SyntheticGlimmerTokenizer:
        return self._tok

    def complete(self, item: PreparedItem) -> Record:
        rid = string(item.row["id"])
        self.calls.append(rid)
        seq = list(item.prompt)
        generated: list[int] = []
        stop_type = "limit"
        for step in range(item.cap):
            if step == self.eos_after and item.temperature == 0.0:
                generated.append(GLIMMER_SPECIAL_TOKENS["<|eot|>"])
                stop_type = "eos"
                break
            nxt = deterministic_next_token(seq, step, seed=0 if item.temperature == 0.0 else item.seed)
            if self.inject_forbidden_for_id == rid and step == 4:
                nxt = GLIMMER_SPECIAL_TOKENS["<|dflash_mask|>"]
            if self.inject_greedy_drift_for_id == rid and step == 5:
                nxt = nxt + 1
            generated.append(nxt)
            seq.append(nxt)
        return {
            "tokens": generated,
            "tokens_predicted": len(generated),
            "tokens_evaluated": len(item.prompt),
            "stop_type": stop_type,
            "truncated": False,
            "timings": {"predicted_per_second": 250.0},
            "generation_settings": {
                "seed": item.seed,
                "top_k": 0,
                "n_predict": item.cap,
                "temperature": item.temperature,
                "top_p": item.top_p,
                "min_p": 0.0,
                "ignore_eos": False,
                "grammar": "",
                "repeat_penalty": 1.0,
                "frequency_penalty": 0.0,
                "presence_penalty": 0.0,
                "dynatemp_range": 0.0,
                "speculative.types": "none",
            },
        }


def make_synthetic_fc_bundle(
    path: Path,
    *,
    geometry: GlimmerGeometry,
    seed: int = 1234,
) -> Path:
    rng = np.random.default_rng(seed)
    # Create realistic spike channels (mirroring Glimmer/W1_M activation structure) so INT8 scaling is tested meaningfully.
    fc = (rng.standard_normal((geometry.hidden_size, geometry.concat_width)) / np.sqrt(geometry.concat_width)).astype(
        np.float32
    )
    spike_cols = np.arange(0, geometry.hidden_size, max(1, geometry.hidden_size // 8))
    fc[spike_cols] *= 6.0
    norm_gamma = (1.0 + 0.1 * rng.standard_normal(geometry.hidden_size)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"fc_weight": torch.from_numpy(fc), "norm_gamma": torch.from_numpy(norm_gamma)},
        path,
    )
    return path


def make_synthetic_bank(
    bank_path: Path,
    protection_path: Path,
    *,
    tokenizer: SyntheticGlimmerTokenizer,
    n_train: int = 24,
    n_dev: int = 4,
    include_heldout_trap: bool = True,
    output_cap: int = 48,
) -> tuple[Path, Path]:
    """Generate a synthetic Glimmer TRAIN+DEV bank with general, thinking, sampled, and ATEM tool rows."""
    categories = ("code", "conversation", "reasoning", "tools")
    sample_tool = {
        "type": "function",
        "function": {
            "name": "lookup_docs",
            "description": "Search local technical documentation.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }
    rows: list[Record] = []
    dev_identities: list[str] = ["heldout24", "heldout24-alias-trap"]

    def _make_row(idx: int, role: str, *, heldout: bool = False) -> Record:
        cat = categories[idx % len(categories)]
        thinking = (idx % 3 == 0)
        effort = "high" if thinking else "low"
        tool_name = f"lookup_docs_{role}_{idx}"
        row_tool = {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": f"Search {role} technical documentation #{idx}.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
        tools: list[Record] = [row_tool] if cat == "tools" else []
        messages: list[Record]
        if cat == "tools":
            messages = [
                {"role": "user", "content": f"Task {role}-{idx}: check API behavior for feature {idx}."},
                {
                    "role": "assistant",
                    "reasoning_content": f"Let me call {tool_name} for item {idx}.",
                    "tool_calls": [
                        {
                            "id": f"call_{idx}",
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": json.dumps({"query": f"feature_{idx}"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": f"call_{idx}",
                    "name": tool_name,
                    "content": f"Documentation snippet {idx}: returns status OK.",
                },
                {"role": "user", "content": f"Summarize result {idx} concisely."},
            ]
        else:
            messages = [
                {
                    "role": "user",
                    "content": f"Synthetic {role} prompt #{idx} in category {cat}: explain step {idx} cleanly.",
                }
            ]
        rendered = tokenizer.render(messages, tools, reasoning_effort=effort)
        tokens = tokenizer.tokenize(rendered)
        tok_sha = canonical_identity({"tokens": list(tokens)})
        rid = f"heldout24-trap-{idx}" if heldout else f"glimmer-{role}-{idx:04d}"
        source = "hermes" if cat == "tools" else "nemotron"
        aliases_list: list[str] = [f"alias-{role}-{idx:04d}"]
        split_val = f"split-{role}-{idx:04d}"
        if cat == "tools":
            tf = tool_families(tools)
            split_val = tf[0]
            aliases_list.extend(tf)
        row: Record = {
            "id": rid,
            "role": role,
            "ancestry": "verified",
            "source": source,
            "source_key": f"src-{role}-{idx:04d}",
            "group": f"grp-{role}-{idx:04d}",
            "split": split_val,
            "category": cat,
            "subtype": "general",
            "aliases": sorted(set(aliases_list)),
            "messages": messages,
            "tools": tools,
            "convention": "native",
            "thinking": thinking,
            "reasoning_effort": effort,
            "output_cap": output_cap,
            "input_tokens": len(tokens),
            "token_sha256": tok_sha,
            "template_sha256": tokenizer.template_sha256,
            "source_sha256": canonical_identity({"src": source}),
            "source_license": "apache-2.0",
            "source_revision": "synth-rev-1",
            "license": "apache-2.0",
            "repository": "synthetic/glimmer-pilot",
            "revision": "synth-rev-1",
        }
        if role == "train" and not heldout and idx % 5 == 4:
            row["sampling"] = {"temperature": 0.7, "top_p": 0.95, "seed": 9000 + idx}
        if role == "dev":
            dev_identities.extend([rid, row["group"], row["source_key"], tok_sha])
        return row

    for i in range(n_dev):
        rows.append(_make_row(i, "dev"))
    for i in range(n_train):
        rows.append(_make_row(i, "train"))
    if include_heldout_trap:
        rows.append(_make_row(9999, "train", heldout=True))

    protection_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(
        protection_path,
        canonical_json({"schema": "bank-protection-v1", "identities": sorted(set(dev_identities))}),
    )
    prot_ref = file_ref(protection_path, bank_path.parent)
    atomic_write_jsonl(bank_path, (r | {"protection": prot_ref} for r in rows))
    return bank_path, protection_path


def run_synthetic_capture_worker(argv: list[str]) -> int:
    """Standalone synthetic five-tap capture worker speaking glimmer_capture.cpp's JSON-lines protocol.

    CLI: python -m glimmer_writer.synthetic TARGET CONTEXT [replay] [--hidden H] [--override-taps CSV] [--eos-after N]
    """
    target_path = Path(argv[0])
    context = int(argv[1])
    replay_mode = len(argv) >= 3 and argv[2] == "replay"
    hidden = 256
    override_taps: list[int] | None = None
    eos_after = 36
    i = 3 if replay_mode else 2
    while i < len(argv):
        if argv[i] == "--hidden":
            hidden = int(argv[i + 1])
            i += 2
        elif argv[i] == "--override-taps":
            override_taps = [int(x) for x in argv[i + 1].split(",")]
            i += 2
        elif argv[i] == "--eos-after":
            eos_after = int(argv[i + 1])
            i += 2
        else:
            raise ValueError(f"unknown synthetic capture arg: {argv[i]}")

    # Mirror glimmer_capture.cpp's anti-IQ3 guard even inside the synthetic binary.
    if "iq3" in target_path.name.lower() or "iq2" in target_path.name.lower():
        sys.stderr.write("capture refused: IQ3/IQ2 target prohibited for replay/training\n")
        return 1

    print(json.dumps({"ready": True, "gpu": "synthetic-cpu", "architecture": "muse-glimmer"}), flush=True)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = record(parse_json(line))
        tokens = [integer(v) for v in sequence(req["tokens"])]
        out_dir = Path(string(req["output"]))
        dtype = string(req["feature_dtype"])
        spans = [(integer(sequence(s)[0]), integer(sequence(s)[1])) for s in sequence(req["spans"])]
        replay_cfg = record(req["replay"])
        chunk = integer(replay_cfg["chunk"])
        req_hidden = integer(req["hidden_size"]) if "hidden_size" in req else hidden
        taps = override_taps if override_taps is not None else [integer(v) for v in sequence(req.get("taps", list(GLIMMER_GGUF_TAPS)))]
        if len(tokens) > context:
            raise ValueError("capture request exceeds context")
        out_dir.mkdir(parents=True, exist_ok=False)
        suffix = "f16" if dtype == "float16" else "f32"
        np_dt = np.dtype("<f2") if dtype == "float16" else np.dtype("<f4")

        # Deterministic, token- and tap-dependent synthetic hidden activations with realistic channel scale variation.
        ch_profile = np.linspace(0.5, 2.5, req_hidden, dtype=np.float32)
        ch_profile[:: max(1, req_hidden // 8)] *= 4.0
        for tap in taps:
            feats = np.empty((len(tokens), req_hidden), dtype=np.float32)
            for pos, tok in enumerate(tokens):
                seed_bytes = hashlib.blake2b(f"tap:{tap}:pos:{pos}:tok:{tok}".encode("utf-8"), digest_size=8).digest()
                rng = np.random.default_rng(int.from_bytes(seed_bytes, "little"))
                feats[pos] = rng.standard_normal(req_hidden).astype(np.float32) * ch_profile
            (out_dir / f"layer-{tap}.{suffix}").write_bytes(
                np.ascontiguousarray(feats, dtype=np_dt).tobytes()
            )

        positions: list[int] = []
        greedy_ids: list[int] = []
        prompt_tokens = spans[0][0] + 1
        for first, last in spans:
            for pos in range(first, last + 1):
                positions.append(pos)
                step = pos - (prompt_tokens - 1)
                if step == eos_after:
                    greedy_ids.append(GLIMMER_SPECIAL_TOKENS["<|eot|>"])
                else:
                    greedy_ids.append(deterministic_next_token(tokens[: pos + 1], step, seed=0))

        metadata: Record = {
            "schema": 2,
            "status": "native_capture_complete",
            "architecture": "muse-glimmer",
            "feature_dtype": dtype,
            "feature_semantics": GLIMMER_TAP_SEMANTICS,
            "feature_shape": [len(tokens), req_hidden],
            "taps": taps,
            "input_tokens": tokens,
            "prompt_tokens": prompt_tokens,
            "greedy_ids": greedy_ids,
            "logit_positions": positions,
            "eog_ids": sorted(GLIMMER_EOG_IDS),
            "generated_tokens": [],
            "stop_type": "spans",
            "output_cap": 0,
            "supervised_spans": [[a, b] for a, b in spans],
            "replay": {"route": "token-replay-v1", "chunk": chunk, "outputs": 512},
            "settings": {
                "context": context,
                "batch": 512,
                "ubatch": 512,
                "kv": "F16",
                "flash_attention": "on",
                "consistent": 32,
                "sampling": "raw_argmax_lowest_id_tie",
            },
        }
        (out_dir / "capture.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "complete",
                    "output": str(out_dir),
                    "input_tokens": len(tokens),
                    "generated_tokens": 0,
                    "stop_type": "spans",
                }
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_synthetic_capture_worker(sys.argv[1:]))
