from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import jinja2
from jinja2.ext import Extension

from bitdraft.config import native_environment
from bitdraft.io import (
    Record,
    canonical_json,
    integer,
    parse_json,
    record,
    sequence,
    sha256_bytes,
    string,
)
from bitdraft.runtime.server import request as server_request

from .spec import (
    GLIMMER_DEFAULT_CUTOFF_DATE,
    GLIMMER_EOG_IDS,
    GLIMMER_FORBIDDEN_ANSWER_IDS,
    GLIMMER_REASONING_EFFORTS,
    GLIMMER_SPECIAL_TOKENS,
    GLIMMER_TEMPLATE_SHA256,
)

DEFAULT_TEMPLATE_PATH = Path(__file__).resolve().parent / "glimmer_chat_template.jinja"


class _GenerationTagExtension(Extension):
    """Support HF/minja {% generation %} ... {% endgeneration %} blocks in standard Jinja2."""

    tags = {"generation"}

    def parse(self, parser: jinja2.parser.Parser) -> jinja2.nodes.Node:
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)


def _raise_exception(message: str) -> str:
    raise ValueError(str(message))


def load_glimmer_template_source(
    path: Path = DEFAULT_TEMPLATE_PATH, *, verify_sha256: bool = True
) -> str:
    text = path.read_text(encoding="utf-8")
    digest = sha256_bytes(text.encode("utf-8"))
    if verify_sha256 and digest != GLIMMER_TEMPLATE_SHA256:
        raise ValueError(
            f"Glimmer template sha256 mismatch: got {digest}, expected {GLIMMER_TEMPLATE_SHA256}"
        )
    return text


def normalize_glimmer_messages(messages: list[Record]) -> list[Record]:
    """Normalize OpenAI-style messages for Glimmer's ATEM Jinja template.

    Glimmer's chat template requires tool_call.function.arguments to be a dict (mapping)
    rather than a JSON-encoded string, because Jinja has no JSON parser.
    """
    normalized: list[Record] = []
    for raw_msg in messages:
        msg = dict(record(raw_msg))
        if "tool_calls" in msg and msg["tool_calls"] is not None:
            fixed_calls: list[Record] = []
            for raw_tc in sequence(msg["tool_calls"]):
                tc = dict(record(raw_tc))
                fn = dict(record(tc["function"]))
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    parsed = json.loads(args) if args.strip() else {}
                    if not isinstance(parsed, dict):
                        raise ValueError("tool_call.function.arguments JSON must decode to a dict")
                    fn["arguments"] = parsed
                elif not isinstance(args, dict):
                    raise ValueError(
                        "tool_call.function.arguments must be a dict or JSON object string"
                    )
                tc["function"] = fn
                fixed_calls.append(tc)
            msg["tool_calls"] = fixed_calls
        normalized.append(msg)
    return normalized


def reasoning_effort_for_row(
    row: Record, default_non_thinking: str = "low", default_thinking: str = "high"
) -> str:
    if "reasoning_effort" in row and row["reasoning_effort"] is not None:
        effort = string(row["reasoning_effort"])
    else:
        effort = default_thinking if row.get("thinking") is True else default_non_thinking
    if effort not in GLIMMER_REASONING_EFFORTS:
        raise ValueError(
            f"unsupported Glimmer reasoning_effort {effort!r}; expected one of {sorted(GLIMMER_REASONING_EFFORTS)}"
        )
    return effort


class GlimmerTemplateRenderer:
    """Deterministic offline Jinja2 renderer for the exact official Muse-Glimmer-1.5-30B template."""

    def __init__(
        self,
        template_path: Path = DEFAULT_TEMPLATE_PATH,
        *,
        cutoff_date: str = GLIMMER_DEFAULT_CUTOFF_DATE,
        current_date: str | None = None,
        verify_sha256: bool = True,
    ) -> None:
        self.template_source = load_glimmer_template_source(
            template_path, verify_sha256=verify_sha256
        )
        self.template_sha256 = sha256_bytes(self.template_source.encode("utf-8"))
        self.cutoff_date = cutoff_date
        self.current_date = current_date
        env = jinja2.Environment(
            extensions=[_GenerationTagExtension],
            autoescape=False,
            keep_trailing_newline=True,
        )
        env.globals["raise_exception"] = _raise_exception
        env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True)
        self._template = env.from_string(self.template_source)

    def render(
        self,
        messages: list[Record],
        tools: list[Record] | None = None,
        *,
        reasoning_effort: str = "low",
        add_generation_prompt: bool = True,
        cutoff_date: str | None = None,
        current_date: str | None = None,
    ) -> str:
        if reasoning_effort not in GLIMMER_REASONING_EFFORTS:
            raise ValueError(f"unsupported reasoning_effort: {reasoning_effort!r}")
        norm_messages = normalize_glimmer_messages(messages)
        eff_current = self.current_date if current_date is None else current_date
        return self._template.render(
            messages=norm_messages,
            tools=tools if tools else None,
            bos_token="<|begin_of_text|>",
            eos_token="<|end_of_text|>",
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=reasoning_effort,
            cutoff_date=self.cutoff_date if cutoff_date is None else cutoff_date,
            current_date=eff_current,
        )


@dataclass(frozen=True)
class ParsedAssistantTurn:
    reasoning_segments: tuple[str, ...]
    commentary_segments: tuple[str, ...]
    tool_calls: tuple[tuple[str, str], ...]
    user_segments: tuple[str, ...]
    ended_with_eot: bool


_SEGMENT_RE = re.compile(
    r"(?:<\|start\|>assistant)?\s*to=([^\s<]+)<\|message\|>(.*?)(<\|eom\|>|<\|eot\|>|$)",
    re.DOTALL,
)


def parse_glimmer_assistant_completion(text: str) -> ParsedAssistantTurn:
    """Parse Glimmer assistant completion text (after `<|start|>assistant`) into segments."""
    reasoning: list[str] = []
    commentary: list[str] = []
    tool_calls: list[tuple[str, str]] = []
    user_segs: list[str] = []
    ended_eot = False
    for match in _SEGMENT_RE.finditer(text):
        recipient, body, terminator = match.group(1), match.group(2), match.group(3)
        if terminator == "<|eot|>":
            ended_eot = True
        if recipient == "self":
            reasoning.append(body)
        elif recipient == "commentary":
            commentary.append(body)
        elif recipient == "user":
            user_segs.append(body)
        else:
            tool_calls.append((recipient, body))
    return ParsedAssistantTurn(
        reasoning_segments=tuple(reasoning),
        commentary_segments=tuple(commentary),
        tool_calls=tuple(tool_calls),
        user_segments=tuple(user_segs),
        ended_with_eot=ended_eot,
    )


def validate_glimmer_answer_tokens(
    tokens: tuple[int, ...],
    *,
    stop_type: str,
    cap: int,
    eog_ids: frozenset[int] = GLIMMER_EOG_IDS,
    forbidden_ids: frozenset[int] = GLIMMER_FORBIDDEN_ANSWER_IDS,
) -> tuple[tuple[int, ...], bool]:
    """Validate Glimmer stop rules: <|eot|>/<|end_of_text|> terminate; <|eom|> is allowed interior."""
    if stop_type not in {"eos", "limit"} or cap < 1 or not eog_ids:
        raise ValueError("invalid stop_type, cap, or eog_ids")
    if any(type(t) is not int or t < 0 for t in tokens):
        raise ValueError("negative or non-integer token ID in answer")
    terminal = bool(tokens and tokens[-1] in eog_ids)
    if stop_type == "limit" and (terminal or len(tokens) != cap):
        raise ValueError("limit stop must have exact cap length and no terminal EOG")
    if len(tokens) > cap:
        raise ValueError("answer exceeds output cap")
    if not eog_ids.isdisjoint(tokens[:-1]):
        raise ValueError("interior EOG token inside Glimmer answer")
    answer = tokens[:-1] if terminal else tokens
    if forbidden_ids and not forbidden_ids.isdisjoint(answer):
        bad = sorted(forbidden_ids.intersection(answer))
        raise ValueError(f"forbidden Glimmer control/multimodal/mask token in answer: {bad}")
    return answer, stop_type == "eos"


class GlimmerTokenizerProtocol(Protocol):
    template_sha256: str

    def render(
        self,
        messages: list[Record],
        tools: list[Record],
        *,
        reasoning_effort: str = "low",
    ) -> str: ...

    def tokenize(self, rendered: str) -> tuple[int, ...]: ...


def _check_bos(tokens: tuple[int, ...]) -> None:
    bos = GLIMMER_SPECIAL_TOKENS["<|begin_of_text|>"]
    if not tokens or tokens[0] != bos or tokens.count(bos) != 1:
        raise ValueError("Glimmer prompts require exactly one leading BOS")


class ServerGlimmerTokenizer:
    """Uses llama-server /apply-template and /tokenize (matching archived glimmer-pilot/generation.py)."""

    def __init__(
        self,
        port: int,
        *,
        template_sha256: str = GLIMMER_TEMPLATE_SHA256,
        cutoff_date: str = GLIMMER_DEFAULT_CUTOFF_DATE,
        current_date: str | None = None,
        offline_renderer: GlimmerTemplateRenderer | None = None,
    ) -> None:
        self.port = port
        self.template_sha256 = template_sha256
        self.cutoff_date = cutoff_date
        self.current_date = current_date
        # When offline_renderer is supplied, render deterministically with pinned current_date
        # and tokenize via /tokenize (avoiding server strftime_now drift across days).
        self.offline_renderer = offline_renderer

    def render(
        self,
        messages: list[Record],
        tools: list[Record],
        *,
        reasoning_effort: str = "low",
    ) -> str:
        if self.offline_renderer is not None:
            return self.offline_renderer.render(
                messages,
                tools,
                reasoning_effort=reasoning_effort,
                add_generation_prompt=True,
                cutoff_date=self.cutoff_date,
                current_date=self.current_date,
            )
        payload: Record = {
            "messages": normalize_glimmer_messages(messages),
            "reasoning_effort": reasoning_effort,
        }
        if tools:
            payload["tools"] = tools
        reply = server_request(self.port, "apply-template", payload, timeout=60.0)
        return string(reply["prompt"])

    def tokenize(self, rendered: str) -> tuple[int, ...]:
        reply = server_request(
            self.port,
            "tokenize",
            {
                "content": rendered,
                "parse_special": True,
                # Glimmer's chat_template already prepends bos_token (<|begin_of_text|>).
                "add_special": False,
            },
            timeout=60.0,
        )
        tokens = tuple(integer(v) for v in sequence(reply["tokens"]))
        _check_bos(tokens)
        return tokens


class NativeGlimmerTokenizer:
    """Thin wrapper around a Glimmer-aware native tokenize helper (vocab_only=true, no GPU)."""

    def __init__(
        self, binary: Path, target: Path, log: Path, renderer: GlimmerTemplateRenderer
    ) -> None:
        self.renderer = renderer
        self.template_sha256 = renderer.template_sha256
        log.parent.mkdir(parents=True, exist_ok=True)
        self.log = log.open("w", encoding="utf-8")
        self.process: subprocess.Popen[str] | None = None
        try:
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "bitdraft.runtime.child",
                    str(os.getpid()),
                    str(binary),
                    str(target),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                text=True,
                env=native_environment(binary.parent, device="cpu"),
            )
            if self.process.stdout is None:
                raise ValueError("native tokenizer has no stdout")
            ready = record(parse_json(self.process.stdout.readline()))
            if ready.get("ready") is not True:
                raise ValueError("native tokenizer did not become ready")
            native_tmpl = string(ready["template"])
            native_sha = sha256_bytes(native_tmpl.encode("utf-8"))
            if native_sha != self.template_sha256 and not (
                self.template_sha256 == GLIMMER_TEMPLATE_SHA256
                and native_tmpl + "\n" == renderer.template_source
            ):
                raise ValueError(
                    f"target GGUF chat_template sha256 {native_sha} differs from pinned Glimmer template {self.template_sha256}"
                )
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> NativeGlimmerTokenizer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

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
        if self.process is None or self.process.stdin is None or self.process.stdout is None:
            raise ValueError("native tokenizer closed")
        encoded = canonical_json({"text": rendered, "add_special": False})
        self.process.stdin.write(encoded.decode("utf-8"))
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise ValueError("native tokenizer exited unexpectedly")
        reply = record(parse_json(line))
        if "error" in reply:
            raise ValueError(string(reply["error"]))
        tokens = tuple(integer(v) for v in sequence(reply["tokens"]))
        if len(tokens) != integer(reply["n_tokens"]):
            raise ValueError("native tokenizer count disagreement")
        _check_bos(tokens)
        return tokens

    def close(self) -> None:
        proc = self.process
        self.process = None
        if proc is not None:
            if proc.stdin is not None and not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=15)
            if proc.stdout is not None and not proc.stdout.closed:
                proc.stdout.close()
        if not self.log.closed:
            self.log.close()
