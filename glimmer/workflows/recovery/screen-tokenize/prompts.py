import json
import re
from pathlib import Path

import jinja2
import tokenizers
from glimmer_writer.spec import (
    GLIMMER_DEFAULT_CUTOFF_DATE,
    GLIMMER_REASONING_EFFORTS,
    GLIMMER_SPECIAL_TOKENS,
    GLIMMER_TEMPLATE_SHA256,
    GLIMMER_VOCAB_SIZE,
)
from glimmer_writer.template import (
    GlimmerTemplateRenderer,
    normalize_glimmer_messages,
    reasoning_effort_for_row,
)
from glimmer_writer.writer import prepare_glimmer_item

from bitdraft.data import bank, overlap, protection
from bitdraft.data.writer import validate_training_row
from bitdraft.io import boolean, integer, parse_json, record, sha256_bytes, sha256_file, string

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "glimmer-production/Muse-Glimmer-1.5-30B-NVFP4"
TOKENIZER = "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"
SLOT = 4096
IDENTITY = protection.canonical_identity
RESERVED = {
    "tokens",
    "prompt_tokens",
    "prompt_ids",
    "input_ids",
    "token_sha256",
    "input_tokens",
    "template_sha256",
    "tokenizer_sha256",
    "rendered_sha256",
    "protection",
    "screen",
    "bank_stage",
    "bank_order",
    "cutoff_date",
    "current_date",
    "answer",
    "response",
    "generated",
    "isolation_certified",
    "reasoning_effort",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class Official(GlimmerTemplateRenderer):
    def __init__(self):
        super().__init__(cutoff_date="2026-02-28", current_date=None)
        require(GLIMMER_DEFAULT_CUTOFF_DATE == self.cutoff_date, "cutoff changed")
        require(
            sha256_file(MODEL / "chat_template.jinja") == GLIMMER_TEMPLATE_SHA256,
            "official template mismatch",
        )
        path = MODEL / "tokenizer.json"
        require(sha256_file(path) == TOKENIZER, "tokenizer pin mismatch")
        require(
            (tokenizers.__version__, jinja2.__version__) == ("0.23.3", "3.1.6"), "library drift"
        )
        self.backend = tokenizers.Tokenizer.from_file(str(path))
        b = self.backend
        require(b.truncation is None and b.padding is None, "automatic truncation or padding")
        require(
            b.get_vocab_size(False) == 200000 and b.get_vocab_size() == GLIMMER_VOCAB_SIZE,
            "vocabulary mismatch",
        )
        for name, index in GLIMMER_SPECIAL_TOKENS.items():
            if index == 201818:
                name = "<|reserved_special_token_1818|>"
            require(
                b.id_to_token(index) == name and list(self.tokenize(name)) == [index],
                f"special token mismatch {index}",
            )

    def tokenize(self, rendered):
        return tuple(self.backend.encode(rendered, add_special_tokens=False).ids)

    def verify(self, row, ids):
        item = prepare_glimmer_item(row, self, 0)
        require(
            all(type(i) is int and 0 <= i < GLIMMER_VOCAB_SIZE for i in ids)
            and item.prompt == tuple(ids),
            "prompt IDs disagree with writer",
        )
        rendered = self.backend.decode(list(ids), skip_special_tokens=False)
        require(
            row["rendered_sha256"] == sha256_bytes(rendered.encode())
            and row["tokenizer_sha256"] == TOKENIZER,
            "rendered text or tokenizer drift",
        )
        controls = [i for i in ids if i >= 200000]
        require(
            controls[:4] == [200000, 200022, 200023, 200008]
            and controls[-2:] == [200008, 200022]
            and len(controls) >= 8
            and (len(controls) - 2) % 3 == 0
            and all(
                controls[n : n + 2] == [200022, 200023] and controls[n + 2] in (200007, 200008)
                for n in range(1, len(controls) - 1, 3)
            )
            and rendered.endswith("<|eot|><|start|>assistant"),
            "unexpected prompt controls",
        )
        return item


def validate_raw(row, spec):
    validate_training_row(row)
    require(
        row["tokenization"] == "target-independent-provisional" and RESERVED.isdisjoint(row),
        "unexpected prior binding",
    )
    thinking = boolean(row["thinking"])
    messages, tools = row["messages"], row["tools"]
    require(
        IDENTITY({k: row[k] for k in ("messages", "tools", "thinking", "convention")})
        == row["prompt_sha256"],
        "prompt digest mismatch",
    )
    require(messages and messages[-1]["role"] in ("user", "tool"), "incomplete prompt")
    size = len(json.dumps(tools, ensure_ascii=False)) if tools else 0
    for m in messages:
        require(
            m["role"] in ("user", "tool", "assistant", "system", "developer")
            and isinstance(m.get("content"), str),
            "unsupported message",
        )
        size += len(m["content"])
        if m.get("tool_calls"):
            require(m["role"] == "assistant", "misplaced tool calls")
            size += len(json.dumps(m["tool_calls"], ensure_ascii=False))
            for c in m["tool_calls"]:
                fn = c["function"]
                string(fn["name"])
                args = fn["arguments"]
                if isinstance(args, str) and args.strip():
                    record(parse_json(args))
    require(1 <= size <= 58000 and size == integer(row["prompt_chars"]), "character count drift")
    raw = overlap.normalize(
        json.dumps(
            [normalize_glimmer_messages(messages), tools, row.get("source_tools")],
            ensure_ascii=False,
        )
    )
    require(not re.search(r"<\||\|>|<image>|<video>", raw), "control in prompt")
    caps = spec["output_caps"]
    expected = (
        spec["production"]["thinking_output_cap"]
        if thinking
        else caps.get(row["category"], caps["default"])
    )
    require(integer(row["output_cap"]) == expected, "cap mismatch")
    sample = spec["sampled"]
    seed = spec["seed"]
    sampled = bank.bucket(["sampled", row["id"]], seed) < 1000 * sample["share"]
    require(("sampling" in row) == sampled, "sampling membership drift")
    if sampled:
        require(
            row["sampling"]
            == dict(
                temperature=sample["temperature"],
                top_p=sample["top_p"],
                seed=bank.seeded_value(["sampling-seed", row["id"]], seed) & 0x7FFFFFFF,
            ),
            "sampling drift",
        )


def encode(raw, tok, spec):
    validate_raw(raw, spec)
    effort = reasoning_effort_for_row(raw)
    rendered = tok.render(raw["messages"], raw["tools"], reasoning_effort=effort)
    header = rendered.split("<|eot|>", 1)[0]
    require(
        re.findall(r"reasoning strength:\s*(\d+)", header, re.I)
        == [str(GLIMMER_REASONING_EFFORTS[effort])],
        "reasoning strength override",
    )
    ids = tok.tokenize(rendered)
    row = raw | dict(
        tokenization="glimmer-review-v1",
        input_tokens=len(ids),
        token_sha256=IDENTITY({"tokens": list(ids)}),
        template_sha256=tok.template_sha256,
        tokenizer_sha256=TOKENIZER,
        rendered_sha256=sha256_bytes(rendered.encode()),
        reasoning_effort=effort,
    )
    tok.verify(row, ids)
    return row, protection.source_names(row, rendered) | {row["token_sha256"], row["prompt_sha256"]}


def too_long(row, spec):
    return row["input_tokens"] > spec["maximum_input_tokens"] or (
        row["input_tokens"] + row["output_cap"] > min(SLOT, spec["production"]["max_total_tokens"])
    )
