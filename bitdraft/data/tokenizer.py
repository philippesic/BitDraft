import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet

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


def parquet_rows(path: Path, columns: list[str] | None = None) -> Iterator[Record]:
    source = pyarrow.parquet.ParquetFile(str(path))
    for batch in source.iter_batches(256, columns=columns):
        for value in batch.to_pylist():
            yield record(value)


def json_rows(path: Path) -> Iterator[Record]:
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield record(parse_json(line))


class TemplateRefused(ValueError):
    pass


class Tokenizer:
    def __init__(self, binary: Path, target: Path, log: Path) -> None:
        self.last_prompt: str | None = None
        self.last_tokens: tuple[int, ...] = ()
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
                raise ValueError("native vocabulary helper has no response pipe")
            ready = record(parse_json(self.process.stdout.readline()))
            if ready.get("ready") is not True or ready.get("native_chat_template") is not True:
                raise ValueError(
                    "rebuild the tokenizer helper with the authoritative native chat renderer"
                )
            self.template_sha256 = sha256_bytes(string(ready["template"]).encode("utf-8"))
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> "Tokenizer":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def query(self, payload: Record) -> Record:
        if self.process is None or self.process.stdin is None or self.process.stdout is None:
            raise ValueError("tokenizer pipes unavailable")
        encoded = canonical_json(payload)
        if len(encoded) - 1 > 2 * 1024 * 1024:
            raise TemplateRefused("prompt exceeds bounded native request protocol")
        self.process.stdin.write(encoded.decode("utf-8"))
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise ValueError("native prompt helper exited; inspect tokenizer.log")
        reply = record(parse_json(line))
        if "error" in reply:
            raise TemplateRefused(string(reply["error"]))
        return reply

    def render(self, messages: list[Record], tools: list[Record], thinking: bool = False) -> str:
        payload: Record = {"messages": messages, "tools": tools}
        if thinking:
            payload["thinking"] = True
        reply = self.query(payload)
        self.last_prompt = string(reply["prompt"])
        self.last_tokens = self.identifiers(reply)
        return self.last_prompt

    @staticmethod
    def identifiers(reply: Record) -> tuple[int, ...]:
        tokens = tuple(integer(v) for v in sequence(reply["tokens"]))
        if len(tokens) != integer(reply["n_tokens"]):
            raise ValueError("native tokenizer count disagreement")
        return tokens

    def tokenize(self, rendered: str) -> tuple[int, ...]:
        if rendered == self.last_prompt:
            return self.last_tokens
        return self.identifiers(self.query({"text": rendered}))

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
