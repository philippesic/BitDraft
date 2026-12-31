from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/home/philip/BitDraft")
sys.path.insert(0, str(ROOT))

from bitdraft.data import sources
from bitdraft.io import file_ref, write_json

ARTIFACTS = ROOT / "artifacts"
OUT_TEMPLATE = ARTIFACTS / "recovery/bank/reconstructed-500k-spec-template.json"
OUT_GLIMMER_SAFE = ARTIFACTS / "recovery/bank/reconstructed-500k-spec-no-gsm8k-template.json"


def src_entry(kind: str, rel_under_artifacts: str, limit: int) -> dict[str, object]:
    repo, lic, rev, _ = sources.ADAPTERS[kind]
    p = ARTIFACTS / rel_under_artifacts
    if not p.is_file():
        raise FileNotFoundError(f"missing source file: {p}")
    return {
        "kind": kind,
        "artifact": file_ref(p, ARTIFACTS),
        "repository": repo,
        "revision": rev,
        "license": lic,
        "limit": limit,
    }


def build_source_entries(*, include_gsm8k: bool) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []

    # 1. Code (~225K offered -> need 100K)
    entries.extend(
        [
            src_entry("nemotron", "sources/nemotron-v2/data/code-00001-of-00002.parquet", 90000),
            src_entry("nemotron", "sources/nemotron-v2/data/code-00000-of-00002.parquet", 90000),
            src_entry("oss-instruct", "sources/oss-instruct/train-00000-of-00001.parquet", 55000),
            src_entry("opencodeinstruct", "sources/opencodeinstruct/data/train-00000-of-00050.parquet", 50000),
        ]
    )

    # 2. Conversation & Writing (~540K offered -> need 75K conv + 40K writing)
    entries.extend(
        [
            src_entry("oasst1", "sources/oasst1/train-00000-of-00001-b42a775f407cee45.parquet", 10000),
            src_entry("oasst2-trees", "sources/oasst2-trees/2023-11-05_oasst2_ready.trees.jsonl.gz", 20000),
            src_entry("nemotron", "sources/nemotron-v2/data/chat-00009-of-00012.parquet", 55000),
            src_entry("nemotron", "sources/nemotron-v2/data/chat-00000-of-00012.parquet", 55000),
            src_entry("nemotron", "sources/nemotron-v2/data/chat-00001-of-00012.parquet", 55000),
            src_entry("nemotron", "sources/nemotron-v2/data/chat-00002-of-00012.parquet", 55000),
            src_entry("nemotron", "sources/nemotron-v2/data/chat-00003-of-00012.parquet", 55000),
            src_entry("nemotron", "sources/nemotron-v2/data/chat-00004-of-00012.parquet", 55000),
            src_entry("nemotron-if-chat", "sources/nemotron-if-chat/data/chat_if.jsonl", 340000),
            src_entry("nemotron-if-chat", "sources/nemotron-if-chat/data/structured_outputs.jsonl", 10000),
        ]
    )

    # 3. Reasoning (~135K offered -> need 75K; gsm8k optional when heldout24 digests are absent)
    if include_gsm8k:
        entries.append(src_entry("gsm8k", "sources/gsm8k/train-00000-of-00001.parquet", 8000))
    entries.extend(
        [
            src_entry("orca-math", "sources/orca-math/train-00000-of-00001.parquet", 65000),
            src_entry("nemotron", "sources/nemotron-v2/data/stem-00001-of-00002.parquet", 65000),
        ]
    )

    # 4. Agentic (~135K offered -> need 60K)
    entries.append(src_entry("swe-rebench", "sources/swe-rebench/trajectories.parquet", 15000))
    for p in sorted((ARTIFACTS / "sources/swe-hero").glob("*.parquet")):
        entries.append(src_entry("swe-hero", p.relative_to(ARTIFACTS).as_posix(), 3000))
    for p in sorted((ARTIFACTS / "sources/open-swe-traces").rglob("*.parquet")):
        entries.append(src_entry("open-swe-traces", p.relative_to(ARTIFACTS).as_posix(), 3000))
    for p in sorted((ARTIFACTS / "sources/nemotron-terminal").rglob("*.parquet")):
        rel = p.relative_to(ARTIFACTS).as_posix()
        lim = 20000 if "dataset_adapters/" in rel else 4000
        entries.append(src_entry("nemotron-terminal", rel, lim))

    # 5. Modern Long Documents + Structured Extraction (~120K offered -> need 50K docs + 20K structured)
    entries.extend(
        [
            src_entry("common-pile-news", "sources/common-pile-news/news-dolma-0000.json.gz", 32000),
            src_entry("common-pile-arxiv", "sources/common-pile-arxiv/arxiv-papers-0000.json.gz", 18000),
            src_entry("common-pile-arxiv", "sources/common-pile-arxiv/arxiv-papers-0001.json.gz", 18000),
            src_entry("common-pile-pes2o", "sources/common-pile-pes2o/peS2o-0000.json.gz", 18000),
            src_entry("common-pile-pes2o", "sources/common-pile-pes2o/peS2o-0001.json.gz", 18000),
            src_entry("govreport", "sources/govreport/train-00001-of-00002.parquet", 9000),
            src_entry("qasper", "sources/qasper/qasper-train-dev-v0.3.tgz", 2000),
            src_entry("pg19", "sources/pg19/train-00012-of-00023-78d820574bddc6bb.parquet", 1500),
        ]
    )

    # 6. Multilingual (~70K offered -> need 40K)
    entries.append(src_entry("aya", "sources/aya/train-00000-of-00001.parquet", 70000))

    # 7. Tools (~80K+ unique tool schemas offered -> need 40K)
    entries.extend(
        [
            src_entry("toolace-multiturn", "sources/toolace/data.json", 12000),
            src_entry("hermes", "sources/hermes/func-calling-singleturn.json", 5000),
            src_entry("nemotron-agentic", "sources/nemotron-agentic/data/interactive_agent.jsonl", 5000),
            src_entry("nemotron-agentic", "sources/nemotron-agentic/data/tool_calling.jsonl", 95000),
        ]
    )
    for p in sorted((ARTIFACTS / "sources/toucan-1.5m").rglob("*.parquet")):
        rel = p.relative_to(ARTIFACTS).as_posix()
        lim = 12000 if "/SFT/" in rel else 5000
        entries.append(src_entry("toucan", rel, lim))

    return entries


def build_template(*, include_gsm8k: bool) -> dict[str, object]:
    return {
        "schema": "retrain-bank-v2",
        "_recovery_status": "TEMPLATE_BLOCKED_ON_MISSING_TARGET_TOKENIZER_AND_EXCLUSIONS",
        "_gsm8k_included": include_gsm8k,
        "target": {
            "MISSING": "requires pinned non-IQ3 target GGUF (or Glimmer NVFP4 target tokenizer adapter)",
            "historical_13_path": "models/qwen35-4b-mtp-nvfp4.gguf",
            "historical_13_sha256": "5447bdb8596601fa20f41e849da0a15fca7da389d3ffdab6d0aeb64634064fa5",
        },
        "tokenizer": {
            "MISSING": "requires native binary-tokenize built from pinned llama.cpp (or Glimmer HF tokenizer adapter)",
            "historical_13_path": "runtime-v15/helpers/bin/binary-tokenize",
        },
        "seed": 13001,
        "sources": build_source_entries(include_gsm8k=include_gsm8k),
        "exclusions": [
            {
                "MISSING": "split-audit-1227/train-exclusions.json",
                "required_13_sha256": "dc75941ff84b1ec5974e19e5d6d8e6c8a5461a2e5f1af1d47591162e6e7d51bd",
            },
            {
                "MISSING": "suite13/exclusions.json",
                "required_13_sha256": "ec9eeedb2bdd246f850d409b50c480db85cb9c425c3d73c1c8f65a0c5bfac646",
            },
            {
                "MISSING": "suite13-428-v2-ready/exclusions.json",
            },
            {
                "MISSING": "heldout24 legacy digests (retained-he4broad-original/teacher-mount/exclusions.json)",
                "required_historical_sha256": "987919b0...",
            },
        ],
        "gate": [
            file_ref(
                ARTIFACTS / "recovery/eval/reconstructed/update-gate-frozen/gate-texts.jsonl",
                ARTIFACTS,
            )
            if (ARTIFACTS / "recovery/eval/reconstructed/update-gate-frozen/gate-texts.jsonl").is_file()
            else {
                "MISSING": "update-gate/frozen/gate-texts.jsonl",
                "required_13_sha256": "41452242dc15f4bd007206da910fa620945e4b74c1e87c4f4904a0675f5b7083",
            },
            {
                "MISSING": "overnight-1226/protection/text.jsonl",
                "required_13_sha256": "1bbd79fb1562e8c24040356b523bd55f78e1688b59fed8b18503be22dd0d8de3",
            },
            file_ref(
                ARTIFACTS / "recovery/eval/reconstructed/frozen-original/text.jsonl",
                ARTIFACTS,
            )
            if (ARTIFACTS / "recovery/eval/reconstructed/frozen-original/text.jsonl").is_file()
            else {
                "MISSING": "overnight-1226/frozen-original/text.jsonl",
                "required_13_sha256": "b866c21588c61efe87ad7c83d4a7e500863b5a7b55e9fca4a8374135969566b2",
            },
            {
                "MISSING": "overnight-1226/bank1/extra.jsonl",
                "required_13_sha256": "5801db2c2ea1ba9cff21b7e1c18310dfbc106476ddd4b724218f07f0e852a305",
            },
            {
                "MISSING": "suite13/texts.jsonl (public subset reconstructed at artifacts/suite13-public/public-texts.jsonl; private DEV/authored subset missing)",
                "required_13_sha256": "22702b8a967bff26605239e9e5df4ad74c2a777154b647294438f7b9250b3cd2",
            },
            {
                "MISSING": "suite13-428-v2-ready/texts.jsonl",
            },
        ],
        "dev_permille": 0,
        "quotas": {
            "code/*": 200,
            "conversation/*": 150,
            "reasoning/*": 150,
            "agentic/*": 120,
            "documents/*": 100,
            "multilingual/*": 80,
            "writing/*": 80,
            "tools/*": 80,
            "structured/*": 40,
        },
        "dev_quotas": {},
        "thinking": {
            "reasoning": 0.50,
            "code": 0.25,
            "agentic": 0.20,
            "conversation": 0.10,
            "documents": 0.10,
            "writing": 0.10,
            "multilingual": 0.10,
            "tools": 0.10,
            "structured": 0.05,
        },
        "sampled": {"share": 0.25, "temperature": 0.7, "top_p": 0.9},
        "output_caps": {
            "default": 512,
            "code": 768,
            "agentic": 768,
            "reasoning": 512,
            "documents": 512,
            "conversation": 512,
            "writing": 768,
            "multilingual": 512,
            "tools": 512,
            "structured": 512,
        },
        "conventions": ["native", "native", "native", "json", "markdown"],
        "maximum_input_tokens": 16384,
        "production": {
            "stages": 500,
            "stage_size": 1000,
            "thinking_per_stage": 200,
            "thinking_output_cap": 2048,
            "max_total_tokens": 18432,
            "calibration_quotas": {
                "code/*": 12,
                "conversation/*": 10,
                "reasoning/*": 10,
                "agentic/*": 8,
                "documents/*": 6,
                "multilingual/*": 6,
                "writing/*": 4,
                "tools/*": 4,
                "structured/*": 4,
            },
            "reserve_per_quota": 0,
        },
    }


def main() -> None:
    full = build_template(include_gsm8k=True)
    safe = build_template(include_gsm8k=False)
    write_json(OUT_TEMPLATE, full)
    write_json(OUT_GLIMMER_SAFE, safe)
    print(
        f"Wrote reconstructed spec templates: full={len(full['sources'])} shards -> {OUT_TEMPLATE}; "
        f"no_gsm8k={len(safe['sources'])} shards -> {OUT_GLIMMER_SAFE}",
        flush=True,
    )


if __name__ == "__main__":
    main()
