from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path("/home/philip/BitDraft")
sys.path.insert(0, str(ROOT))

from bitdraft.data import sources
from bitdraft.data.audit import audit_bank
from bitdraft.data.bank import select_production_bank
from bitdraft.io import file_ref, write_json

ARTIFACTS = ROOT / "artifacts"
OUT = ARTIFACTS / "bank-13-500k"
SPEC_PATH = ARTIFACTS / "bank-13-500k-spec.json"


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


def build_spec() -> Path:
    source_entries: list[dict[str, object]] = []

    # 1. Code (~225K offered -> need 100K)
    source_entries.extend(
        [
            src_entry("nemotron", "overnight-1226/sources/nemotron/code-00001-of-00002.parquet", 90000),
            src_entry("nemotron", "sources/nemotron-v2/data/code-00000-of-00002.parquet", 90000),
            src_entry("oss-instruct", "overnight-1226/sources/oss-instruct/train-00000-of-00001.parquet", 55000),
            src_entry("opencodeinstruct", "sources/opencodeinstruct/data/train-00000-of-00050.parquet", 50000),
        ]
    )

    # 2. Conversation & Writing (~540K offered -> need 75K conv + 40K writing)
    source_entries.extend(
        [
            src_entry("oasst1", "sources/oasst1/train-00000-of-00001-b42a775f407cee45.parquet", 10000),
            src_entry("oasst2-trees", "overnight-1226/sources/oasst2-trees/2023-11-05_oasst2_ready.trees.jsonl.gz", 20000),
            src_entry("nemotron", "overnight-1226/sources/nemotron/chat-00009-of-00012.parquet", 55000),
            src_entry("nemotron", "sources/nemotron-v2/data/chat-00000-of-00012.parquet", 55000),
            src_entry("nemotron", "sources/nemotron-v2/data/chat-00001-of-00012.parquet", 55000),
            src_entry("nemotron", "sources/nemotron-v2/data/chat-00002-of-00012.parquet", 55000),
            src_entry("nemotron", "sources/nemotron-v2/data/chat-00003-of-00012.parquet", 55000),
            src_entry("nemotron", "sources/nemotron-v2/data/chat-00004-of-00012.parquet", 55000),
            src_entry("nemotron-if-chat", "sources/nemotron-if-chat/data/chat_if.jsonl", 340000),
            src_entry("nemotron-if-chat", "sources/nemotron-if-chat/data/structured_outputs.jsonl", 10000),
        ]
    )

    # 3. Reasoning (~135K offered -> need 75K)
    source_entries.extend(
        [
            src_entry("gsm8k", "overnight-1226/sources/gsm8k/train-00000-of-00001.parquet", 8000),
            src_entry("orca-math", "overnight-1226/sources/orca-math/train-00000-of-00001.parquet", 65000),
            src_entry("nemotron", "overnight-1226/sources/nemotron/stem-00001-of-00002.parquet", 65000),
        ]
    )

    # 4. Agentic (~135K offered: SWE multi-scaffold + Terminal CLI -> need 60K)
    source_entries.append(
        src_entry("swe-rebench", "overnight-1226/sources/swe-rebench/trajectories.parquet", 15000)
    )
    for p in sorted((ARTIFACTS / "sources/swe-hero").glob("*.parquet")):
        source_entries.append(src_entry("swe-hero", p.relative_to(ARTIFACTS).as_posix(), 3000))
    for p in sorted((ARTIFACTS / "sources/open-swe-traces").rglob("*.parquet")):
        source_entries.append(
            src_entry("open-swe-traces", p.relative_to(ARTIFACTS).as_posix(), 3000)
        )
    # Balance Terminal-Corpus across SWE, code, and all 26 synthetic skills (~130K offered)
    for p in sorted((ARTIFACTS / "sources/nemotron-terminal").rglob("*.parquet")):
        rel = p.relative_to(ARTIFACTS).as_posix()
        lim = 20000 if "dataset_adapters/" in rel else 4000
        source_entries.append(src_entry("nemotron-terminal", rel, lim))

    # 5. Modern Long Documents + Structured Extraction (~120K offered -> need 50K docs + 20K structured)
    source_entries.extend(
        [
            src_entry("common-pile-news", "sources/common-pile-news/news-dolma-0000.json.gz", 32000),
            src_entry("common-pile-arxiv", "sources/common-pile-arxiv/arxiv-papers-0000.json.gz", 18000),
            src_entry("common-pile-arxiv", "sources/common-pile-arxiv/arxiv-papers-0001.json.gz", 18000),
            src_entry("common-pile-pes2o", "sources/common-pile-pes2o/peS2o-0000.json.gz", 18000),
            src_entry("common-pile-pes2o", "sources/common-pile-pes2o/peS2o-0001.json.gz", 18000),
            src_entry("govreport", "overnight-1226/sources/govreport/train-00001-of-00002.parquet", 9000),
            src_entry("qasper", "overnight-1226/sources/qasper/train.tgz", 2000),
            src_entry("pg19", "overnight-1226/sources/pg19/train-00012-of-00023-78d820574bddc6bb.parquet", 1500),
        ]
    )

    # 6. Multilingual (~70K offered -> need 40K)
    source_entries.append(
        src_entry("aya", "overnight-1226/sources/aya/train-00000-of-00001.parquet", 70000)
    )

    # 7. Tools (~80K+ unique tool schemas offered -> need 40K)
    source_entries.extend(
        [
            src_entry("toolace-multiturn", "overnight-1226/sources/toolace/data.json", 12000),
            src_entry("hermes", "overnight-1226/sources/hermes/func-calling-singleturn.json", 5000),
            src_entry("nemotron-agentic", "sources/nemotron-agentic/data/interactive_agent.jsonl", 5000),
            src_entry("nemotron-agentic", "sources/nemotron-agentic/data/tool_calling.jsonl", 95000),
        ]
    )
    for p in sorted((ARTIFACTS / "sources/toucan-1.5m").rglob("*.parquet")):
        rel = p.relative_to(ARTIFACTS).as_posix()
        lim = 12000 if "/SFT/" in rel else 5000
        source_entries.append(src_entry("toucan", rel, lim))

    spec = {
        "schema": "retrain-bank-v2",
        "target": file_ref(ARTIFACTS / "models/qwen35-4b-mtp-nvfp4.gguf", ARTIFACTS),
        "tokenizer": file_ref(ARTIFACTS / "runtime-v15/helpers/bin/binary-tokenize", ARTIFACTS),
        "seed": 13001,
        "sources": source_entries,
        "exclusions": [
            file_ref(ARTIFACTS / "split-audit-1227/train-exclusions.json", ARTIFACTS),
            file_ref(ARTIFACTS / "suite13/exclusions.json", ARTIFACTS),
            file_ref(ARTIFACTS / "suite13-428-v2-ready/exclusions.json", ARTIFACTS),
        ],
        "gate": [
            file_ref(ARTIFACTS / "update-gate/frozen/gate-texts.jsonl", ARTIFACTS),
            file_ref(ARTIFACTS / "overnight-1226/protection/text.jsonl", ARTIFACTS),
            file_ref(ARTIFACTS / "overnight-1226/frozen-original/text.jsonl", ARTIFACTS),
            file_ref(ARTIFACTS / "overnight-1226/bank1/extra.jsonl", ARTIFACTS),
            file_ref(ARTIFACTS / "suite13/texts.jsonl", ARTIFACTS),
            file_ref(ARTIFACTS / "suite13-428-v2-ready/texts.jsonl", ARTIFACTS),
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
    return write_json(SPEC_PATH, spec)


def main() -> None:
    t0 = time.monotonic()
    spec = build_spec()
    print(f"Wrote spec with {len(json.loads(spec.read_text())['sources'])} source shards -> {spec}", flush=True)
    summary = select_production_bank(spec, OUT)
    print(
        f"Built 500K bank in {time.monotonic() - t0:.1f}s: train={summary['train']}, "
        f"calibration={summary['calibration']}, stages={summary['stages']}, "
        f"thinking={summary['thinking']}, sampled={summary['sampled']}",
        flush=True,
    )
    print("Cells:", json.dumps(summary["cells"], indent=2), flush=True)
    print("Rejected:", json.dumps(summary["rejected"], indent=2), flush=True)

    t1 = time.monotonic()
    stage_files_100k = [OUT / f"stages/stage-{i:03d}.jsonl" for i in range(100)]
    audit_100k = audit_bank(stage_files_100k, OUT / "audit-100k.json", strict_13=True)
    print(f"100K prefix audit ({time.monotonic() - t1:.1f}s): status={audit_100k['status']}", flush=True)

    t2 = time.monotonic()
    audit_500k = audit_bank(OUT, OUT / "audit-500k.json", strict_13=True)
    print(f"500K full audit ({time.monotonic() - t2:.1f}s): status={audit_500k['status']}", flush=True)
    print("BANK_500K_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
