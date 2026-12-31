#!/usr/bin/env python3
from collections import Counter
import hashlib
import json
from pathlib import Path
from gguf import GGUFReader


def field_val(reader: GGUFReader, key: str):
    f = reader.fields.get(key)
    if f is None:
        return None
    if len(f.data) == 1:
        v = f.parts[f.data[0]]
        if hasattr(v, "tobytes") and f.types[-1].name == "STRING":
            return bytes(v).decode("utf-8", errors="replace")
        if hasattr(v, "item"):
            return v.item()
        return v
    if f.types[-1].name == "STRING":
        return [bytes(f.parts[i]).decode("utf-8", errors="replace") for i in f.data]
    return [f.parts[i].item() if hasattr(f.parts[i], "item") else f.parts[i] for i in f.data]


def audit_gguf(path: Path, expected_sha: str, expected_size: int) -> dict:
    size = path.stat().st_size
    sha = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
    assert size == expected_size, f"{path.name}: size {size} != {expected_size}"
    assert sha == expected_sha, f"{path.name}: sha {sha} != {expected_sha}"

    reader = GGUFReader(str(path), mode="r")
    arch = field_val(reader, "general.architecture")
    meta = {}
    for k in sorted(reader.fields.keys()):
        if k in ("tokenizer.ggml.tokens", "tokenizer.ggml.scores", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"):
            f = reader.fields[k]
            meta[k] = f"<array len={len(f.data)}>"
            continue
        v = field_val(reader, k)
        if k == "tokenizer.chat_template" and isinstance(v, str):
            meta[k] = {
                "len": len(v),
                "sha256": hashlib.sha256(v.encode()).hexdigest(),
                "has_reasoning_effort_map": "reasoning_effort_map" in v,
                "has_atem_tool_calls": "atem:function_calls" in v,
            }
        else:
            meta[k] = v

    tokens_field = reader.fields.get("tokenizer.ggml.tokens")
    special_ids = {}
    if tokens_field is not None:
        want = {
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start|>",
            "<|message|>",
            "<|eot|>",
            "<|eom|>",
            "<|patch|>",
            "<|video|>",
            "<|mask|>",
            "<|dflash_mask|>",
        }
        for idx, part_idx in enumerate(tokens_field.data):
            tok = bytes(tokens_field.parts[part_idx]).decode("utf-8", errors="replace")
            if tok in want or idx in (201818,):
                special_ids[f"{idx}"] = tok

    qcounts = Counter(t.tensor_type.name for t in reader.tensors)
    return {
        "file": path.name,
        "size_bytes": size,
        "sha256": sha,
        "sha256_match": sha == expected_sha,
        "architecture": arch,
        "tensor_count": len(reader.tensors),
        "tensor_types": dict(sorted(qcounts.items())),
        "special_tokens_sample": special_ids,
        "metadata": meta,
    }


def main() -> None:
    pins = json.loads(Path("pins.json").read_text())
    wanted = {
        Path(x["rfilename"]).name: (x["lfs"]["sha256"], x["size"])
        for x in pins["siblings"]
        if x["rfilename"].endswith("IQ3_XXS.gguf") or x["rfilename"].startswith("dflash-")
    }
    out = {}
    for name, (sha, size) in sorted(wanted.items()):
        p = Path(name)
        res = audit_gguf(p, sha, size)
        out[name] = res
        print(f"=== {name} ===")
        print(f"  size={res['size_bytes']} sha256={res['sha256']} match={res['sha256_match']}")
        print(f"  arch={res['architecture']} tensors={res['tensor_count']} types={res['tensor_types']}")
        for k, v in res["metadata"].items():
            if any(
                s in k
                for s in (
                    "block_count",
                    "embedding_length",
                    "feed_forward_length",
                    "head_count",
                    "key_length",
                    "sliding_window",
                    "context_length",
                    "rope.freq_base",
                    "logit_softcap",
                    "output_multiplier",
                    "dflash",
                    "bos_token_id",
                    "eos_token_id",
                    "eot_token_id",
                    "eom_token_id",
                    "tokenizer.ggml.model",
                    "tokenizer.chat_template",
                )
            ):
                print(f"  {k}: {v}")
        if res["special_tokens_sample"]:
            print(f"  special_tokens: {res['special_tokens_sample']}")
    Path("gguf-audit.json").write_text(json.dumps(out, indent=2))
    print("GGUF_AUDIT_OK")


if __name__ == "__main__":
    main()
