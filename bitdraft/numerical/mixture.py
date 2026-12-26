from bitdraft.contracts import record, sequence, string
from bitdraft.data import Artifact, CaptureRow, Dataset
from bitdraft.index import IndexReader
from bitdraft.intent import Intent
from bitdraft.numerical.corpus import Corpus, fusion_sha256
from bitdraft.records import artifact, identity, read


def mixture(
    manifest: Artifact, seed: int, byte_budget: int, hidden: int, fused: bool = False
) -> Dataset:
    manifest.verify()
    raw = read(manifest.path)
    fusion: str | None = None
    if fused:
        if (
            set(raw) != {"schema", "target_sha256", "fusion", "source", "components"}
            or raw["schema"] != "fused-mixture-v1"
        ):
            raise ValueError("fused input requires a fused-mixture-v1 manifest")
        fusion = fusion_sha256(record(raw["fusion"]))
    elif (
        set(raw) != {"schema", "target_sha256", "components"}
        or raw["schema"] != "corpus-mixture-v1"
    ):
        raise ValueError("unsupported corpus mixture")
    components = sequence(raw["components"])
    if not 2 <= len(components) <= 8:
        raise ValueError("mixture requires two to eight explicit components")
    target = string(raw["target_sha256"])
    rows: list[CaptureRow] = []
    protected: set[str] = {"heldout24"}
    prior_names: set[str] = set()
    prior_families: set[str] = set()
    prefixes: set[str] = set()
    metadata_bytes = manifest.size * 16
    for value in components:
        component = record(value)
        if set(component) != {"kind", "source"}:
            raise ValueError("unsupported corpus mixture component")
        ref = artifact(component["source"], manifest.path.parent)
        ref.verify()
        if (component["kind"] == "fused-corpus-v1") != fused:
            raise ValueError("fused mixtures contain only fused-corpus-v1 components")
        if component["kind"] == "fused-corpus-v1":
            corpus_raw = read(ref.path, 64 * 1024 * 1024)
            if any(record(row)["role"] != "train" for row in sequence(corpus_raw["records"])):
                raise ValueError("mixture components must contain TRAIN records only")
            corpus = Corpus(ref, seed, byte_budget, hidden, fused=True)
            if corpus.fusion != fusion:
                raise ValueError("mixture component fusion table identities differ")
            selected = corpus.rows
            protected.update(string(v) for v in sequence(corpus_raw["protected"]))
            metadata_bytes += ref.size * 16 + corpus.count * 40
            observed_target = corpus.target
        elif component["kind"] == "index-intent":
            intent = Intent.load(ref.path)
            if intent.index_spec is None or "corpus_format" in intent.raw:
                raise ValueError("index component requires a direct retained-index intent")
            dataset = IndexReader(intent.corpus, intent.index_spec, byte_budget).load()
            selected = dataset.rows
            protected.update(dataset.protected)
            metadata_bytes += dataset.metadata_bytes
            observed_target = dataset.target
        elif component["kind"] == "corpus-v1":
            corpus_raw = read(ref.path, 64 * 1024 * 1024)
            if any(record(row)["role"] != "train" for row in sequence(corpus_raw["records"])):
                raise ValueError("mixture components must contain TRAIN records only")
            corpus = Corpus(ref, seed, byte_budget, hidden)
            selected = corpus.rows
            protected.update(string(v) for v in sequence(corpus_raw["protected"]))
            metadata_bytes += ref.size * 16 + corpus.count * 40
            observed_target = corpus.target
        else:
            raise ValueError("unknown mixture component kind")
        if observed_target != target:
            raise ValueError("mixture target identities differ")
        current_names: set[str] = set()
        current_families: set[str] = set()
        current_prefixes: set[str] = set()
        for row in selected:
            current_names.update((row.prompt.identity.strip(), row.prompt.group.strip()))
            for raw_alias in row.prompt.aliases:
                alias = raw_alias.strip()
                if row.prompt.family_alias(alias):
                    current_families.add(alias)
                else:
                    current_names.add(alias)
            metadata = read(row.capture.metadata.path)
            prompt_count = metadata["prompt_tokens"]
            if type(prompt_count) is not int:
                raise ValueError("integer prompt length required")
            prefix = identity({"tokens": sequence(metadata["input_tokens"])[:prompt_count]})
            current_prefixes.add(prefix)
        if (
            current_names & prior_names
            or current_names & prior_families
            or current_families & prior_names
            or current_prefixes & prefixes
        ):
            raise ValueError(
                "duplicate source identity or tokenized prompt across mixture components"
            )
        prior_families.update(current_families)
        prior_names.update(current_names)
        prefixes.update(current_prefixes)
        rows.extend(selected)
    if prefixes & {name.strip() for name in protected}:
        raise ValueError("protected tokenized prompt in mixture")
    return Dataset(manifest, target, tuple(rows), frozenset(protected), metadata_bytes, fusion)
