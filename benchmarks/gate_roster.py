from bitdraft.contracts import Record, record, string

DEFINITION = "92eb558ca38acb51e5f6b4b3edc6fa2296324f910ae05fae060237b50d2dc3c8"
STOCK = "83586a63eab58b4ef9dd1d72de667738fcedb289e97d98d01d8df66f23df610f"
WORKLOADS = {
    "general-0": "afee0c07a0a0815c3e09ec9ddf79ea7013070d96e2e7b2193b638c1c851f7843",
    "general-1": "b1746e3f79b6be2c4143d87da17012f6b4257f8b776fc1036ea34d59275ccf17",
    "agentic-replay": "96304b4ead89844ab4fa60a1d3a2ee971b09322e37690e0c4c86852b9d593503",
    "held-out-convention": "1599f39f223b0132efd947e9d80629f6c3e1617be07adf66cbb37d8306b42a57",
    "long-input": "6395641e4d903e0ce153fd4bf6cbc619ccaa22e270dfb7bb0558d44bd0887bac",
    "sampled": "d627fdb67c36e5992f4cadc6c2a2e2bd67ebb23a96a4a433c29adbac5f9c93b6",
    "thinking-on": "ddd3fff72a90508e590a39bbc93d65cdc6121c5c9ed3786cfb9c5720a4213218",
    "tool-calls": "2725c249e8b05d3bd220b274052531056f10f3bf53879a937f3a9fbf602ec1fa",
}


def balanced_general(tasks: list[Record]) -> list[Record]:
    return tasks[::2] + tasks[1::2]


def require_roster(manifest: Record, definition: Record) -> None:
    hashes = {
        name: string(record(ref)["sha256"]) for name, ref in record(manifest["workloads"]).items()
    }
    if (
        definition["sha256"] != DEFINITION
        or manifest.get("schema") != "release-gate-prepared-v2"
        or hashes != WORKLOADS
    ):
        raise ValueError("expected frozen balanced gate roster and definition")
