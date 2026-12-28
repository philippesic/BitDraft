import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from bitdraft.eval.metrics import native_counts, signature, verify_completion
from bitdraft.eval.verifier import mapped_files
from bitdraft.io import Record, read_json, record, resolve_ref, sequence, string, write_json
from bitdraft.runtime.server import launch_server, port_number, request, server_argv

PAIRS = ((1, 2), (5, 6), (7, 8), (11, 12), (15, 16), (17, 18))


def run(study: Path, bins: Path, out: Path, top_k: bool) -> None:
    spec = read_json(study / "reference.json")
    arms = {string(record(a)["name"]): record(a)["drafter"] for a in sequence(spec["arms"])}
    target = resolve_ref(spec["target"], study, verify=True)
    stock = resolve_ref(arms["stock"], study, verify=True)
    source = study / "reference"
    port = port_number()
    args = server_argv(bins / "llama-server", target, port, 32768, stock, slots=2)
    args += ["--cont-batching", "--no-kv-unified", "--spec-draft-shortlist-request-rows", "2048"]
    args[args.index("-lv") + 1] = "5"
    if top_k:
        args[args.index("--spec-draft-p-min") + 1] = "0.000001"
    os.environ.update(BITDRAFT_PREFILL="1", BITDRAFT_VECTOR="1", BITDRAFT_BATCH_TRACE="1")
    out.mkdir(parents=True)
    write_json(out / "argv.json", args)
    log = out / "server.log"
    errors = []
    with launch_server(args, bins, log, port), ThreadPoolExecutor(max_workers=2) as pool:
        mapped = mapped_files((out / "library-maps.txt").read_bytes())
        for lib in sequence(spec["libraries"]):
            assert (bins / Path(string(record(lib)["path"])).name).resolve() in mapped

        def wave(name: str, slots: list[tuple[int, int]]) -> None:
            barrier = Barrier(len(slots))

            def complete(item: tuple[int, int]) -> tuple[Record, Record]:
                slot, case = item
                query = read_json(source / "0-0-stock" / f"{case}-request.json")
                assert query == read_json(source / "0-0-target" / f"{case}-request.json")
                query["id_slot"] = slot
                barrier.wait(timeout=10)
                return query, request(port, "completion", query, timeout=90)

            for (slot, case), (query, response) in zip(
                slots, pool.map(complete, slots), strict=True
            ):
                write_json(out / f"{name}-{case}-{slot}.json", response)
                ref = read_json(source / "0-0-target" / f"{case}-response.json")
                draft = read_json(source / "0-0-stock" / f"{case}-response.json")
                assert response["id_slot"] == slot
                assert signature(response) == signature(ref) == signature(draft)
                counts = verify_completion(response, query, True, "draft-dflash")
                expected = native_counts(draft, True)
                if counts != expected:
                    errors.append((name, case, slot, counts, expected))

        for x, y in PAIRS:
            for slot in range(2):
                for case in (x, y):
                    wave("alone", [(slot, case)])
            wave("paired", [(0, x), (1, y)])
            wave("paired", [(0, y), (1, x)])

    assert read_json(out / "release.json") == {"reaped": True, "returncode": 0}
    text = log.read_text(errors="replace")
    assert "BHYB 8 2 4 " in text and "backend offload failed" not in text
    for slot in range(2):
        assert f"set_sampler: seq_id = {slot}, sampler = 0x" in text
    if not top_k:
        assert "Backend sampler selected token:" in text
    write_json(out / "mismatches.json", errors)
    print(f"{len(errors)} draft count mismatches in {8 * len(PAIRS)} requests")
    if errors:
        raise ValueError(f"first mismatch {errors[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("bins", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--top-k", action="store_true")
    args = parser.parse_args()
    run(args.study, args.bins.resolve(), args.out, args.top_k)
