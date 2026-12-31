import sys

import inputs
from main import local
from prompts import require
from qualify import compare

from bitdraft.io import read_json, sha256_file

sys.path.insert(0, str(inputs.HERE.parent / "train-input"))
from sealed_input import SealedRun


def verify(name):
    folder = inputs.HERE / "synthetic" / local(name)
    spec = read_json(folder / "specification.json")
    runtime = spec["runtime"].copy()
    fixture = runtime.pop("fixture")
    require(runtime == inputs.runtime(), "writer dependency drift")
    require(sha256_file(inputs.HERE / "fixtures.py") == fixture["sha256"], "fixture drift")
    seal = sha256_file(folder / "complete.json")
    run = SealedRun.open(folder, seal)
    run.verify_all()
    if fixture["suite"] == "short":
        compare(folder, run.kind)
    print(
        "sealed reader verified",
        name,
        run.kind,
        seal,
        len(run.rows),
        sum(row.length for row in run.rows),
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        verify(name)
