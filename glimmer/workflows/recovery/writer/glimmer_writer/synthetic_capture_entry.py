#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

WRITER_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = WRITER_ROOT.parents[2]
for p in (str(REPO_ROOT), str(WRITER_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from glimmer_writer.synthetic import run_synthetic_capture_worker

if __name__ == "__main__":
    raise SystemExit(run_synthetic_capture_worker(sys.argv[1:]))
