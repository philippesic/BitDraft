from dataclasses import replace
from pathlib import Path
import time
import torch
from fixed_width import _PrefixCorpus
from sealed_input import SealedRun
from train_input import Policy
from bitdraft.io import sha256_file
from hashlib import sha256
from importlib.util import spec_from_file_location, module_from_spec
import sys

D = Path(__file__).resolve().parent
spec = spec_from_file_location("stock_input", D.parent / "train-input/train_input.py")
stock = module_from_spec(spec)
sys.modules["stock_input"] = stock
spec.loader.exec_module(stock)
assert not torch.cuda.is_available()
run = SealedRun.open(D.parent / "fast-writer/synthetic/mixed01", "66726708a3b4282ff2cc327f513ce859292a492bb73546dfdb816a0fafb1ef4e")
run.verify_all()
for storage in ("int8", "bf16"):
    for n, depth in ((16, 3), (48, 5)):
        ref = stock.TrainingCorpus(run, stock.Policy(group_windows=n, storage=storage))
        fast = _PrefixCorpus(run, Policy(group_windows=n, storage=storage, reuse_row=True), depth=depth)
        for i in (0, 1, 2, 3, 1, ref.ends[1]-1, ref.ends[1], len(ref)-1):
            t = time.monotonic()
            cap, windows, piece = ref.sample(i)
            u = time.monotonic()
            got, selected, limit = fast.sample(i)
            v = time.monotonic()
            assert torch.equal(got.features, cap.features)
            assert piece == limit and got.tokens == cap.tokens and selected == got.windows
            assert selected == tuple(replace(w, labels=w.labels[:depth]) for w in windows)
            assert got.features[windows[-1].anchor:].count_nonzero() == 0
            print(storage, n, i, len(selected), round(u-t,4), round(v-u,4), sha256(got.features.view(torch.uint8).numpy()).hexdigest())
            del got, cap
print("cache parity passed")
