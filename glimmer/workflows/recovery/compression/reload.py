from types import FunctionType

import torch

from artifacts.recovery.trainer import dflash2_gguf as gg

from .assets import MASK, OUT, D, V, tables


class MappedTables(torch.overrides.TorchFunctionMode):
    def __init__(self, pair):
        self.addresses = {t.data_ptr() for t in pair}
        self.borrowed = 0
        self.expanded = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            func is torch.Tensor.clone
            and args[0].shape == (V, D)
            and args[0].data_ptr() in self.addresses
        ):
            self.borrowed += 1
            return args[0]
        if func is torch.zeros and args[0] in ((D, 3 * D), (3 * D, D)):
            self.expanded += 1
            return torch.zeros((), **kwargs).expand(args[0])
        return func(*args, **kwargs)


def reload_model(path):
    pair = tables()

    def provide(directory, cfg, mask):
        assert directory == OUT and mask == MASK and cfg.hidden == D and not cfg.tie_word_embeddings
        return pair

    original = gg.reload_dflash2_w1ax
    fn = FunctionType(original.__code__, dict(original.__globals__, _load_target_tables=provide))
    with MappedTables(pair) as mode:
        m, rec = fn(path, OUT, vocab_dtype=torch.bfloat16)
    assert mode.borrowed == 2 and mode.expanded == 15
    return m, dict(rec, mapped_tables=mode.borrowed, expanded_zeros=mode.expanded)
