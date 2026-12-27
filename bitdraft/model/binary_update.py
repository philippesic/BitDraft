from collections.abc import Callable
from typing import cast

import torch
from torch import Tensor
from torch.autograd.function import FunctionCtx
from torch.autograd.graph import saved_tensors_hooks
from torch.nn import functional

Packed = tuple[bool, Tensor, int]


class BoundedSign(torch.autograd.Function):
    @staticmethod
    def forward(ctx: FunctionCtx, value: Tensor) -> Tensor:
        return torch.where(value >= 0, 1.0, -1.0)

    @staticmethod
    def backward(ctx: FunctionCtx, gradient: Tensor) -> Tensor:
        return gradient


def binary_counts() -> dict[str, int]:
    return dict.fromkeys(
        ("sign", "cache", "checks", "tf32_calls", "packs", "recomputed", "adam", "clamps"), 0
    )


class BinaryUpdate:
    def __init__(self, masters: list[Tensor], recompute: bool, counts: dict[str, int]) -> None:
        if not masters or any(p.dtype != torch.float32 or p.ndim != 2 for p in masters):
            raise ValueError("guarded updates require F32 binary sign masters")
        self.masters = masters
        self.recompute = recompute
        self.counts = counts
        self.checks: list[Tensor] = []
        self.refresh()

    def refresh(self) -> None:
        if not bool(torch.stack([p.detach().abs().amax() <= 1 for p in self.masters]).all()):
            raise ValueError("sign master outside [-1,1]")
        self._remember_versions()

    def _remember_versions(self) -> None:
        self.versions = {id(p): p._version for p in self.masters}

    def begin(self) -> None:
        self.checks.clear()
        device = self.masters[0].device.type
        if torch.is_autocast_enabled(device) or torch.get_default_dtype() != torch.float32:
            raise ValueError("guarded updates require F32 arithmetic")
        if device == "cuda":
            precision = torch.backends.cuda.matmul.fp32_precision
            if precision != "ieee" and not (
                precision == "none"
                and getattr(torch.backends, "fp32_precision", None) in ("none", "ieee")
            ):
                raise ValueError("guarded updates require IEEE surrogate matmul")

    def verify(self) -> None:
        if any(self.versions[id(p)] != p._version for p in self.masters):
            raise ValueError("sign master changed during update")
        if not self.checks or not bool(torch.stack(self.checks).all()):
            raise ValueError("nonfinite cache, quantizer input or invalid clipping bound")
        self.counts["checks"] += len(self.checks)
        self.checks.clear()

    def after_clamp(self) -> None:
        self._remember_versions()
        self.counts["clamps"] += 1
        self.counts["adam"] += 1

    def signs(self, master: Tensor, maximum: int) -> Tensor:
        if self.versions.get(id(master)) != master._version:
            raise ValueError("sign master changed outside update")
        if master.dtype != torch.float32 or maximum * master.shape[1] >= 2**24:
            raise ValueError("unsupported integer projection")
        self.counts["sign"] += 1
        return cast(Callable[[Tensor], Tensor], BoundedSign.apply)(master)

    def native_dot(self, codes: Tensor, signs: Tensor) -> Tensor:
        if not codes.is_cuda:
            return functional.linear(codes, signs)
        # Only the bounded integer dot is exact with TF32 inputs and F32 accumulation.
        matmul = torch.backends.cuda.matmul
        previous = matmul.fp32_precision
        try:
            matmul.fp32_precision = "tf32"
            if matmul.fp32_precision != "tf32":
                raise ValueError("TF32 not enabled")
            result = functional.linear(codes, signs)
            self.counts["tf32_calls"] += 1
            return result
        finally:
            matmul.fp32_precision = previous

    def surrogate_dot(self, values: Tensor, signs: Tensor, master: Tensor) -> Tensor:
        if not self.recompute:
            return functional.linear(values, signs)
        key = signs.data_ptr()
        expected = signs.t().shape, signs.t().stride()

        def pack(value: Tensor) -> Packed:
            replace = value.data_ptr() == key
            if replace:
                if (value.shape, value.stride()) != expected or value.dtype != torch.float32:
                    raise ValueError("unexpected sign operand")
                self.counts["packs"] += 1
                value = master
            return replace, value.detach(), value._version

        def unpack(payload: Packed) -> Tensor:
            replace, tensor, version = payload
            if tensor._version != version:
                raise ValueError("rematerialized operand changed")
            if replace:
                self.counts["recomputed"] += 1
                return torch.where(tensor >= 0, 1.0, -1.0).t()
            return tensor

        with saved_tensors_hooks(pack, unpack):
            return functional.linear(values, signs)
