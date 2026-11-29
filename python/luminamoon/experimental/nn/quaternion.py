from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .._warnings import warn_experimental


def quaternion_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    warn: bool = False,
) -> torch.Tensor:
    """Zero-materialization Hamilton product linear layer.

    Args:
        x: Input tensor of shape ``(..., in_features)`` with ``in_features % 4 == 0``.
        weight: Packed quaternion weights of shape ``(4, out_features // 4, in_features // 4)``.
        bias: Optional bias of shape ``(out_features,)``.
    """
    if warn:
        warn_experimental("luminamoon.experimental.nn.quaternion_linear", stacklevel=3)

    if weight.ndim != 3 or weight.shape[0] != 4:
        raise ValueError(f"weight must have shape (4, out//4, in//4), got {tuple(weight.shape)}.")
    if x.shape[-1] % 4 != 0:
        raise ValueError(f"Last dimension of x must be divisible by 4, got {x.shape[-1]}.")
    if x.shape[-1] // 4 != weight.shape[2]:
        raise ValueError(
            f"Input quarter-dim ({x.shape[-1] // 4}) does not match weight in-dim ({weight.shape[2]})."
        )

    xr, xi, xj, xk = x.chunk(4, dim=-1)
    wr, wi, wj, wk = weight[0], weight[1], weight[2], weight[3]

    yr = F.linear(xr, wr) - F.linear(xi, wi) - F.linear(xj, wj) - F.linear(xk, wk)
    yi = F.linear(xr, wi) + F.linear(xi, wr) + F.linear(xj, wk) - F.linear(xk, wj)
    yj = F.linear(xr, wj) - F.linear(xi, wk) + F.linear(xj, wr) + F.linear(xk, wi)
    yk = F.linear(xr, wk) + F.linear(xi, wj) - F.linear(xj, wi) + F.linear(xk, wr)

    out = torch.cat((yr, yi, yj, yk), dim=-1)
    if bias is not None:
        out = out + bias
    return out


class QuaternionLinear(nn.Module):
    """Experimental standalone quaternion linear primitive (4x fewer weight parameters)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        *,
        warn: bool = True,
    ) -> None:
        super().__init__()
        warn_experimental(
            "luminamoon.experimental.nn.QuaternionLinear",
            "Eager PyTorch path; packed Triton grouped GEMM is planned for later evaluation.",
            warn=warn,
            stacklevel=3,
        )
        if in_features <= 0 or in_features % 4 != 0:
            raise ValueError(f"in_features must be a positive multiple of 4, got {in_features}.")
        if out_features <= 0 or out_features % 4 != 0:
            raise ValueError(f"out_features must be a positive multiple of 4, got {out_features}.")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(
            torch.empty((4, out_features // 4, in_features // 4), **factory_kwargs)
        )
        if bias:
            self.bias: Optional[nn.Parameter] = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Match output variance of a standard dense linear layer with fan_in = in_features.
        std = 1.0 / math.sqrt(float(self.in_features))
        nn.init.normal_(self.weight, mean=0.0, std=std)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return quaternion_linear(x, self.weight, self.bias, warn=False)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


__all__ = ["QuaternionLinear", "quaternion_linear"]
