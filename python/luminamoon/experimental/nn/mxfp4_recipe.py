"""Full MXFP4 training recipe: Random Hadamard Transform + 2D-block + 3D Weyl-Kronecker SR."""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .._warnings import warn_experimental
from ._mxfp4_kernels import mxfp4_quantize_1d
from .fp4_2d import quantize_fp4_2d_block
from .hadamard import hadamard_transform


def _make_rademacher_signs(block_size: int, seed: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    bits = torch.randint(0, 2, (block_size,), generator=gen, dtype=torch.int64)
    signs = (bits * 2 - 1).to(dtype=dtype)
    return signs.to(device=device)


def random_hadamard_transform(
    x: torch.Tensor,
    *,
    block_size: int = 16,
    signs: Optional[torch.Tensor] = None,
    seed: int = 0,
    inverse: bool = False,
) -> torch.Tensor:
    """Applies orthonormal Random Hadamard Transform `R(x) = H_B(x * s)` along the last dimension.

    Because `H_B` is symmetric orthogonal (`H_B^T = H_B`) and `s in {-1, +1}^B`, `R^T R = I`,
    so `(X R)(W R)^T = X W^T` while spreading structured channel outliers uniformly across blocks.
    """
    if block_size < 2 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of two >= 2, got {block_size}.")
    if x.ndim == 0 or x.shape[-1] % block_size != 0:
        raise ValueError(f"Last dim {x.shape[-1] if x.ndim > 0 else 0} must be divisible by block_size={block_size}.")
    if x.numel() == 0:
        return x.clone()

    s = signs if signs is not None else _make_rademacher_signs(block_size, seed, x.device, x.dtype)
    if s.shape != (block_size,):
        raise ValueError(f"Expected signs shape ({block_size},), got {tuple(s.shape)}.")
    s_view = s.to(device=x.device, dtype=x.dtype)
    n_blk = x.shape[-1] // block_size

    if not inverse:
        x_signed = (x.reshape(*x.shape[:-1], n_blk, block_size) * s_view).reshape(x.shape)
        return hadamard_transform(x_signed, block_size=block_size, warn=False)
    y = hadamard_transform(x, block_size=block_size, warn=False)
    return (y.reshape(*y.shape[:-1], n_blk, block_size) * s_view).reshape(x.shape)


def quantize_mxfp4(
    x: torch.Tensor,
    *,
    block_size: int = 32,
    stochastic: bool = False,
    step: int = 0,
) -> torch.Tensor:
    """Quantizes `x` along the last dimension using OCP MXFP4 (E8M0 block scale + FP4 E2M1)."""
    return mxfp4_quantize_1d(x, block_size=block_size, stochastic=stochastic, step=step)


class _MXFP4LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        signs: Optional[torch.Tensor],
        rht_block_size: int,
        fp4_block_size: int,
        stochastic_backward: bool,
        step: int,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        use_rht = signs is not None and x.shape[-1] % rht_block_size == 0

        if use_rht:
            x_rot = random_hadamard_transform(x, block_size=rht_block_size, signs=signs)
            w_rot = random_hadamard_transform(weight, block_size=rht_block_size, signs=signs)
        else:
            x_rot = x
            w_rot = weight

        # Forward: RTN MXFP4 on activations (1D block) and weights (2D transposition-invariant block).
        x_q = mxfp4_quantize_1d(x_rot, block_size=fp4_block_size, stochastic=False)
        w_q = quantize_fp4_2d_block(w_rot, block_size=fp4_block_size, stochastic=False)

        use_lp = x.is_cuda and orig_dtype in (torch.float16, torch.bfloat16)
        if use_lp:
            w_mm = w_q.clamp(-65504.0, 65504.0).to(orig_dtype) if orig_dtype == torch.float16 else w_q.to(orig_dtype)
            b_mm = bias.to(orig_dtype) if bias is not None else None
            out = F.linear(x_q, w_mm, b_mm)
        else:
            b32 = bias.to(torch.float32) if bias is not None else None
            out = F.linear(x_q.to(torch.float32), w_q.to(torch.float32), b32)
            if orig_dtype == torch.float16:
                out = out.clamp(-65504.0, 65504.0)
            out = out.to(orig_dtype)

        ctx.save_for_backward(x, weight, w_q if not use_rht else weight)
        ctx.signs = signs
        ctx.use_rht = use_rht
        ctx.rht_block_size = rht_block_size
        ctx.fp4_block_size = fp4_block_size
        ctx.stochastic_backward = stochastic_backward
        ctx.step = step
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.orig_dtype = orig_dtype
        ctx.weight_dtype = weight.dtype
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
        grad_out: torch.Tensor = grad_outputs[0]
        x, weight, w_q_saved = ctx.saved_tensors
        orig_dtype = ctx.orig_dtype
        fp4_bs = ctx.fp4_block_size
        sr = ctx.stochastic_backward
        step = ctx.step

        # Backward uses unbiased 3D Weyl-Kronecker SR on grad_output (dX and dW).
        dy_q = mxfp4_quantize_1d(grad_out, block_size=fp4_bs, stochastic=sr, step=step)
        w_q = w_q_saved if not ctx.use_rht else quantize_fp4_2d_block(weight, block_size=fp4_bs, stochastic=False)

        use_lp = x.is_cuda and orig_dtype in (torch.float16, torch.bfloat16)
        if use_lp:
            w_mm = w_q.clamp(-65504.0, 65504.0).to(orig_dtype) if orig_dtype == torch.float16 else w_q.to(orig_dtype)
            dy_mm = dy_q.to(orig_dtype)
            grad_x = torch.matmul(dy_mm, w_mm)
            dy_2d = dy_mm.reshape(-1, dy_mm.shape[-1])
            x_2d = x.reshape(-1, x.shape[-1]).to(orig_dtype)
            grad_w = torch.matmul(dy_2d.transpose(0, 1), x_2d).to(ctx.weight_dtype)
            grad_b = dy_2d.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype) if ctx.has_bias else None
        else:
            dy32 = dy_q.to(torch.float32)
            grad_x = torch.matmul(dy32, w_q.to(torch.float32))
            if orig_dtype == torch.float16:
                grad_x = grad_x.clamp(-65504.0, 65504.0)
            grad_x = grad_x.to(orig_dtype)
            dy_2d = dy32.reshape(-1, dy32.shape[-1])
            x_2d = x.to(torch.float32).reshape(-1, x.shape[-1])
            gw = torch.matmul(dy_2d.transpose(0, 1), x_2d)
            grad_w = (gw.clamp(-65504.0, 65504.0) if ctx.weight_dtype == torch.float16 else gw).to(ctx.weight_dtype)
            if ctx.has_bias:
                gb = dy_2d.sum(dim=0)
                grad_b = (gb.clamp(-65504.0, 65504.0) if ctx.bias_dtype == torch.float16 else gb).to(ctx.bias_dtype)
            else:
                grad_b = None

        return grad_x, grad_w, grad_b, None, None, None, None, None


class MXFP4Linear(nn.Module):
    """Experimental MXFP4 linear layer combining Random Hadamard Transform, 2D-block weight scaling,
    and 3D Weyl-Kronecker stochastic rounding in backward.
    """

    signs: Optional[torch.Tensor]

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        fp4_block_size: int = 32,
        rht_block_size: int = 16,
        use_rht: bool = True,
        stochastic_backward: bool = True,
        seed: int = 0,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        warn: bool = True,
    ) -> None:
        super().__init__()
        warn_experimental("luminamoon.experimental.nn.MXFP4Linear", warn=warn, stacklevel=3)
        if fp4_block_size not in (16, 32):
            raise ValueError(f"fp4_block_size must be 16 or 32, got {fp4_block_size}.")
        if rht_block_size < 2 or (rht_block_size & (rht_block_size - 1)) != 0:
            raise ValueError(f"rht_block_size must be a power of two >= 2, got {rht_block_size}.")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.fp4_block_size = int(fp4_block_size)
        self.rht_block_size = int(rht_block_size)
        self.use_rht = bool(use_rht)
        self.stochastic_backward = bool(stochastic_backward)
        self._sr_step: int = 0

        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.empty((out_features, in_features), **factory_kwargs))
        if bias:
            self.bias: Optional[nn.Parameter] = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)

        if self.use_rht:
            sign_dt = dtype if dtype is not None else torch.float32
            sign_dev = device if device is not None else torch.device("cpu")
            self.register_buffer("signs", _make_rademacher_signs(rht_block_size, seed, sign_dev, sign_dt))
        else:
            self.register_buffer("signs", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(float(self.in_features))
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        step = self._sr_step
        if self.training:
            self._sr_step += 1
        return _MXFP4LinearFn.apply(
            x,
            self.weight,
            self.bias,
            self.signs,
            self.rht_block_size,
            self.fp4_block_size,
            self.stochastic_backward,
            step,
        )


__all__ = ["MXFP4Linear", "quantize_mxfp4", "random_hadamard_transform"]
