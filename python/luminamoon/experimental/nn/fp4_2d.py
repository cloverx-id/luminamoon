from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .._quant_common import _get_grid
from .._warnings import warn_experimental
from ._exp_quant_kernels import triton_quantize_fp4_2d_block


def quantize_fp4_2d_block(
    weight: torch.Tensor,
    block_size: int = 32,
    *,
    stochastic: bool = False,
) -> torch.Tensor:
    """Transposition-invariant 2D square block-scaled FP4 E2M1 quantization.

    Uses square ``(block_size, block_size)`` tiles with shared E8M0 power-of-two scales
    so ``quantize_fp4_2d_block(W).T == quantize_fp4_2d_block(W.T)`` when ``stochastic=False``.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}.")
    if weight.ndim != 2:
        raise ValueError(f"quantize_fp4_2d_block requires a 2D tensor, got shape {tuple(weight.shape)}.")
    rows, cols = weight.shape
    if rows == 0 or cols == 0:
        return weight.to(torch.float32)
    if not stochastic and weight.is_cuda:
        fused = triton_quantize_fp4_2d_block(weight, block_size=block_size)
        if fused is not None:
            return fused
    if not stochastic and weight.device.type == "cpu":
        from luminamoon.nn._simd_ops import _cpu_quantize_fp4_2d
        fused = _cpu_quantize_fp4_2d(weight, block_size)
        if fused is not None:
            return fused
    w32 = weight.to(torch.float32)

    pad_r = (-rows) % block_size
    pad_c = (-cols) % block_size
    if pad_r or pad_c:
        w_pad = F.pad(w32, (0, pad_c, 0, pad_r))
    else:
        w_pad = w32

    tr = w_pad.shape[0] // block_size
    tc = w_pad.shape[1] // block_size
    tiles = w_pad.reshape(tr, block_size, tc, block_size).permute(0, 2, 1, 3).contiguous()

    grid = _get_grid("fp4", weight.device)
    max_grid = float(grid[-1].item())
    finite_abs = torch.where(torch.isfinite(tiles), tiles.abs(), torch.zeros_like(tiles))
    max_abs = finite_abs.amax(dim=(-2, -1), keepdim=True)
    safe_max = torch.clamp(max_abs, min=1e-38)
    exp = torch.ceil(torch.log2(safe_max / max_grid)).clamp(-126.0, 127.0)
    scale = torch.where(max_abs > 0.0, torch.pow(2.0, exp), torch.ones_like(max_abs))

    scaled = tiles / scale
    sgn = torch.where(scaled < 0.0, -1.0, 1.0)
    mag = scaled.abs().clamp(0.0, max_grid)

    idx_hi = torch.searchsorted(grid, mag, right=True).clamp(1, int(grid.numel()) - 1)
    idx_lo = idx_hi - 1
    lo = grid[idx_lo]
    hi = grid[idx_hi]
    frac = ((mag - lo) / (hi - lo).clamp(min=1e-38)).clamp(0.0, 1.0)
    if stochastic:
        q_mag = torch.where(torch.rand_like(frac) < frac, hi, lo)
    else:
        q_mag = torch.where(frac >= 0.5, hi, lo)

    f32_max = torch.finfo(torch.float32).max
    q_finite = (sgn * q_mag * scale).clamp(-f32_max, f32_max)
    q_tiles = torch.where(torch.isnan(tiles), tiles, q_finite)
    out = q_tiles.permute(0, 2, 1, 3).reshape(tr * block_size, tc * block_size)
    return out[:rows, :cols]


class _FP42DLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        block_size: int,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        w_q = quantize_fp4_2d_block(weight, block_size=block_size, stochastic=False)
        use_lp = x.is_cuda and orig_dtype in (torch.float16, torch.bfloat16)
        if use_lp:
            if orig_dtype == torch.float16:
                f16_max = torch.finfo(torch.float16).max
                w_mm = w_q.clamp(-f16_max, f16_max).to(orig_dtype)
            else:
                w_mm = w_q.to(orig_dtype)
            b_mm = bias.to(orig_dtype) if bias is not None else None
            out = F.linear(x, w_mm, b_mm)
            ctx.save_for_backward(x, w_mm)
        else:
            x32 = x.to(torch.float32)
            b32 = bias.to(torch.float32) if bias is not None else None
            out = F.linear(x32, w_q, b32)
            ctx.save_for_backward(x, w_q)
            if orig_dtype == torch.float16:
                out = torch.clamp(out, -65504.0, 65504.0)
            out = out.to(orig_dtype)
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.orig_dtype = orig_dtype
        ctx.weight_dtype = weight.dtype
        ctx.use_lp = use_lp
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        x, w_q = ctx.saved_tensors
        # Because w_q is 2D square-block quantized, w_q.T matches Q_2D(W.T) exactly.
        if ctx.use_lp:
            dy = grad_output if grad_output.dtype == x.dtype else grad_output.to(x.dtype)
            grad_x = torch.matmul(dy, w_q)
            dy_2d = dy.reshape(-1, dy.shape[-1])
            x_2d = x.reshape(-1, x.shape[-1])
            grad_w = torch.matmul(dy_2d.transpose(0, 1), x_2d).to(ctx.weight_dtype)
            grad_b = dy_2d.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype) if ctx.bias_dtype is not None else None
            return grad_x, grad_w, grad_b, None
        dy32 = grad_output.to(torch.float32)
        gx = torch.matmul(dy32, w_q)
        grad_x = (torch.clamp(gx, -65504.0, 65504.0) if x.dtype == torch.float16 else gx).to(x.dtype)
        dy_2d = dy32.reshape(-1, dy32.shape[-1])
        x_2d = x.to(torch.float32).reshape(-1, x.shape[-1])
        gw = torch.matmul(dy_2d.transpose(0, 1), x_2d)
        grad_w = (torch.clamp(gw, -65504.0, 65504.0) if ctx.weight_dtype == torch.float16 else gw).to(ctx.weight_dtype)
        if ctx.bias_dtype is not None:
            gb = dy_2d.sum(dim=0)
            grad_b = (torch.clamp(gb, -65504.0, 65504.0) if ctx.bias_dtype == torch.float16 else gb).to(ctx.bias_dtype)
        else:
            grad_b = None
        return grad_x, grad_w, grad_b, None


class FP4TranspositionInvariantLinear(nn.Module):
    """Experimental linear layer using 2D 32x32 transposition-invariant FP4 weight scaling."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        block_size: int = 32,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        warn: bool = True,
    ) -> None:
        super().__init__()
        warn_experimental("luminamoon.experimental.nn.FP4TranspositionInvariantLinear", warn=warn, stacklevel=3)
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}.")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.block_size = int(block_size)
        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.empty((out_features, in_features), **factory_kwargs))
        if bias:
            self.bias: Optional[nn.Parameter] = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(float(self.in_features))
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _FP42DLinearFn.apply(x, self.weight, self.bias, self.block_size)


__all__ = ["FP4TranspositionInvariantLinear", "quantize_fp4_2d_block"]
