"""Fused SM-agnostic Triton kernels for Hamilton 4x4 quaternion weight expansion and gradient fold."""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Optional

import torch

from luminamoon.nn.kernels._base import (
    HAS_TRITON,
    _dev_idx,
    _int_spec,
    _launch_ck_direct,
    _ptr_aligned,
    _store_ck,
    tl,
    triton,
)

_QUAT_CK_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

if TYPE_CHECKING:
    _hamilton_expand_kernel: Any = None
    _hamilton_fold_grad_kernel: Any = None
elif HAS_TRITON:

    @triton.jit
    def _hamilton_expand_kernel(
        w_ptr,
        out_ptr,
        o4,
        i4,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col_blk = tl.program_id(1).to(tl.int64)
        offs_c = col_blk * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = offs_c < i4

        o4_i64 = tl.full((), o4, tl.int64)
        i4_i64 = tl.full((), i4, tl.int64)
        plane = o4_i64 * i4_i64
        base = row * i4_i64 + offs_c

        wr = tl.load(w_ptr + base, mask=mask, other=0.0)
        wi = tl.load(w_ptr + plane + base, mask=mask, other=0.0)
        wj = tl.load(w_ptr + 2 * plane + base, mask=mask, other=0.0)
        wk = tl.load(w_ptr + 3 * plane + base, mask=mask, other=0.0)

        out_stride = 4 * i4_i64
        r0 = row * out_stride + offs_c
        r1 = (row + o4_i64) * out_stride + offs_c
        r2 = (row + 2 * o4_i64) * out_stride + offs_c
        r3 = (row + 3 * o4_i64) * out_stride + offs_c

        tl.store(out_ptr + r0, wr, mask=mask)
        tl.store(out_ptr + r0 + i4_i64, -wi, mask=mask)
        tl.store(out_ptr + r0 + 2 * i4_i64, -wj, mask=mask)
        tl.store(out_ptr + r0 + 3 * i4_i64, -wk, mask=mask)

        tl.store(out_ptr + r1, wi, mask=mask)
        tl.store(out_ptr + r1 + i4_i64, wr, mask=mask)
        tl.store(out_ptr + r1 + 2 * i4_i64, wk, mask=mask)
        tl.store(out_ptr + r1 + 3 * i4_i64, -wj, mask=mask)

        tl.store(out_ptr + r2, wj, mask=mask)
        tl.store(out_ptr + r2 + i4_i64, -wk, mask=mask)
        tl.store(out_ptr + r2 + 2 * i4_i64, wr, mask=mask)
        tl.store(out_ptr + r2 + 3 * i4_i64, wi, mask=mask)

        tl.store(out_ptr + r3, wk, mask=mask)
        tl.store(out_ptr + r3 + i4_i64, wj, mask=mask)
        tl.store(out_ptr + r3 + 2 * i4_i64, -wi, mask=mask)
        tl.store(out_ptr + r3 + 3 * i4_i64, wr, mask=mask)

    @triton.jit
    def _hamilton_fold_grad_kernel(
        g_ptr,
        out_ptr,
        o4,
        i4,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col_blk = tl.program_id(1).to(tl.int64)
        offs_c = col_blk * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = offs_c < i4

        o4_i64 = tl.full((), o4, tl.int64)
        i4_i64 = tl.full((), i4, tl.int64)
        g_stride = 4 * i4_i64
        r0 = row * g_stride + offs_c
        r1 = (row + o4_i64) * g_stride + offs_c
        r2 = (row + 2 * o4_i64) * g_stride + offs_c
        r3 = (row + 3 * o4_i64) * g_stride + offs_c

        g00 = tl.load(g_ptr + r0, mask=mask, other=0.0).to(tl.float32)
        g01 = tl.load(g_ptr + r0 + i4_i64, mask=mask, other=0.0).to(tl.float32)
        g02 = tl.load(g_ptr + r0 + 2 * i4_i64, mask=mask, other=0.0).to(tl.float32)
        g03 = tl.load(g_ptr + r0 + 3 * i4_i64, mask=mask, other=0.0).to(tl.float32)

        g10 = tl.load(g_ptr + r1, mask=mask, other=0.0).to(tl.float32)
        g11 = tl.load(g_ptr + r1 + i4_i64, mask=mask, other=0.0).to(tl.float32)
        g12 = tl.load(g_ptr + r1 + 2 * i4_i64, mask=mask, other=0.0).to(tl.float32)
        g13 = tl.load(g_ptr + r1 + 3 * i4_i64, mask=mask, other=0.0).to(tl.float32)

        g20 = tl.load(g_ptr + r2, mask=mask, other=0.0).to(tl.float32)
        g21 = tl.load(g_ptr + r2 + i4_i64, mask=mask, other=0.0).to(tl.float32)
        g22 = tl.load(g_ptr + r2 + 2 * i4_i64, mask=mask, other=0.0).to(tl.float32)
        g23 = tl.load(g_ptr + r2 + 3 * i4_i64, mask=mask, other=0.0).to(tl.float32)

        g30 = tl.load(g_ptr + r3, mask=mask, other=0.0).to(tl.float32)
        g31 = tl.load(g_ptr + r3 + i4_i64, mask=mask, other=0.0).to(tl.float32)
        g32 = tl.load(g_ptr + r3 + 2 * i4_i64, mask=mask, other=0.0).to(tl.float32)
        g33 = tl.load(g_ptr + r3 + 3 * i4_i64, mask=mask, other=0.0).to(tl.float32)

        plane = o4_i64 * i4_i64
        base = row * i4_i64 + offs_c
        tl.store(out_ptr + base, g00 + g11 + g22 + g33, mask=mask)
        tl.store(out_ptr + plane + base, -g01 + g10 + g23 - g32, mask=mask)
        tl.store(out_ptr + 2 * plane + base, -g02 - g13 + g20 + g31, mask=mask)
        tl.store(out_ptr + 3 * plane + base, -g03 + g12 - g21 + g30, mask=mask)

else:
    _hamilton_expand_kernel = None
    _hamilton_fold_grad_kernel = None


def triton_hamilton_expand(weight: torch.Tensor) -> Optional[torch.Tensor]:
    if not (
        HAS_TRITON
        and _hamilton_expand_kernel is not None
        and weight.is_cuda
        and weight.ndim == 3
        and weight.shape[0] == 4
        and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    o4, i4 = int(w_c.shape[1]), int(w_c.shape[2])
    out = torch.empty((4 * o4, 4 * i4), device=w_c.device, dtype=w_c.dtype)
    if o4 == 0 or i4 == 0:
        return out
    block_k = min(256, max(32, triton.next_power_of_2(i4)))
    grid_y = triton.cdiv(i4, block_k)
    if grid_y > 65535:
        return None
    grid = (o4, grid_y, 1)
    args = (w_c, out, o4, i4)
    key = ("ham_exp", _dev_idx(w_c.device), w_c.dtype, block_k, _ptr_aligned(w_c, out), _int_spec(o4), _int_spec(i4))
    if not _launch_ck_direct(_QUAT_CK_CACHE, key, w_c.device, grid, args):
        with torch.cuda.device(w_c.device):
            ck = _hamilton_expand_kernel[(o4, grid_y)](*args, BLOCK_K=block_k, num_warps=4)
        if hasattr(ck, "__getitem__"):
            _store_ck(_QUAT_CK_CACHE, key, ck)
    return out


def triton_hamilton_fold_grad(grad_w_ham: torch.Tensor) -> Optional[torch.Tensor]:
    if not (
        HAS_TRITON
        and _hamilton_fold_grad_kernel is not None
        and grad_w_ham.is_cuda
        and grad_w_ham.ndim == 2
        and grad_w_ham.shape[0] % 4 == 0
        and grad_w_ham.shape[1] % 4 == 0
        and grad_w_ham.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None
    g_c = grad_w_ham if grad_w_ham.is_contiguous() else grad_w_ham.contiguous()
    o4, i4 = int(g_c.shape[0] // 4), int(g_c.shape[1] // 4)
    out = torch.empty((4, o4, i4), device=g_c.device, dtype=g_c.dtype)
    if o4 == 0 or i4 == 0:
        return out
    block_k = min(256, max(32, triton.next_power_of_2(i4)))
    grid_y = triton.cdiv(i4, block_k)
    if grid_y > 65535:
        return None
    grid = (o4, grid_y, 1)
    args = (g_c, out, o4, i4)
    key = ("ham_fold", _dev_idx(g_c.device), g_c.dtype, block_k, _ptr_aligned(g_c, out), _int_spec(o4), _int_spec(i4))
    if not _launch_ck_direct(_QUAT_CK_CACHE, key, g_c.device, grid, args):
        with torch.cuda.device(g_c.device):
            ck = _hamilton_fold_grad_kernel[(o4, grid_y)](*args, BLOCK_K=block_k, num_warps=4)
        if hasattr(ck, "__getitem__"):
            _store_ck(_QUAT_CK_CACHE, key, ck)
    return out


class _HamiltonExpandFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        out = triton_hamilton_expand(weight)
        if out is None:
            raise RuntimeError("triton_hamilton_expand unavailable.")
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        gw = triton_hamilton_fold_grad(grad_out)
        if gw is not None:
            return gw
        o4, i4 = grad_out.shape[0] // 4, grad_out.shape[1] // 4
        g = grad_out.reshape(4, o4, 4, i4)
        gr = g[0, :, 0] + g[1, :, 1] + g[2, :, 2] + g[3, :, 3]
        gi = -g[0, :, 1] + g[1, :, 0] + g[2, :, 3] - g[3, :, 2]
        gj = -g[0, :, 2] - g[1, :, 3] + g[2, :, 0] + g[3, :, 1]
        gk = -g[0, :, 3] + g[1, :, 2] - g[2, :, 1] + g[3, :, 0]
        return torch.stack((gr, gi, gj, gk), dim=0)


def build_hamilton_weight(weight: torch.Tensor) -> torch.Tensor:
    """Assemble the (4*o4, 4*i4) Hamilton block matrix using fused Triton on CUDA when available."""
    can_triton = (
        HAS_TRITON
        and _hamilton_expand_kernel is not None
        and weight.is_cuda
        and weight.ndim == 3
        and weight.shape[0] == 4
        and int(weight.shape[2]) <= 65535 * 256
        and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )
    if can_triton:
        if torch.is_grad_enabled() and weight.requires_grad:
            return _HamiltonExpandFn.apply(weight)
        fused = triton_hamilton_expand(weight)
        if fused is not None:
            return fused
    wr, wi, wj, wk = weight[0], weight[1], weight[2], weight[3]
    return torch.cat(
        (
            torch.cat((wr, -wi, -wj, -wk), dim=1),
            torch.cat((wi, wr, wk, -wj), dim=1),
            torch.cat((wj, -wk, wr, wi), dim=1),
            torch.cat((wk, wj, -wi, wr), dim=1),
        ),
        dim=0,
    )


__all__ = ["build_hamilton_weight", "triton_hamilton_expand", "triton_hamilton_fold_grad"]
