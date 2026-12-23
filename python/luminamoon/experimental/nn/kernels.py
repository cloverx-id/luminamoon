from __future__ import annotations

import torch

from luminamoon.nn._compat import _is_torch_compiling, is_triton_available

_TRITON_H16_KERNEL = None

if is_triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _triton_h16_block_kernel(
        x_ptr,
        y_ptr,
        n_blocks,
        BLOCK_PAIRS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        blk_ids = pid * BLOCK_PAIRS + tl.arange(0, BLOCK_PAIRS)
        mask = blk_ids < n_blocks
        base = blk_ids * 16

        # Load 16 lanes per block directly into registers for 0-sqrt butterfly FWHT.
        x0 = tl.load(x_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        x4 = tl.load(x_ptr + base + 4, mask=mask, other=0.0).to(tl.float32)
        x5 = tl.load(x_ptr + base + 5, mask=mask, other=0.0).to(tl.float32)
        x6 = tl.load(x_ptr + base + 6, mask=mask, other=0.0).to(tl.float32)
        x7 = tl.load(x_ptr + base + 7, mask=mask, other=0.0).to(tl.float32)
        x8 = tl.load(x_ptr + base + 8, mask=mask, other=0.0).to(tl.float32)
        x9 = tl.load(x_ptr + base + 9, mask=mask, other=0.0).to(tl.float32)
        x10 = tl.load(x_ptr + base + 10, mask=mask, other=0.0).to(tl.float32)
        x11 = tl.load(x_ptr + base + 11, mask=mask, other=0.0).to(tl.float32)
        x12 = tl.load(x_ptr + base + 12, mask=mask, other=0.0).to(tl.float32)
        x13 = tl.load(x_ptr + base + 13, mask=mask, other=0.0).to(tl.float32)
        x14 = tl.load(x_ptr + base + 14, mask=mask, other=0.0).to(tl.float32)
        x15 = tl.load(x_ptr + base + 15, mask=mask, other=0.0).to(tl.float32)

        # Stage 1 (stride 1)
        a0, a1 = x0 + x1, x0 - x1
        a2, a3 = x2 + x3, x2 - x3
        a4, a5 = x4 + x5, x4 - x5
        a6, a7 = x6 + x7, x6 - x7
        a8, a9 = x8 + x9, x8 - x9
        a10, a11 = x10 + x11, x10 - x11
        a12, a13 = x12 + x13, x12 - x13
        a14, a15 = x14 + x15, x14 - x15

        # Stage 2 (stride 2)
        b0, b2 = a0 + a2, a0 - a2
        b1, b3 = a1 + a3, a1 - a3
        b4, b6 = a4 + a6, a4 - a6
        b5, b7 = a5 + a7, a5 - a7
        b8, b10 = a8 + a10, a8 - a10
        b9, b11 = a9 + a11, a9 - a11
        b12, b14 = a12 + a14, a12 - a14
        b13, b15 = a13 + a15, a13 - a15

        # Stage 3 (stride 4)
        c0, c4 = b0 + b4, b0 - b4
        c1, c5 = b1 + b5, b1 - b5
        c2, c6 = b2 + b6, b2 - b6
        c3, c7 = b3 + b7, b3 - b7
        c8, c12 = b8 + b12, b8 - b12
        c9, c13 = b9 + b13, b9 - b13
        c10, c14 = b10 + b14, b10 - b14
        c11, c15 = b11 + b15, b11 - b15

        # Stage 4 (stride 8) + exact 0.25 = 2^-2 scaling (0 sqrt)
        tl.store(y_ptr + base + 0, (c0 + c8) * 0.25, mask=mask)
        tl.store(y_ptr + base + 1, (c1 + c9) * 0.25, mask=mask)
        tl.store(y_ptr + base + 2, (c2 + c10) * 0.25, mask=mask)
        tl.store(y_ptr + base + 3, (c3 + c11) * 0.25, mask=mask)
        tl.store(y_ptr + base + 4, (c4 + c12) * 0.25, mask=mask)
        tl.store(y_ptr + base + 5, (c5 + c13) * 0.25, mask=mask)
        tl.store(y_ptr + base + 6, (c6 + c14) * 0.25, mask=mask)
        tl.store(y_ptr + base + 7, (c7 + c15) * 0.25, mask=mask)
        tl.store(y_ptr + base + 8, (c0 - c8) * 0.25, mask=mask)
        tl.store(y_ptr + base + 9, (c1 - c9) * 0.25, mask=mask)
        tl.store(y_ptr + base + 10, (c2 - c10) * 0.25, mask=mask)
        tl.store(y_ptr + base + 11, (c3 - c11) * 0.25, mask=mask)
        tl.store(y_ptr + base + 12, (c4 - c12) * 0.25, mask=mask)
        tl.store(y_ptr + base + 13, (c5 - c13) * 0.25, mask=mask)
        tl.store(y_ptr + base + 14, (c6 - c14) * 0.25, mask=mask)
        tl.store(y_ptr + base + 15, (c7 - c15) * 0.25, mask=mask)

    _TRITON_H16_KERNEL = _triton_h16_block_kernel


def is_triton_h16_available() -> bool:
    """Return True if the experimental Triton H_16 CUDA kernel is compiled and available."""
    return _TRITON_H16_KERNEL is not None and torch.cuda.is_available()


class _TritonH16Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return _launch_triton_h16(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        # H_16 is symmetric orthogonal (H_16^T == H_16), so backward is identical to forward.
        return _launch_triton_h16(grad_output)


def _launch_triton_h16(x: torch.Tensor) -> torch.Tensor:
    if _TRITON_H16_KERNEL is None or not x.is_cuda:
        raise RuntimeError("Triton H_16 kernel requires CUDA and Triton.")
    if x.ndim < 1 or x.shape[-1] % 16 != 0:
        raise ValueError(f"triton_h16_transform requires x.shape[-1] divisible by 16, got shape {tuple(x.shape)}.")
    if x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"triton_h16_transform supports float32/bfloat16/float16, got {x.dtype}.")
    if x.numel() == 0:
        return x.clone()
    x_contig = x.contiguous()
    y = torch.empty_like(x_contig)
    n_blocks = x_contig.numel() // 16
    block_pairs = 128
    grid = ((n_blocks + block_pairs - 1) // block_pairs,)
    _TRITON_H16_KERNEL[grid](  # type: ignore[index]
        x_contig, y, n_blocks, BLOCK_PAIRS=block_pairs, enable_fp_fusion=True,  # type: ignore[call-arg]
    )
    return y


_HAS_EXP_H16_CUSTOM_OP: bool = bool(
    _TRITON_H16_KERNEL is not None
    and hasattr(torch, "library")
    and hasattr(torch.library, "triton_op")
    and hasattr(torch.library, "wrap_triton")
)

if _HAS_EXP_H16_CUSTOM_OP:
    from torch.library import triton_op, wrap_triton

    @triton_op("luminamoon_exp::triton_h16", mutates_args={})
    def _triton_h16_op(x: torch.Tensor) -> torch.Tensor:
        x_contig = x if x.is_contiguous() else x.contiguous()
        y = torch.empty_like(x_contig)
        n_blocks = x_contig.numel() // 16
        block_pairs = 128
        grid = ((n_blocks + block_pairs - 1) // block_pairs,)
        wrap_triton(_TRITON_H16_KERNEL)[grid](
            x_contig, y, n_blocks, BLOCK_PAIRS=block_pairs, enable_fp_fusion=True,
        )
        return y

    def _triton_h16_setup_context(ctx, inputs, output) -> None:
        return None

    def _triton_h16_backward(ctx, grad_output: torch.Tensor):
        return (_triton_h16_op(grad_output),)

    _triton_h16_op.register_autograd(_triton_h16_backward, setup_context=_triton_h16_setup_context)  # type: ignore[attr-defined]


def triton_h16_transform(x: torch.Tensor) -> torch.Tensor:
    """Run the Triton H_16 orthonormal transform on a CUDA tensor."""
    if _HAS_EXP_H16_CUSTOM_OP and _is_torch_compiling():
        return _triton_h16_op(x)
    return _TritonH16Fn.apply(x)


__all__ = ["is_triton_h16_available", "triton_h16_transform"]
