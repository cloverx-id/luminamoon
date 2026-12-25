"""Fused Triton GPU kernels and PyTorch autograd fallback for H-Net EMA dechunking scan."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from luminamoon.nn._compat import is_triton_available

try:
    from luminamoon.optimizer import _luminamoon_optimizer_rs as _rs_ext
except Exception:
    _rs_ext = None

_RS_EMA_FWD: Any = getattr(_rs_ext, "hnet_ema_scan_fwd_f32_pyo3", None)
_RS_EMA_BWD: Any = getattr(_rs_ext, "hnet_ema_scan_bwd_f32_pyo3", None)

if TYPE_CHECKING:
    _hnet_ema_scan_fwd_kernel: Any = None
    _hnet_ema_scan_bwd_kernel: Any = None
elif is_triton_available():
    import triton
    import triton.language as tl

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_D": 64}, num_warps=2),
            triton.Config({"BLOCK_D": 128}, num_warps=4),
            triton.Config({"BLOCK_D": 256}, num_warps=4),
            triton.Config({"BLOCK_D": 256}, num_warps=8),
        ],
        key=["D"],
    )
    @triton.jit
    def _hnet_ema_scan_fwd_kernel(
        z_ptr,
        p_ptr,
        out_ptr,
        M,
        D: tl.constexpr,
        stride_zb,
        stride_zm,
        stride_pb,
        stride_pm,
        stride_ob,
        stride_om,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = cols < D

        z_base = z_ptr + pid_b.to(tl.int64) * stride_zb
        p_base = p_ptr + pid_b.to(tl.int64) * stride_pb
        o_base = out_ptr + pid_b.to(tl.int64) * stride_ob

        # j = 0: z_bar_0 = z_0
        acc = tl.load(z_base + cols, mask=mask_d, other=0.0).to(tl.float32)
        tl.store(o_base + cols, acc, mask=mask_d)

        # j = 1..M-1: z_bar_j = p_j * z_j + (1 - p_j) * z_bar_{j-1}
        for j in range(1, M):
            pj = tl.load(p_base + j.to(tl.int64) * stride_pm).to(tl.float32)
            zj = tl.load(z_base + j.to(tl.int64) * stride_zm + cols, mask=mask_d, other=0.0).to(
                tl.float32
            )
            acc = pj * zj + (1.0 - pj) * acc
            tl.store(o_base + j.to(tl.int64) * stride_om + cols, acc, mask=mask_d)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_D": 64}, num_warps=2),
            triton.Config({"BLOCK_D": 128}, num_warps=4),
            triton.Config({"BLOCK_D": 256}, num_warps=4),
            triton.Config({"BLOCK_D": 256}, num_warps=8),
        ],
        key=["D"],
        reset_to_zero=["dp_part_ptr"],
    )
    @triton.jit
    def _hnet_ema_scan_bwd_kernel(
        go_ptr,
        z_ptr,
        p_ptr,
        out_ptr,
        dz_ptr,
        dp_part_ptr,
        M,
        D: tl.constexpr,
        num_d_blocks: tl.constexpr,
        stride_gob,
        stride_gom,
        stride_zb,
        stride_zm,
        stride_pb,
        stride_pm,
        stride_ob,
        stride_om,
        stride_dzb,
        stride_dzm,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = cols < D

        go_base = go_ptr + pid_b.to(tl.int64) * stride_gob
        z_base = z_ptr + pid_b.to(tl.int64) * stride_zb
        p_base = p_ptr + pid_b.to(tl.int64) * stride_pb
        o_base = out_ptr + pid_b.to(tl.int64) * stride_ob
        dz_base = dz_ptr + pid_b.to(tl.int64) * stride_dzb
        dp_base = dp_part_ptr + pid_b.to(tl.int64) * M * num_d_blocks + pid_d

        carry = tl.zeros([BLOCK_D], dtype=tl.float32)

        for step in range(0, M - 1):
            j = M - 1 - step
            gj = (
                tl.load(go_base + j.to(tl.int64) * stride_gom + cols, mask=mask_d, other=0.0).to(
                    tl.float32
                )
                + carry
            )
            pj = tl.load(p_base + j.to(tl.int64) * stride_pm).to(tl.float32)
            zj = tl.load(z_base + j.to(tl.int64) * stride_zm + cols, mask=mask_d, other=0.0).to(
                tl.float32
            )
            prev_o = tl.load(
                o_base + (j - 1).to(tl.int64) * stride_om + cols, mask=mask_d, other=0.0
            ).to(tl.float32)

            dz_j = pj * gj
            tl.store(dz_base + j.to(tl.int64) * stride_dzm + cols, dz_j, mask=mask_d)

            dp_j = tl.sum(tl.where(mask_d, gj * (zj - prev_o), 0.0), axis=0)
            tl.store(dp_base + j.to(tl.int64) * num_d_blocks, dp_j)

            carry = (1.0 - pj) * gj

        # j = 0: z_bar_0 = z_0, so dz_0 = go_0 + carry and dp_0 = 0
        g0 = tl.load(go_base + cols, mask=mask_d, other=0.0).to(tl.float32) + carry
        tl.store(dz_base + cols, g0, mask=mask_d)
        tl.store(dp_base, 0.0)


def _ema_scan_eager_fwd(z: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    B, M, D = z.shape
    acc_dt = torch.float64 if z.dtype == torch.float64 else torch.float32
    z_f = z.to(acc_dt)
    p_f = p.to(acc_dt)
    out = torch.empty((B, M, D), device=z.device, dtype=acc_dt)
    acc = z_f[:, 0]
    out[:, 0] = acc
    for j in range(1, M):
        pj = p_f[:, j : j + 1]
        acc = pj * z_f[:, j] + (1.0 - pj) * acc
        out[:, j] = acc
    return out.to(z.dtype)


def _ema_scan_eager_bwd(
    grad_out: torch.Tensor, z: torch.Tensor, p: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    B, M, D = z.shape
    acc_dt = torch.float64 if z.dtype == torch.float64 else torch.float32
    go_f = grad_out.to(acc_dt)
    z_f = z.to(acc_dt)
    p_f = p.to(acc_dt)
    o_f = out.to(acc_dt)

    dz = torch.empty((B, M, D), device=z.device, dtype=acc_dt)
    dp = torch.zeros((B, M), device=p.device, dtype=acc_dt)
    carry = torch.zeros((B, D), device=z.device, dtype=acc_dt)

    for j in range(M - 1, 0, -1):
        gj = go_f[:, j] + carry
        pj = p_f[:, j : j + 1]
        dz[:, j] = pj * gj
        dp[:, j] = (gj * (z_f[:, j] - o_f[:, j - 1])).sum(dim=-1)
        carry = (1.0 - pj) * gj

    dz[:, 0] = go_f[:, 0] + carry
    return dz.to(z.dtype), dp.to(p.dtype)


class _HNetEMAScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        z_c = z.contiguous()
        p_c = p.contiguous()
        B, M, D = z_c.shape
        if B == 0 or M == 0 or D == 0:
            ctx.save_for_backward(z_c, p_c, z_c)
            ctx.use_triton = False
            return z_c.clone()

        use_triton = (
            is_triton_available()
            and z_c.is_cuda
            and p_c.is_cuda
            and z_c.dtype in (torch.float32, torch.bfloat16, torch.float16)
        )
        use_rust_cpu = (
            not use_triton
            and _RS_EMA_FWD is not None
            and _RS_EMA_BWD is not None
            and z_c.device.type == "cpu"
            and p_c.device.type == "cpu"
            and z_c.dtype in (torch.float32, torch.bfloat16, torch.float16)
        )
        if use_triton:
            out = torch.empty_like(z_c)
            grid = lambda meta: (B, (D + meta["BLOCK_D"] - 1) // meta["BLOCK_D"])
            _hnet_ema_scan_fwd_kernel[grid](
                z_c,
                p_c,
                out,
                M,
                D,
                z_c.stride(0),
                z_c.stride(1),
                p_c.stride(0),
                p_c.stride(1),
                out.stride(0),
                out.stride(1),
            )
        elif use_rust_cpu:
            z_f32 = z_c if z_c.dtype == torch.float32 else z_c.float().contiguous()
            p_f32 = p_c if p_c.dtype == torch.float32 else p_c.float().contiguous()
            out_f32 = torch.empty_like(z_f32)
            _RS_EMA_FWD(z_f32, p_f32, out_f32, B, M, D)
            out = out_f32 if z_c.dtype == torch.float32 else out_f32.to(z_c.dtype)
        else:
            out = _ema_scan_eager_fwd(z_c, p_c)

        ctx.save_for_backward(z_c, p_c, out)
        ctx.use_triton = use_triton
        ctx.use_rust_cpu = use_rust_cpu
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        grad_out: torch.Tensor = grad_outputs[0]
        z_c, p_c, out = ctx.saved_tensors
        B, M, D = z_c.shape
        if B == 0 or M == 0 or D == 0:
            return torch.zeros_like(z_c), torch.zeros_like(p_c)

        go_c = grad_out.contiguous()
        if ctx.use_triton and go_c.is_cuda:
            dz = torch.empty_like(z_c)
            # Allocate enough partial slots for the smallest autotune BLOCK_D (64).
            max_d_blocks = (D + 63) // 64
            dp_part = torch.zeros((B, M, max_d_blocks), device=z_c.device, dtype=torch.float32)

            def grid(meta: dict[str, int]) -> tuple[int, int]:
                return (B, (D + meta["BLOCK_D"] - 1) // meta["BLOCK_D"])

            _hnet_ema_scan_bwd_kernel[grid](
                go_c,
                z_c,
                p_c,
                out,
                dz,
                dp_part,
                M,
                D,
                max_d_blocks,
                go_c.stride(0),
                go_c.stride(1),
                z_c.stride(0),
                z_c.stride(1),
                p_c.stride(0),
                p_c.stride(1),
                out.stride(0),
                out.stride(1),
                dz.stride(0),
                dz.stride(1),
            )
            dp = dp_part.sum(dim=-1).to(p_c.dtype)
            return dz, dp

        if getattr(ctx, "use_rust_cpu", False) and _RS_EMA_BWD is not None and go_c.device.type == "cpu":
            go_f32 = go_c if go_c.dtype == torch.float32 else go_c.float().contiguous()
            z_f32 = z_c if z_c.dtype == torch.float32 else z_c.float().contiguous()
            p_f32 = p_c if p_c.dtype == torch.float32 else p_c.float().contiguous()
            o_f32 = out if out.dtype == torch.float32 else out.float().contiguous()
            dz_f32 = torch.empty_like(z_f32)
            dp_f32 = torch.empty_like(p_f32)
            _RS_EMA_BWD(go_f32, z_f32, p_f32, o_f32, dz_f32, dp_f32, B, M, D)
            dz = dz_f32 if z_c.dtype == torch.float32 else dz_f32.to(z_c.dtype)
            dp = dp_f32 if p_c.dtype == torch.float32 else dp_f32.to(p_c.dtype)
            return dz, dp

        return _ema_scan_eager_bwd(go_c, z_c, p_c, out)


def hnet_ema_scan(z_chunks: torch.Tensor, p_chunks: torch.Tensor) -> torch.Tensor:
    """Applies H-Net EMA dechunking scan: `z_bar_0 = z_0`, `z_bar_j = p_j * z_j + (1 - p_j) * z_bar_{j-1}`."""
    if z_chunks.ndim != 3:
        raise ValueError(f"z_chunks must have shape [B, M, D], got {tuple(z_chunks.shape)}")
    if p_chunks.shape != z_chunks.shape[:2]:
        raise ValueError(
            f"p_chunks must have shape {tuple(z_chunks.shape[:2])}, got {tuple(p_chunks.shape)}"
        )
    return _HNetEMAScanFn.apply(z_chunks, p_chunks)
