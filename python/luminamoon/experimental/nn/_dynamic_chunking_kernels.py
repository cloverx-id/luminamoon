"""Fused 2D-tiled Triton GPU, Rust SIMD CPU, and PyTorch autograd kernels for H-Net EMA dechunking scan."""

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

    @triton.jit
    def _ema_affine_combine(a1, b1, a2, b2):
        return a2 * a1, a2 * b1 + b2

    @triton.autotune(
        configs=[
            triton.Config({"TILE_M": 8, "BLOCK_D": 64}, num_warps=2, num_stages=2),
            triton.Config({"TILE_M": 16, "BLOCK_D": 64}, num_warps=2, num_stages=2),
            triton.Config({"TILE_M": 32, "BLOCK_D": 128}, num_warps=4, num_stages=2),
            triton.Config({"TILE_M": 16, "BLOCK_D": 128}, num_warps=4, num_stages=2),
        ],
        key=["M", "D"],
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
        TILE_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = cols < D
        offs_m = tl.arange(0, TILE_M)

        z_base = z_ptr + pid_b.to(tl.int64) * stride_zb
        p_base = p_ptr + pid_b.to(tl.int64) * stride_pb
        o_base = out_ptr + pid_b.to(tl.int64) * stride_ob

        carry = tl.zeros([BLOCK_D], dtype=tl.float32)

        for m0 in range(0, M, TILE_M):
            ms = m0 + offs_m
            mask_m = ms < M
            mask_2d = mask_m[:, None] & mask_d[None, :]

            z_tile = tl.load(
                z_base + ms[:, None].to(tl.int64) * stride_zm + cols[None, :],
                mask=mask_2d,
                other=0.0,
            ).to(tl.float32)
            p_vec = tl.load(
                p_base + ms.to(tl.int64) * stride_pm,
                mask=mask_m,
                other=0.0,
            ).to(tl.float32)

            # j == 0: a = 0, b = z_0; j > 0: a = 1 - p_j, b = p_j * z_j
            is_zero = ms == 0
            a_vec = tl.where(is_zero, 0.0, 1.0 - p_vec)
            b_tile = tl.where(is_zero[:, None], z_tile, p_vec[:, None] * z_tile)
            a_tile = tl.broadcast_to(a_vec[:, None], [TILE_M, BLOCK_D])

            a_scan, b_scan = tl.associative_scan(
                (a_tile, b_tile), axis=0, combine_fn=_ema_affine_combine
            )
            out_tile = a_scan * carry[None, :] + b_scan

            tl.store(
                o_base + ms[:, None].to(tl.int64) * stride_om + cols[None, :],
                out_tile,
                mask=mask_2d,
            )

            is_last = offs_m == (TILE_M - 1)
            carry = tl.sum(tl.where(is_last[:, None], out_tile, 0.0), axis=0)

    @triton.autotune(
        configs=[
            triton.Config({"TILE_M": 8, "BLOCK_D": 64}, num_warps=2, num_stages=2),
            triton.Config({"TILE_M": 16, "BLOCK_D": 64}, num_warps=2, num_stages=2),
            triton.Config({"TILE_M": 32, "BLOCK_D": 128}, num_warps=4, num_stages=2),
            triton.Config({"TILE_M": 16, "BLOCK_D": 128}, num_warps=4, num_stages=2),
        ],
        key=["M", "D"],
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
        TILE_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = cols < D
        offs_m = tl.arange(0, TILE_M)

        go_base = go_ptr + pid_b.to(tl.int64) * stride_gob
        z_base = z_ptr + pid_b.to(tl.int64) * stride_zb
        p_base = p_ptr + pid_b.to(tl.int64) * stride_pb
        o_base = out_ptr + pid_b.to(tl.int64) * stride_ob
        dz_base = dz_ptr + pid_b.to(tl.int64) * stride_dzb
        dp_base = dp_part_ptr + pid_b.to(tl.int64) * M * num_d_blocks + pid_d

        num_tiles = (M + TILE_M - 1) // TILE_M
        carry = tl.zeros([BLOCK_D], dtype=tl.float32)

        for tile_idx in range(0, num_tiles):
            m0 = (num_tiles - 1 - tile_idx) * TILE_M
            ms = m0 + offs_m
            mask_m = ms < M
            mask_2d = mask_m[:, None] & mask_d[None, :]

            go_tile = tl.load(
                go_base + ms[:, None].to(tl.int64) * stride_gom + cols[None, :],
                mask=mask_2d,
                other=0.0,
            ).to(tl.float32)

            # Reverse recurrence: g_j = go_j + (1 - p_{j+1}) * g_{j+1}, with a_j = 0 at j >= M - 1.
            ms_next = ms + 1
            mask_next = ms_next < M
            p_next = tl.load(
                p_base + ms_next.to(tl.int64) * stride_pm,
                mask=mask_next,
                other=1.0,
            ).to(tl.float32)
            a_vec = tl.where(mask_next, 1.0 - p_next, 0.0)
            a_tile = tl.broadcast_to(a_vec[:, None], [TILE_M, BLOCK_D])

            a_scan, b_scan = tl.associative_scan(
                (a_tile, go_tile), axis=0, combine_fn=_ema_affine_combine, reverse=True
            )
            g_tile = a_scan * carry[None, :] + b_scan

            p_vec = tl.load(
                p_base + ms.to(tl.int64) * stride_pm,
                mask=mask_m,
                other=0.0,
            ).to(tl.float32)
            z_tile = tl.load(
                z_base + ms[:, None].to(tl.int64) * stride_zm + cols[None, :],
                mask=mask_2d,
                other=0.0,
            ).to(tl.float32)
            ms_prev = tl.maximum(ms - 1, 0)
            prev_o_tile = tl.load(
                o_base + ms_prev[:, None].to(tl.int64) * stride_om + cols[None, :],
                mask=mask_2d,
                other=0.0,
            ).to(tl.float32)

            is_zero = ms == 0
            dz_tile = tl.where(is_zero[:, None], g_tile, p_vec[:, None] * g_tile)
            tl.store(
                dz_base + ms[:, None].to(tl.int64) * stride_dzm + cols[None, :],
                dz_tile,
                mask=mask_2d,
            )

            dp_contrib = tl.where(mask_2d & (~is_zero[:, None]), g_tile * (z_tile - prev_o_tile), 0.0)
            dp_vec = tl.sum(dp_contrib, axis=1)
            tl.store(dp_base + ms.to(tl.int64) * num_d_blocks, dp_vec, mask=mask_m)

            is_first = offs_m == 0
            carry = tl.sum(tl.where(is_first[:, None], g_tile, 0.0), axis=0)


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
            ctx.use_rust_cpu = False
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
        elif use_rust_cpu and _RS_EMA_FWD is not None:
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
