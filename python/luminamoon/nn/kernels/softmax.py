from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._base import HAS_TRITON, _HAS_TORCH, tl, torch, triton

if TYPE_CHECKING:
    _ra_softmax_fwd_kernel: Any = None
    _ra_softmax_bwd_kernel: Any = None
elif HAS_TRITON:
    def _prune_softmax_configs(configs: Any, named_args: Any, **kwargs: Any) -> Any:
        block_size = int(named_args.get("BLOCK_SIZE", kwargs.get("BLOCK_SIZE", 512)))
        if block_size <= 1024:
            # Single- and two-warp configs avoid cross-warp __syncthreads() across the 5 row reductions.
            kept = [c for c in configs if c.num_warps <= 2]
        else:
            kept = [c for c in configs if c.num_warps >= 2]
        return kept if kept else configs[-1:]

    _SOFTMAX_CONFIGS = [
        triton.Config({"ROWS_PER_CTA": 1}, num_warps=1),
        triton.Config({"ROWS_PER_CTA": 4}, num_warps=1),
        triton.Config({"ROWS_PER_CTA": 1}, num_warps=2),
        triton.Config({"ROWS_PER_CTA": 4}, num_warps=2),
        triton.Config({"ROWS_PER_CTA": 1}, num_warps=4),
        triton.Config({"ROWS_PER_CTA": 4}, num_warps=4),
        triton.Config({"ROWS_PER_CTA": 1}, num_warps=8),
    ]

    @triton.autotune(
        configs=_SOFTMAX_CONFIGS,
        key=["N"],
        prune_configs_by={"early_config_prune": _prune_softmax_configs},
    )
    @triton.jit
    def _ra_softmax_fwd_kernel(
        scores_ptr,
        out_ptr,
        n_rows,
        N: tl.constexpr,
        scale: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        row_base = pid * ROWS_PER_CTA

        for r in range(0, ROWS_PER_CTA):
            row_idx = row_base + r
            if row_idx < n_rows:
                off = row_idx.to(tl.int64) * N
                s = (
                    tl.load(scores_ptr + off + cols).to(tl.float32)
                    if EVEN_N
                    else tl.load(scores_ptr + off + cols, mask=mask, other=-float("inf")).to(tl.float32)
                )
                s_safe = tl.where(s == s, s, -float("inf"))
                max_s = tl.max(s_safe, axis=0)
                finite = (
                    (s > -float("inf")) & (s < float("inf"))
                    if EVEN_N
                    else (mask & (s > -float("inf")) & (s < float("inf")))
                )
                delta = tl.where(finite, tl.where(s == max_s, 0.0, max_s - s), float("inf"))

                u = delta * scale
                q = tl.where(finite, tl.maximum(1.0 - u, 0.0) / (1.0 + u), 0.0)

                q2 = q * q
                q4 = q2 * q2
                phi = tl.where(finite, q4 * q4, 0.0)

                sum_phi = tl.sum(phi, axis=0)
                inv_sum = 1.0 / tl.where(sum_phi > 0.0, sum_phi, 1.0)
                if EVEN_N:
                    tl.store(out_ptr + off + cols, phi * inv_sum)
                else:
                    tl.store(out_ptr + off + cols, phi * inv_sum, mask=mask)

    @triton.autotune(
        configs=_SOFTMAX_CONFIGS,
        key=["N"],
        prune_configs_by={"early_config_prune": _prune_softmax_configs},
    )
    @triton.jit
    def _ra_softmax_bwd_kernel(
        scores_ptr,
        grad_out_ptr,
        grad_scores_ptr,
        n_rows,
        N: tl.constexpr,
        scale: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        row_base = pid * ROWS_PER_CTA

        for r in range(0, ROWS_PER_CTA):
            row_idx = row_base + r
            if row_idx < n_rows:
                off = row_idx.to(tl.int64) * N
                if EVEN_N:
                    s = tl.load(scores_ptr + off + cols).to(tl.float32)
                    g = tl.load(grad_out_ptr + off + cols).to(tl.float32)
                else:
                    s = tl.load(scores_ptr + off + cols, mask=mask, other=-float("inf")).to(tl.float32)
                    g = tl.load(grad_out_ptr + off + cols, mask=mask, other=0.0).to(tl.float32)

                s_safe = tl.where(s == s, s, -float("inf"))
                max_s = tl.max(s_safe, axis=0)
                finite = (
                    (s > -float("inf")) & (s < float("inf"))
                    if EVEN_N
                    else (mask & (s > -float("inf")) & (s < float("inf")))
                )
                is_max = (s == max_s) & finite
                first_max_col = tl.min(tl.where(is_max, cols, N), axis=0)
                is_first_max = (cols == first_max_col) & (first_max_col < N)

                delta = tl.where(finite, tl.where(s == max_s, 0.0, max_s - s), float("inf"))
                u = delta * scale
                active = finite & (u < 1.0)
                safe_u = tl.where(active, u, 0.0)

                inv_1pu = 1.0 / (1.0 + safe_u)
                q = tl.where(active, (1.0 - safe_u) * inv_1pu, 0.0)
                q2 = q * q
                q4 = q2 * q2
                q7 = q * q2 * q4
                phi = tl.where(active, q4 * q4, 0.0)
                sum_phi = tl.sum(phi, axis=0)
                inv_sum = 1.0 / tl.where(sum_phi > 0.0, sum_phi, 1.0)

                # Recompute p = phi * inv_sum in registers to avoid a redundant full-tensor HBM load.
                sum_gp = tl.sum(tl.where(active, g * phi, 0.0), axis=0) * inv_sum
                pw = (16.0 * scale * inv_sum) * q7 * (inv_1pu * inv_1pu)
                ds_direct = tl.where(active, pw * (g - sum_gp), 0.0)

                sum_ds = tl.sum(ds_direct, axis=0)
                ds = ds_direct - tl.where(is_first_max, sum_ds, 0.0)
                if EVEN_N:
                    tl.store(grad_scores_ptr + off + cols, ds)
                else:
                    tl.store(grad_scores_ptr + off + cols, ds, mask=mask)
else:
    _ra_softmax_fwd_kernel = None
    _ra_softmax_bwd_kernel = None


def triton_ra_softmax(
    scores: Any,
    scale: float = 0.0625,
) -> Any:
    """Dispatches ra_softmax forward execution to Triton GPU kernel."""
    if not (
        HAS_TRITON
        and _HAS_TORCH
        and isinstance(scores, torch.Tensor)
        and scores.is_cuda
        and scores.ndim >= 1
        and scores.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None

    N = scores.shape[-1]
    if N == 0 or scores.numel() == 0:
        return torch.empty_like(scores)
    BLOCK_SIZE = max(16, triton.next_power_of_2(N))
    if BLOCK_SIZE > 8192:
        return None

    if not scores.is_contiguous():
        scores = scores.contiguous()

    out = torch.empty_like(scores)
    n_rows = scores.numel() // N
    even_n = N == BLOCK_SIZE
    grid = lambda meta: (triton.cdiv(n_rows, meta["ROWS_PER_CTA"]),)
    _ra_softmax_fwd_kernel[grid](
        scores,
        out,
        n_rows,
        N=N,
        scale=float(scale),
        EVEN_N=even_n,
        BLOCK_SIZE=BLOCK_SIZE,
        enable_fp_fusion=True,
    )
    return out


def triton_ra_softmax_backward(
    scores: Any,
    out: Any,
    grad_out: Any,
    scale: float = 0.0625,
) -> Any:
    """Dispatches ra_softmax backward execution to Triton GPU kernel."""
    if not (
        HAS_TRITON
        and _HAS_TORCH
        and isinstance(scores, torch.Tensor)
        and isinstance(out, torch.Tensor)
        and isinstance(grad_out, torch.Tensor)
        and scores.is_cuda
        and out.device == scores.device
        and grad_out.device == scores.device
        and out.shape == scores.shape
        and grad_out.shape == scores.shape
        and scores.ndim >= 1
        and scores.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None

    N = scores.shape[-1]
    if N == 0 or scores.numel() == 0:
        return torch.empty_like(scores)
    BLOCK_SIZE = max(16, triton.next_power_of_2(N))
    if BLOCK_SIZE > 8192:
        return None

    if not scores.is_contiguous():
        scores = scores.contiguous()
    if not grad_out.is_contiguous():
        grad_out = grad_out.contiguous()

    grad_scores = torch.empty_like(scores)
    n_rows = scores.numel() // N
    even_n = N == BLOCK_SIZE
    grid = lambda meta: (triton.cdiv(n_rows, meta["ROWS_PER_CTA"]),)
    _ra_softmax_bwd_kernel[grid](
        scores,
        grad_out,
        grad_scores,
        n_rows,
        N=N,
        scale=float(scale),
        EVEN_N=even_n,
        BLOCK_SIZE=BLOCK_SIZE,
        enable_fp_fusion=True,
    )
    return grad_scores
