"""Fused SM-agnostic Triton forward and backward kernels for DistanceDecayBias."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Tuple

from ._base import HAS_TRITON, _HAS_TORCH, tl, torch, triton

if TYPE_CHECKING:
    _decay_bias_fwd_kernel: Any = None
    _decay_bias_bwd_kernel: Any = None
elif HAS_TRITON:

    @triton.jit
    def _decay_bias_fwd_kernel(
        dist_ptr,
        slopes_ptr,
        hub_pen_ptr,
        out_ptr,
        S,
        N,
        hub_size,
        IS_RATIONAL: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        h = tl.program_id(0)
        row = tl.program_id(1)
        col_blk = tl.program_id(2)

        cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < N
        slope = tl.load(slopes_ptr + h).to(tl.float32)
        hpen = tl.load(hub_pen_ptr + h).to(tl.float32)

        d = tl.load(dist_ptr + row.to(tl.int64) * N + cols, mask=mask, other=0.0).to(tl.float32)
        eps8 = tl.full((), 1e-8, tl.float32)
        m10 = tl.full((), -10.0, tl.float32)
        z0 = tl.full((), 0.0, tl.float32)
        if IS_RATIONAL:
            val = -tl.log(tl.maximum(tl.full((), 1.0, tl.float32) + slope * d, eps8))
        else:
            val = -slope * d
        val = tl.where(cols < hub_size, -hpen, val)
        val = tl.minimum(tl.maximum(val, m10), z0)

        out_off = (h.to(tl.int64) * S + row) * N + cols
        tl.store(out_ptr + out_off, val, mask=mask)

    @triton.jit
    def _decay_bias_bwd_kernel(
        go_ptr,
        dist_ptr,
        slopes_ptr,
        partial_gs_ptr,
        S,
        N,
        hub_size,
        n_chunks,
        IS_RATIONAL: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        h = tl.program_id(0)
        chunk_id = tl.program_id(1)
        r_start = chunk_id * ROWS_PER_CTA
        slope = tl.load(slopes_ptr + h).to(tl.float32)

        one = tl.full((), 1.0, tl.float32)
        exp10 = tl.full((), 22026.465, tl.float32)
        m10 = tl.full((), -10.0, tl.float32)
        z0 = tl.full((), 0.0, tl.float32)

        acc_vec = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for c0 in range(0, N, BLOCK_N):
            cols = c0 + tl.arange(0, BLOCK_N)
            c_mask = (cols < N) & (cols >= hub_size)
            for r in range(0, ROWS_PER_CTA):
                row = r_start + r
                if row < S:
                    d = tl.load(dist_ptr + row.to(tl.int64) * N + cols, mask=c_mask, other=0.0).to(tl.float32)
                    go = tl.load(go_ptr + (h.to(tl.int64) * S + row) * N + cols, mask=c_mask, other=0.0).to(tl.float32)
                    if IS_RATIONAL:
                        arg = one + slope * d
                        # -ln(arg) in (-10, 0) <=> arg in (1, exp(10)) without evaluating tl.log.
                        active = c_mask & (arg > one) & (arg < exp10)
                        deriv = -d / tl.maximum(arg, one)
                    else:
                        val = -slope * d
                        active = c_mask & (val > m10) & (val < z0)
                        deriv = -d
                    acc_vec += tl.where(active, go * deriv, z0)

        tl.store(partial_gs_ptr + h.to(tl.int64) * n_chunks + chunk_id, tl.sum(acc_vec, axis=0))

else:
    _decay_bias_fwd_kernel = None
    _decay_bias_bwd_kernel = None


_DecayBiasFn: Any = None

if _HAS_TORCH and torch is not None:

    class _DecayBiasFnImpl(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            raw_dist: Any,
            active_slopes: Any,
            hub_penalty: Any,
            hub_size: int,
            is_rational: bool,
            out_dtype: Any,
        ) -> Any:
            d_c = raw_dist if raw_dist.is_contiguous() else raw_dist.contiguous()
            s_c = active_slopes.reshape(-1).to(device=d_c.device, dtype=torch.float32).contiguous()
            p_c = hub_penalty.reshape(-1).to(device=d_c.device, dtype=torch.float32).contiguous()
            H = s_c.shape[0]
            S, N = int(d_c.shape[-2]), int(d_c.shape[-1])
            out = torch.empty((1, H, S, N), device=d_c.device, dtype=out_dtype)
            if H > 0 and S > 0 and N > 0:
                blk_n = min(1024, max(128, triton.next_power_of_2(N)))
                grid = (H, S, triton.cdiv(N, blk_n))
                with torch.cuda.device(d_c.device):
                    _decay_bias_fwd_kernel[grid](
                        d_c, s_c, p_c, out, S, N, int(hub_size),
                        IS_RATIONAL=bool(is_rational), BLOCK_N=blk_n, num_warps=4, enable_fp_fusion=True,
                    )
            ctx.hub_size = int(hub_size)
            ctx.is_rational = bool(is_rational)
            ctx.slopes_shape = active_slopes.shape
            ctx.slopes_dtype = active_slopes.dtype
            ctx.save_for_backward(d_c, s_c)
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> Tuple[None, Optional[Any], None, None, None, None]:  # type: ignore[override]
            if not ctx.needs_input_grad[1]:
                return None, None, None, None, None, None
            d_c, s_c = ctx.saved_tensors
            go_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
            H = s_c.shape[0]
            S, N = int(d_c.shape[-2]), int(d_c.shape[-1])
            if H == 0 or S == 0 or N == 0:
                return None, torch.zeros(ctx.slopes_shape, device=d_c.device, dtype=ctx.slopes_dtype), None, None, None, None
            rows_per_cta = 32 if S >= 64 else max(1, triton.next_power_of_2(S))
            n_chunks = triton.cdiv(S, rows_per_cta)
            blk_n = min(1024, max(128, triton.next_power_of_2(N)))
            partial = torch.empty((H, n_chunks), device=d_c.device, dtype=torch.float32)
            with torch.cuda.device(d_c.device):
                _decay_bias_bwd_kernel[(H, n_chunks)](
                    go_c, d_c, s_c, partial, S, N, ctx.hub_size, n_chunks,
                    IS_RATIONAL=ctx.is_rational, ROWS_PER_CTA=rows_per_cta, BLOCK_N=blk_n,
                    num_warps=8, enable_fp_fusion=True,
                )
            gs = partial.sum(dim=1).reshape(ctx.slopes_shape).to(ctx.slopes_dtype)
            return None, gs, None, None, None, None

    _DecayBiasFn = _DecayBiasFnImpl


def triton_decay_and_hub_bias(
    raw_dist: Any,
    active_slopes: Any,
    hub_penalty: Any,
    hub_size: int,
    is_rational: bool,
    dtype: Any,
) -> Optional[Any]:
    """Fused Triton distance-decay + hub-penalty bias kernel for CUDA tensors."""
    if not (
        HAS_TRITON
        and _HAS_TORCH
        and _DecayBiasFn is not None
        and isinstance(raw_dist, torch.Tensor)
        and raw_dist.is_cuda
        and dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None
    return _DecayBiasFn.apply(raw_dist, active_slopes, hub_penalty, int(hub_size), bool(is_rational), dtype)


__all__ = ["triton_decay_and_hub_bias"]
