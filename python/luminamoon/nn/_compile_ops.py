from __future__ import annotations

from typing import Any, Optional, Tuple

from ._compat import _HAS_TORCH, _HAS_TRITON, torch
from .kernels._base import triton
from .kernels._vision_bn_fused import (
    _bn2d_finalize_bwd_kernel, _bn2d_finalize_stat_kernel,
    _ra_bn2d_nchw_fused_bwd_kernel, _ra_bn2d_nchw_fused_fwd_kernel, _use_nchw_l2_fused,
)
from .kernels._vision_bn_nhwc import (
    _is_channels_last_4d, _nhwc_tile_plan, _ra_bn2d_nhwc_bwd_dx_kernel,
    _ra_bn2d_nhwc_bwd_reduce_kernel, _ra_bn2d_nhwc_norm_fwd_kernel,
    _ra_bn2d_nhwc_sum_mad_kernel, _ra_bn2d_nhwc_sum_x_kernel,
)
from .kernels.norm_act import _ra_norm_bwd_kernel, _ra_norm_bwd_reduce_kernel, _ra_norm_fwd_kernel
from .kernels.vision_act import (
    _bn2d_split_plan, _ra_bn2d_bwd_dx_kernel, _ra_bn2d_bwd_reduce_kernel,
    _ra_bn2d_norm_fwd_kernel, _ra_bn2d_sum_mad_kernel, _ra_bn2d_sum_x_kernel,
)

HAS_COMPILE_CUSTOM_OPS: bool = bool(
    _HAS_TORCH
    and _HAS_TRITON
    and torch is not None
    and hasattr(torch, "library")
    and hasattr(torch.library, "triton_op")
    and hasattr(torch.library, "wrap_triton")
)


def _cast_fp16_safe(t: Any, dt: Any) -> Any:
    return t.clamp(-65504.0, 65504.0).to(dt) if dt == torch.float16 else t.to(dt)


if HAS_COMPILE_CUSTOM_OPS:
    from torch.library import triton_op, wrap_triton

    @triton_op("luminamoon::ra_batch_norm2d_fwd", mutates_args={})
    def _ra_batch_norm2d_fwd_op(
        x: torch.Tensor,
        weight: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        running_mean: Optional[torch.Tensor],
        running_mad: Optional[torch.Tensor],
        use_batch_stats: bool,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, H, W = x.shape
        S = H * W
        M = B * S
        has_affine = weight is not None and bias is not None
        is_nhwc = _is_channels_last_4d(x)
        inv_m = 1.0 / float(M)

        if is_nhwc:
            x_2d = x.permute(0, 2, 3, 1).reshape(M, C)
            w_c = (weight if weight.is_contiguous() else weight.contiguous()) if has_affine else x_2d
            b_c = (bias if bias.is_contiguous() else bias.contiguous()) if has_affine else x_2d
            block_c, block_m_red, block_m_ew, num_warps, n_splits, chunk_m = _nhwc_tile_plan(C, M, x.device)
            c_tiles = triton.cdiv(C, block_c)
            even_c = (C % block_c) == 0
            if use_batch_stats:
                mean_f32 = torch.empty((C,), device=x.device, dtype=torch.float32)
                mad_f32 = torch.empty((C,), device=x.device, dtype=torch.float32)
                inv_d_f32 = torch.empty((C,), device=x.device, dtype=torch.float32)
                if n_splits == 1:
                    wrap_triton(_ra_bn2d_nhwc_sum_x_kernel)[(c_tiles, 1)](
                        x_2d, mean_f32, M, C, 1, chunk_m, inv_m,
                        SINGLE_SPLIT=True, EVEN_C=even_c, BLOCK_M=block_m_red, BLOCK_C=block_c,
                        num_warps=num_warps, enable_fp_fusion=True,
                    )
                    wrap_triton(_ra_bn2d_nhwc_sum_mad_kernel)[(c_tiles, 1)](
                        x_2d, mean_f32, mad_f32, inv_d_f32, M, C, 1, chunk_m, inv_m, float(eps),
                        SINGLE_SPLIT=True, EVEN_C=even_c, BLOCK_M=block_m_red, BLOCK_C=block_c,
                        num_warps=num_warps, enable_fp_fusion=True,
                    )
                else:
                    p_buf = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
                    wrap_triton(_ra_bn2d_nhwc_sum_x_kernel)[(c_tiles, n_splits)](
                        x_2d, p_buf, M, C, n_splits, chunk_m, inv_m,
                        SINGLE_SPLIT=False, EVEN_C=even_c, BLOCK_M=block_m_red, BLOCK_C=block_c,
                        num_warps=num_warps, enable_fp_fusion=True,
                    )
                    wrap_triton(_bn2d_finalize_stat_kernel)[(C,)](
                        p_buf, mean_f32, inv_d_f32, C, n_splits, inv_m, float(eps),
                        COMPUTE_INV_D=False, BLOCK_S=64, num_warps=2, enable_fp_fusion=True,
                    )
                    wrap_triton(_ra_bn2d_nhwc_sum_mad_kernel)[(c_tiles, n_splits)](
                        x_2d, mean_f32, p_buf, p_buf, M, C, n_splits, chunk_m, inv_m, float(eps),
                        SINGLE_SPLIT=False, EVEN_C=even_c, BLOCK_M=block_m_red, BLOCK_C=block_c,
                        num_warps=num_warps, enable_fp_fusion=True,
                    )
                    wrap_triton(_bn2d_finalize_stat_kernel)[(C,)](
                        p_buf, mad_f32, inv_d_f32, C, n_splits, inv_m, float(eps),
                        COMPUTE_INV_D=True, BLOCK_S=64, num_warps=2, enable_fp_fusion=True,
                    )
            else:
                assert running_mean is not None and running_mad is not None
                mean_f32 = running_mean.to(torch.float32).contiguous()
                mad_f32 = running_mad.to(torch.float32).contiguous()
                inv_d_f32 = 1.0 / (mad_f32 + float(eps))

            y = torch.empty_like(x)
            y_2d = y.permute(0, 2, 3, 1).reshape(M, C)
            wrap_triton(_ra_bn2d_nhwc_norm_fwd_kernel)[(c_tiles, triton.cdiv(M, block_m_ew))](
                x_2d, y_2d, mean_f32, inv_d_f32, w_c, b_c, M, C,
                HAS_AFFINE=has_affine, EVEN_C=even_c, IS_FP16=(x.dtype == torch.float16),
                BLOCK_M=block_m_ew, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
            )
            return y, mean_f32, mad_f32, inv_d_f32

        x_c = x if x.is_contiguous() else x.contiguous()
        stride_b = C * S
        w_c = (weight if weight.is_contiguous() else weight.contiguous()) if has_affine else x_c
        b_c = (bias if bias.is_contiguous() else bias.contiguous()) if has_affine else x_c
        if use_batch_stats and _use_nchw_l2_fused(C, M, x_c.element_size(), x.device):
            y = torch.empty_like(x_c)
            mean_f32 = torch.empty((C,), device=x.device, dtype=torch.float32)
            mad_f32 = torch.empty((C,), device=x.device, dtype=torch.float32)
            inv_d_f32 = torch.empty((C,), device=x.device, dtype=torch.float32)
            wrap_triton(_ra_bn2d_nchw_fused_fwd_kernel)[(C,)](
                x_c, y, mean_f32, mad_f32, inv_d_f32, w_c, b_c, stride_b, S, M, float(eps),
                HAS_AFFINE=has_affine, IS_FP16=(x_c.dtype == torch.float16), enable_fp_fusion=True,
            )
            return y, mean_f32, mad_f32, inv_d_f32
        if use_batch_stats:
            n_splits, chunk_m = _bn2d_split_plan(C, M)
            p_buf = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
            mean_f32 = torch.empty((C,), device=x.device, dtype=torch.float32)
            mad_f32 = torch.empty((C,), device=x.device, dtype=torch.float32)
            inv_d_f32 = torch.empty((C,), device=x.device, dtype=torch.float32)
            wrap_triton(_ra_bn2d_sum_x_kernel)[(C, n_splits)](
                x_c, p_buf, stride_b, S, M, n_splits, chunk_m,
                BLOCK_M=1024, num_warps=4, enable_fp_fusion=True,
            )
            wrap_triton(_bn2d_finalize_stat_kernel)[(C,)](
                p_buf, mean_f32, inv_d_f32, C, n_splits, inv_m, float(eps),
                COMPUTE_INV_D=False, BLOCK_S=64, num_warps=2, enable_fp_fusion=True,
            )
            wrap_triton(_ra_bn2d_sum_mad_kernel)[(C, n_splits)](
                x_c, mean_f32, p_buf, stride_b, S, M, n_splits, chunk_m,
                BLOCK_M=1024, num_warps=4, enable_fp_fusion=True,
            )
            wrap_triton(_bn2d_finalize_stat_kernel)[(C,)](
                p_buf, mad_f32, inv_d_f32, C, n_splits, inv_m, float(eps),
                COMPUTE_INV_D=True, BLOCK_S=64, num_warps=2, enable_fp_fusion=True,
            )
        else:
            assert running_mean is not None and running_mad is not None
            mean_f32 = running_mean.to(torch.float32).contiguous()
            mad_f32 = running_mad.to(torch.float32).contiguous()
            inv_d_f32 = 1.0 / (mad_f32 + float(eps))
        y = torch.empty_like(x_c)
        wrap_triton(_ra_bn2d_norm_fwd_kernel)[(C, triton.cdiv(M, 1024))](
            x_c, y, mean_f32, inv_d_f32, w_c, b_c, stride_b, S, M,
            HAS_AFFINE=has_affine, IS_FP16=(x_c.dtype == torch.float16),
            BLOCK_M=1024, num_warps=4, enable_fp_fusion=True,
        )
        return y, mean_f32, mad_f32, inv_d_f32

    @triton_op("luminamoon::ra_batch_norm2d_bwd", mutates_args={})
    def _ra_batch_norm2d_bwd_op(
        grad_y: torch.Tensor,
        x: torch.Tensor,
        mean_f32: torch.Tensor,
        inv_d_f32: torch.Tensor,
        weight: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        use_batch_stats: bool,
        need_dx: bool,
        need_dw: bool,
        need_db: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, H, W = x.shape
        S = H * W
        M = B * S
        has_w = weight is not None
        m_c = mean_f32 if mean_f32.is_contiguous() else mean_f32.contiguous()
        id_c = inv_d_f32 if inv_d_f32.is_contiguous() else inv_d_f32.contiguous()
        is_nhwc = _is_channels_last_4d(x)
        db_dt = bias.dtype if bias is not None else (weight.dtype if weight is not None else x.dtype)

        dw_needed = bool(need_dw and weight is not None)
        if is_nhwc:
            gy_nhwc = grad_y if grad_y.is_contiguous(memory_format=torch.channels_last) else grad_y.contiguous(memory_format=torch.channels_last)
            gy_2d = gy_nhwc.permute(0, 2, 3, 1).reshape(M, C)
            x_2d = x.permute(0, 2, 3, 1).reshape(M, C)
            w_c = (weight if weight.is_contiguous() else weight.contiguous()) if has_w else x_2d
            block_c, block_m_red, block_m_ew, num_warps, n_splits, chunk_m = _nhwc_tile_plan(C, M, x.device)
            c_tiles = triton.cdiv(C, block_c)
            even_c = (C % block_c) == 0
            p_gy = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
            p_gy_xh = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
            p_sgn = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
            wrap_triton(_ra_bn2d_nhwc_bwd_reduce_kernel)[(c_tiles, n_splits)](
                gy_2d, x_2d, m_c, id_c, p_gy, p_gy_xh, p_sgn, M, C, n_splits, chunk_m,
                EVEN_C=even_c, BLOCK_M=block_m_red, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
            )
            dw = torch.empty((C,), device=x.device, dtype=weight.dtype) if (dw_needed and weight is not None) else x.new_empty((0,))
            db = torch.empty((C,), device=x.device, dtype=db_dt) if need_db else x.new_empty((0,))
            u_bar = torch.empty((C,), device=x.device, dtype=torch.float32)
            c1 = torch.empty((C,), device=x.device, dtype=torch.float32)
            s_bar = torch.empty((C,), device=x.device, dtype=torch.float32)
            wrap_triton(_bn2d_finalize_bwd_kernel)[(C,)](
                p_gy, p_gy_xh, p_sgn, w_c, dw if dw_needed else u_bar, db if need_db else u_bar,
                u_bar, c1, s_bar, C, n_splits, 1.0 / float(M),
                HAS_WEIGHT=has_w, TRAINING=use_batch_stats, NEED_DW=dw_needed, NEED_DB=need_db,
                DW_IS_FP16=(dw_needed and weight is not None and weight.dtype == torch.float16),
                DB_IS_FP16=(need_db and db_dt == torch.float16),
                BLOCK_S=64, num_warps=2, enable_fp_fusion=True,
            )
            if not need_dx:
                return x.new_empty((0,)), dw, db
            dx = torch.empty_like(x)
            dx_2d = dx.permute(0, 2, 3, 1).reshape(M, C)
            wrap_triton(_ra_bn2d_nhwc_bwd_dx_kernel)[(c_tiles, triton.cdiv(M, block_m_ew))](
                gy_2d, x_2d, dx_2d, m_c, id_c, w_c, u_bar, c1, s_bar, M, C,
                HAS_WEIGHT=has_w, EVEN_C=even_c, IS_FP16=(x.dtype == torch.float16),
                BLOCK_M=block_m_ew, BLOCK_C=block_c, num_warps=num_warps, enable_fp_fusion=True,
            )
            return dx, dw, db

        gy_c = grad_y if grad_y.is_contiguous() else grad_y.contiguous()
        x_c = x if x.is_contiguous() else x.contiguous()
        w_c = (weight if weight.is_contiguous() else weight.contiguous()) if has_w else x_c
        stride_b = C * S
        if _use_nchw_l2_fused(C, M, x_c.element_size(), x.device):
            dx = torch.empty_like(x_c) if need_dx else x.new_empty((0,))
            dw = torch.empty((C,), device=x.device, dtype=weight.dtype) if (dw_needed and weight is not None) else x.new_empty((0,))
            db = torch.empty((C,), device=x.device, dtype=db_dt) if need_db else x.new_empty((0,))
            wrap_triton(_ra_bn2d_nchw_fused_bwd_kernel)[(C,)](
                gy_c, x_c, dx if need_dx else x_c, m_c, id_c, w_c,
                dw if dw_needed else m_c, db if need_db else m_c,
                stride_b, S, M,
                HAS_WEIGHT=has_w, TRAINING=use_batch_stats, NEED_DX=need_dx, NEED_DW=dw_needed, NEED_DB=need_db,
                IS_FP16=(x_c.dtype == torch.float16),
                DW_IS_FP16=(dw_needed and weight is not None and weight.dtype == torch.float16),
                DB_IS_FP16=(need_db and db_dt == torch.float16),
                enable_fp_fusion=True,
            )
            return dx, dw, db
        n_splits, chunk_m = _bn2d_split_plan(C, M)
        p_gy = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
        p_gy_xh = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
        p_sgn = torch.empty((C, n_splits), device=x.device, dtype=torch.float32)
        wrap_triton(_ra_bn2d_bwd_reduce_kernel)[(C, n_splits)](
            gy_c, x_c, m_c, id_c, p_gy, p_gy_xh, p_sgn, stride_b, S, M, n_splits, chunk_m,
            BLOCK_M=1024, num_warps=4, enable_fp_fusion=True,
        )
        dw = torch.empty((C,), device=x.device, dtype=weight.dtype) if (dw_needed and weight is not None) else x.new_empty((0,))
        db = torch.empty((C,), device=x.device, dtype=db_dt) if need_db else x.new_empty((0,))
        u_bar = torch.empty((C,), device=x.device, dtype=torch.float32)
        c1 = torch.empty((C,), device=x.device, dtype=torch.float32)
        s_bar = torch.empty((C,), device=x.device, dtype=torch.float32)
        wrap_triton(_bn2d_finalize_bwd_kernel)[(C,)](
            p_gy, p_gy_xh, p_sgn, w_c, dw if dw_needed else u_bar, db if need_db else u_bar,
            u_bar, c1, s_bar, C, n_splits, 1.0 / float(M),
            HAS_WEIGHT=has_w, TRAINING=use_batch_stats, NEED_DW=dw_needed, NEED_DB=need_db,
            DW_IS_FP16=(dw_needed and weight is not None and weight.dtype == torch.float16),
            DB_IS_FP16=(need_db and db_dt == torch.float16),
            BLOCK_S=64, num_warps=2, enable_fp_fusion=True,
        )
        if not need_dx:
            return x.new_empty((0,)), dw, db
        dx = torch.empty_like(x_c)
        wrap_triton(_ra_bn2d_bwd_dx_kernel)[(C, triton.cdiv(M, 1024))](
            gy_c, x_c, dx, m_c, id_c, w_c, u_bar, c1, s_bar, stride_b, S, M,
            HAS_WEIGHT=has_w, IS_FP16=(x_c.dtype == torch.float16),
            BLOCK_M=1024, num_warps=4, enable_fp_fusion=True,
        )
        return dx, dw, db

    def _bn2d_setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Tuple[Any, ...]) -> None:
        x, weight, bias, _rm, _rmad, use_batch_stats, _eps = inputs
        _y, mean_f32, _mad_f32, inv_d_f32 = output
        ctx.save_for_backward(x, mean_f32, inv_d_f32, weight, bias)
        ctx.use_batch_stats = bool(use_batch_stats)

    def _bn2d_backward(
        ctx: Any,
        grad_y: torch.Tensor,
        _grad_mean: Optional[torch.Tensor],
        _grad_mad: Optional[torch.Tensor],
        _grad_inv_d: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], ...]:
        x, mean_f32, inv_d_f32, weight, bias = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(weight is not None and ctx.needs_input_grad[1])
        need_db = bool(bias is not None and ctx.needs_input_grad[2])
        dx, dw, db = _ra_batch_norm2d_bwd_op(
            grad_y, x, mean_f32, inv_d_f32, weight, bias,
            ctx.use_batch_stats, need_dx, need_dw, need_db,
        )
        return (
            dx if need_dx else None,
            dw if need_dw else None,
            db if need_db else None,
            None, None, None, None,
        )

    _ra_batch_norm2d_fwd_op.register_autograd(_bn2d_backward, setup_context=_bn2d_setup_context)  # type: ignore[attr-defined]

    @triton_op("luminamoon::ra_norm_fwd", mutates_args={})
    def _ra_norm_fwd_op(
        x: torch.Tensor,
        weight: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        D = x.shape[-1]
        x_2d = x.reshape(-1, D)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        n_rows = x_2d.shape[0]
        y = torch.empty_like(x_2d)
        inv_d = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        has_w = weight is not None
        has_b = bias is not None
        w_c = (weight if weight.is_contiguous() else weight.contiguous()) if has_w else x_2d
        b_c = (bias if bias.is_contiguous() else bias.contiguous()) if has_b else x_2d
        block = triton.next_power_of_2(D)
        wrap_triton(_ra_norm_fwd_kernel)[lambda meta: (triton.cdiv(n_rows, meta["ROWS_PER_CTA"]),)](
            x_2d, y, w_c, b_c, inv_d, n_rows,
            D=D, eps=eps, HAS_WEIGHT=has_w, HAS_BIAS=has_b, STORE_INV_DENOM=True,
            EVEN_D=(D == block), IS_FP16=(x.dtype == torch.float16), BLOCK_SIZE=block,
        )
        return y.reshape(x.shape), inv_d

    @triton_op("luminamoon::ra_norm_bwd", mutates_args={})
    def _ra_norm_bwd_op(
        grad_y: torch.Tensor,
        x: torch.Tensor,
        weight: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        inv_denom: torch.Tensor,
        eps: float,
        need_dw: bool,
        need_db: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        D = x.shape[-1]
        x_2d = x.reshape(-1, D)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        gy_2d = grad_y.reshape(-1, D)
        if not gy_2d.is_contiguous():
            gy_2d = gy_2d.contiguous()
        n_rows = x_2d.shape[0]
        dx = torch.empty_like(x_2d)
        has_w = weight is not None
        has_b = bias is not None
        w_c = (weight if weight.is_contiguous() else weight.contiguous()) if has_w else x_2d
        block = triton.next_power_of_2(D)
        num_chunks = min(n_rows, 128)
        p_dw = torch.empty((num_chunks, D), device=x.device, dtype=torch.float32) if has_w else x.new_empty((1,), dtype=torch.float32)
        p_db = torch.empty((num_chunks, D), device=x.device, dtype=torch.float32) if has_b else x.new_empty((1,), dtype=torch.float32)
        wrap_triton(_ra_norm_bwd_kernel)[(num_chunks,)](
            gy_2d, x_2d, w_c, inv_denom, dx, p_dw, p_db, n_rows,
            D=D, eps=eps, HAS_WEIGHT=has_w, HAS_BIAS=has_b, HAS_INV_DENOM=True,
            EVEN_D=(D == block), IS_FP16=(x.dtype == torch.float16), BLOCK_SIZE=block,
        )
        dw_dt = weight.dtype if weight is not None else x.dtype
        db_dt = bias.dtype if bias is not None else dw_dt
        dw = torch.empty((D,), device=x.device, dtype=dw_dt) if (need_dw and has_w) else x.new_empty((0,))
        db = torch.empty((D,), device=x.device, dtype=db_dt) if (need_db and has_b) else x.new_empty((0,))
        if (need_dw and has_w) or (need_db and has_b):
            dw_buf = dw if (need_dw and has_w) else x.new_empty((1,), dtype=dw_dt)
            db_buf = db if (need_db and has_b) else x.new_empty((1,), dtype=db_dt)
            wrap_triton(_ra_norm_bwd_reduce_kernel)[(triton.cdiv(D, 128),)](
                p_dw, p_db, dw_buf, db_buf, num_chunks, D,
                HAS_WEIGHT=(need_dw and has_w), HAS_BIAS=(need_db and has_b),
                DW_IS_FP16=(dw_dt == torch.float16), DB_IS_FP16=(db_dt == torch.float16),
                BLOCK_P=128, BLOCK_D=128,
            )
        return dx.reshape(x.shape), dw, db

    def _ra_norm_setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Tuple[Any, ...]) -> None:
        x, weight, bias, eps = inputs
        _y, inv_denom = output
        ctx.save_for_backward(x, weight, bias, inv_denom)
        ctx.eps = float(eps)

    def _ra_norm_backward(
        ctx: Any,
        grad_y: torch.Tensor,
        _grad_inv_denom: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], ...]:
        x, weight, bias, inv_denom = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(weight is not None and ctx.needs_input_grad[1])
        need_db = bool(bias is not None and ctx.needs_input_grad[2])
        dx, dw, db = _ra_norm_bwd_op(grad_y, x, weight, bias, inv_denom, ctx.eps, need_dw, need_db)
        return dx if need_dx else None, dw if need_dw else None, db if need_db else None, None

    _ra_norm_fwd_op.register_autograd(_ra_norm_backward, setup_context=_ra_norm_setup_context)  # type: ignore[attr-defined]


def _update_bn2d_running_stats(
    running_mean: Any, running_mad: Any, num_batches_tracked: Any,
    mean_1d: Any, mad_1d: Any, momentum: Optional[float],
) -> None:
    if running_mean is None or running_mad is None:
        return
    with torch.no_grad():
        if num_batches_tracked is not None:
            num_batches_tracked.add_(1)
            exp_avg: Any = float(momentum) if momentum is not None else (1.0 / num_batches_tracked.to(torch.float32))
        else:
            exp_avg = float(momentum) if momentum is not None else 1.0
        running_mean.lerp_(mean_1d.to(running_mean.dtype), exp_avg)
        running_mad.lerp_(mad_1d.to(running_mad.dtype), exp_avg)


def compiled_ra_batch_norm2d(
    x: Any,
    weight: Optional[Any],
    bias: Optional[Any],
    running_mean: Optional[Any],
    running_mad: Optional[Any],
    num_batches_tracked: Optional[Any],
    use_batch_stats: bool,
    track_running_stats: bool,
    momentum: Optional[float],
    eps: float,
) -> Any:
    y, mean_f32, mad_f32, _id = _ra_batch_norm2d_fwd_op(
        x, weight, bias, running_mean, running_mad,
        bool(use_batch_stats), float(eps),
    )
    if use_batch_stats and track_running_stats:
        _update_bn2d_running_stats(
            running_mean, running_mad, num_batches_tracked, mean_f32, mad_f32, momentum,
        )
    return y


def compiled_ra_norm(x: Any, weight: Optional[Any], bias: Optional[Any], eps: float) -> Any:
    y, _inv = _ra_norm_fwd_op(x, weight, bias, float(eps))
    return y
