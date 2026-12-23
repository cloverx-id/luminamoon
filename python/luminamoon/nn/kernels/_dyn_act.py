from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Tuple

from ._base import HAS_TRITON, _HAS_TORCH, tl, torch, triton

if TYPE_CHECKING:
    _dyn_ra_tanh_fwd_kernel: Any = None
    _dyn_ra_tanh_bwd_kernel: Any = None
    _dyn_ra_tanh_reduce_kernel: Any = None
elif HAS_TRITON:
    @triton.autotune(
        configs=[
            triton.Config({"ROWS_PER_CTA": 4}, num_warps=2),
            triton.Config({"ROWS_PER_CTA": 8}, num_warps=2),
            triton.Config({"ROWS_PER_CTA": 4}, num_warps=4),
            triton.Config({"ROWS_PER_CTA": 8}, num_warps=4),
            triton.Config({"ROWS_PER_CTA": 16}, num_warps=4),
            triton.Config({"ROWS_PER_CTA": 8}, num_warps=8),
        ],
        key=["D"],
    )
    @triton.jit
    def _dyn_ra_tanh_fwd_kernel(
        x_ptr,
        y_ptr,
        alpha_ptr,
        shift_ptr,
        w_ptr,
        b_ptr,
        n_rows,
        D: tl.constexpr,
        b_val: tl.constexpr,
        HAS_SHIFT: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        EVEN_D: tl.constexpr,
        IS_FP16: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_c = cols < D

        alpha = tl.load(alpha_ptr).to(tl.float32)
        shift = tl.load(shift_ptr).to(tl.float32) if HAS_SHIFT else 0.0
        if HAS_WEIGHT:
            w = (
                tl.load(w_ptr + cols).to(tl.float32)
                if EVEN_D
                else tl.load(w_ptr + cols, mask=mask_c, other=1.0).to(tl.float32)
            )
        if HAS_BIAS:
            bias = (
                tl.load(b_ptr + cols).to(tl.float32)
                if EVEN_D
                else tl.load(b_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)
            )

        row_base = pid_r * ROWS_PER_CTA
        for r in range(0, ROWS_PER_CTA):
            row_idx = row_base + r
            if row_idx < n_rows:
                row_off = row_idx.to(tl.int64) * D
                x = (
                    tl.load(x_ptr + row_off + cols).to(tl.float32)
                    if EVEN_D
                    else tl.load(x_ptr + row_off + cols, mask=mask_c, other=0.0).to(tl.float32)
                )
                z = x * alpha + shift
                abs_z = tl.abs(z)
                is_inf = abs_z == float("inf")
                inv_m = 1.0 / tl.maximum(b_val, abs_z)
                ub = b_val * inv_m
                ua = tl.where(is_inf, 1.0, abs_z * inv_m)
                uz = tl.where(is_inf, tl.where(z >= 0.0, 1.0, -1.0), z * inv_m)
                inv_dn = 1.0 / (ub * (ub + ua) + ua * ua)
                out = b_val * (ub + ua) * uz * inv_dn
                if HAS_WEIGHT:
                    out = out * w
                if HAS_BIAS:
                    out = out + bias
                if IS_FP16:
                    out = tl.where(out == out, tl.maximum(tl.minimum(out, 65504.0), -65504.0), out)
                if EVEN_D:
                    tl.store(y_ptr + row_off + cols, out)
                else:
                    tl.store(y_ptr + row_off + cols, out, mask=mask_c)

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=2),
            triton.Config({}, num_warps=4),
            triton.Config({}, num_warps=8),
        ],
        key=["D"],
    )
    @triton.jit
    def _dyn_ra_tanh_bwd_kernel(
        gy_ptr,
        x_ptr,
        alpha_ptr,
        shift_ptr,
        w_ptr,
        dx_ptr,
        p_dw_ptr,
        p_db_ptr,
        p_da_ptr,
        p_ds_ptr,
        n_rows,
        D: tl.constexpr,
        b_val: tl.constexpr,
        HAS_SHIFT: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        EVEN_D: tl.constexpr,
        IS_FP16: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_p = tl.program_id(0)
        num_p = tl.num_programs(0)
        pid_c = tl.program_id(1)
        num_c = tl.num_programs(1)
        cols = pid_c * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_c = cols < D

        alpha = tl.load(alpha_ptr).to(tl.float32)
        shift = tl.load(shift_ptr).to(tl.float32) if HAS_SHIFT else 0.0
        if HAS_WEIGHT:
            w = (
                tl.load(w_ptr + cols).to(tl.float32)
                if EVEN_D
                else tl.load(w_ptr + cols, mask=mask_c, other=1.0).to(tl.float32)
            )

        dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        db_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        da_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        ds_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        rows_per_p = (n_rows + num_p - 1) // num_p
        row_start = pid_p * rows_per_p
        row_end = tl.minimum(row_start + rows_per_p, n_rows)

        for row_idx in range(row_start, row_end):
            off = row_idx.to(tl.int64) * D
            if EVEN_D:
                gy = tl.load(gy_ptr + off + cols).to(tl.float32)
                x = tl.load(x_ptr + off + cols).to(tl.float32)
            else:
                gy = tl.load(gy_ptr + off + cols, mask=mask_c, other=0.0).to(tl.float32)
                x = tl.load(x_ptr + off + cols, mask=mask_c, other=0.0).to(tl.float32)
            z = x * alpha + shift
            abs_z = tl.abs(z)
            is_inf = abs_z == float("inf")
            inv_m = 1.0 / tl.maximum(b_val, abs_z)
            ub = b_val * inv_m
            ua = tl.where(is_inf, 1.0, abs_z * inv_m)
            uz = tl.where(is_inf, tl.where(z >= 0.0, 1.0, -1.0), z * inv_m)
            inv_dn = 1.0 / (ub * (ub + ua) + ua * ua)
            act = b_val * (ub + ua) * uz * inv_dn
            deriv = (ub * ub * ub) * (ub + 2.0 * ua) * (inv_dn * inv_dn)
            deriv = tl.where(is_inf, 0.0, deriv)

            if HAS_WEIGHT:
                dw_acc += gy * act
                gr = gy * w
            else:
                gr = gy
            if HAS_BIAS:
                db_acc += gy
            gz = gr * deriv
            da_acc += gz * x
            if HAS_SHIFT:
                ds_acc += gz
            dx = gz * alpha
            if IS_FP16:
                dx = tl.where(dx == dx, tl.maximum(tl.minimum(dx, 65504.0), -65504.0), dx)
            if EVEN_D:
                tl.store(dx_ptr + off + cols, dx)
            else:
                tl.store(dx_ptr + off + cols, dx, mask=mask_c)

        pid_off = pid_p.to(tl.int64) * D
        if HAS_WEIGHT:
            tl.store(p_dw_ptr + pid_off + cols, dw_acc, mask=mask_c)
        if HAS_BIAS:
            tl.store(p_db_ptr + pid_off + cols, db_acc, mask=mask_c)
        slot = pid_p * num_c + pid_c
        tl.store(p_da_ptr + slot, tl.sum(da_acc, axis=0))
        if HAS_SHIFT:
            tl.store(p_ds_ptr + slot, tl.sum(ds_acc, axis=0))

    @triton.jit
    def _dyn_ra_tanh_reduce_kernel(
        p_dw_ptr,
        p_db_ptr,
        p_da_ptr,
        p_ds_ptr,
        dw_ptr,
        db_ptr,
        da_ptr,
        ds_ptr,
        num_p,
        num_slots,
        D: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_SHIFT: tl.constexpr,
        DW_IS_FP16: tl.constexpr,
        DB_IS_FP16: tl.constexpr,
        DA_IS_FP16: tl.constexpr,
        DS_IS_FP16: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid == 0:
            offs_s = tl.arange(0, BLOCK_P)
            da = 0.0
            ds = 0.0
            for s0 in range(0, num_slots, BLOCK_P):
                idx = s0 + offs_s
                m = idx < num_slots
                da += tl.sum(tl.load(p_da_ptr + idx, mask=m, other=0.0), axis=0)
                if HAS_SHIFT:
                    ds += tl.sum(tl.load(p_ds_ptr + idx, mask=m, other=0.0), axis=0)
            if DA_IS_FP16:
                da = tl.where(da == da, tl.maximum(tl.minimum(da, 65504.0), -65504.0), da)
            tl.store(da_ptr, da)
            if HAS_SHIFT:
                if DS_IS_FP16:
                    ds = tl.where(ds == ds, tl.maximum(tl.minimum(ds, 65504.0), -65504.0), ds)
                tl.store(ds_ptr, ds)
        else:
            col_blk = pid - 1
            cols = col_blk * BLOCK_D + tl.arange(0, BLOCK_D)
            mask_c = cols < D
            offs_p = tl.arange(0, BLOCK_P)
            if HAS_WEIGHT:
                acc = tl.zeros([BLOCK_D], dtype=tl.float32)
                for p0 in range(0, num_p, BLOCK_P):
                    p_idx = p0 + offs_p
                    m2 = (p_idx[:, None] < num_p) & mask_c[None, :]
                    acc += tl.sum(
                        tl.load(p_dw_ptr + p_idx[:, None].to(tl.int64) * D + cols[None, :], mask=m2, other=0.0),
                        axis=0,
                    )
                if DW_IS_FP16:
                    acc = tl.where(acc == acc, tl.maximum(tl.minimum(acc, 65504.0), -65504.0), acc)
                tl.store(dw_ptr + cols, acc, mask=mask_c)
            if HAS_BIAS:
                acc = tl.zeros([BLOCK_D], dtype=tl.float32)
                for p0 in range(0, num_p, BLOCK_P):
                    p_idx = p0 + offs_p
                    m2 = (p_idx[:, None] < num_p) & mask_c[None, :]
                    acc += tl.sum(
                        tl.load(p_db_ptr + p_idx[:, None].to(tl.int64) * D + cols[None, :], mask=m2, other=0.0),
                        axis=0,
                    )
                if DB_IS_FP16:
                    acc = tl.where(acc == acc, tl.maximum(tl.minimum(acc, 65504.0), -65504.0), acc)
                tl.store(db_ptr + cols, acc, mask=mask_c)
else:
    _dyn_ra_tanh_fwd_kernel = None
    _dyn_ra_tanh_bwd_kernel = None
    _dyn_ra_tanh_reduce_kernel = None


_SM_COUNT_CACHE: dict[int, int] = {}


def _sm_count(device: Any) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _SM_COUNT_CACHE.get(int(idx))
    if cached is not None:
        return cached
    try:
        sm = max(16, int(torch.cuda.get_device_properties(int(idx)).multi_processor_count))
    except Exception:
        sm = 64
    _SM_COUNT_CACHE[int(idx)] = sm
    return sm


def can_use_triton_dynamic_ra_tanh(
    x: Any,
    alpha: Any,
    shift: Optional[Any],
    weight: Optional[Any],
    bias: Optional[Any],
) -> bool:
    if not (
        HAS_TRITON
        and _HAS_TORCH
        and isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.numel() > 0
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and isinstance(alpha, torch.Tensor)
        and alpha.device == x.device
    ):
        return False
    for p in (shift, weight, bias):
        if p is not None and (not isinstance(p, torch.Tensor) or p.device != x.device):
            return False
    return True


def _launch_dyn_ra_tanh_fwd(
    x: Any,
    alpha: Any,
    shift: Optional[Any],
    weight: Optional[Any],
    bias: Optional[Any],
    D: int,
    b_val: float,
    *,
    wrap_fn: Any = None,
) -> Any:
    x_c = x if x.is_contiguous() else x.contiguous()
    n_rows = x_c.numel() // D
    block_d = min(512, max(16, triton.next_power_of_2(D)))
    even_d = (D % block_d) == 0
    num_c = (D + block_d - 1) // block_d
    w_c = (weight.contiguous() if weight is not None else x_c)
    b_c = (bias.contiguous() if bias is not None else x_c)
    s_c = (shift.contiguous() if shift is not None else x_c)
    a_c = alpha if alpha.is_contiguous() else alpha.contiguous()
    y = torch.empty_like(x_c)
    kern = wrap_fn(_dyn_ra_tanh_fwd_kernel) if wrap_fn is not None else _dyn_ra_tanh_fwd_kernel
    grid = lambda meta: (triton.cdiv(n_rows, meta["ROWS_PER_CTA"]), num_c)
    kern[grid](
        x_c, y, a_c, s_c, w_c, b_c, n_rows,
        D=D, b_val=float(b_val),
        HAS_SHIFT=shift is not None, HAS_WEIGHT=weight is not None, HAS_BIAS=bias is not None,
        EVEN_D=even_d, IS_FP16=(x_c.dtype == torch.float16), BLOCK_D=block_d,
        enable_fp_fusion=True,
    )
    return y


def _launch_dyn_ra_tanh_bwd(
    grad_y: Any,
    x: Any,
    alpha: Any,
    shift: Optional[Any],
    weight: Optional[Any],
    bias: Optional[Any],
    D: int,
    b_val: float,
    *,
    wrap_fn: Any = None,
) -> Tuple[Any, Any, Optional[Any], Optional[Any], Optional[Any]]:
    gy_c = grad_y if grad_y.is_contiguous() else grad_y.contiguous()
    x_c = x if x.is_contiguous() else x.contiguous()
    n_rows = x_c.numel() // D
    block_d = min(512, max(16, triton.next_power_of_2(D)))
    even_d = (D % block_d) == 0
    num_c = (D + block_d - 1) // block_d
    has_shift = shift is not None
    has_weight = weight is not None
    has_bias = bias is not None
    w_c = weight.contiguous() if has_weight else x_c
    s_c = shift.contiguous() if has_shift else x_c
    a_c = alpha if alpha.is_contiguous() else alpha.contiguous()

    dx = torch.empty_like(x_c)
    num_p = min(n_rows, max(_sm_count(x_c.device) * 2, 32))
    p_dw = torch.empty((num_p, D), device=x_c.device, dtype=torch.float32) if has_weight else dx
    p_db = torch.empty((num_p, D), device=x_c.device, dtype=torch.float32) if has_bias else dx
    p_da = torch.empty((num_p * num_c,), device=x_c.device, dtype=torch.float32)
    p_ds = torch.empty((num_p * num_c,), device=x_c.device, dtype=torch.float32) if has_shift else p_da

    bwd_kern = wrap_fn(_dyn_ra_tanh_bwd_kernel) if wrap_fn is not None else _dyn_ra_tanh_bwd_kernel
    bwd_kern[(num_p, num_c)](
        gy_c, x_c, a_c, s_c, w_c, dx, p_dw, p_db, p_da, p_ds, n_rows,
        D=D, b_val=float(b_val),
        HAS_SHIFT=has_shift, HAS_WEIGHT=has_weight, HAS_BIAS=has_bias,
        EVEN_D=even_d, IS_FP16=(x_c.dtype == torch.float16), BLOCK_D=block_d,
        enable_fp_fusion=True,
    )

    da = torch.empty_like(a_c)
    ds = torch.empty_like(s_c) if has_shift else None
    dw = torch.empty_like(w_c) if has_weight else None
    db = torch.empty_like(bias) if has_bias else None

    rd_blk = 256
    n_col_blks = triton.cdiv(D, rd_blk) if (has_weight or has_bias) else 0
    red_kern = wrap_fn(_dyn_ra_tanh_reduce_kernel) if wrap_fn is not None else _dyn_ra_tanh_reduce_kernel
    red_kern[(1 + n_col_blks,)](
        p_dw, p_db, p_da, p_ds,
        dw if dw is not None else da,
        db if db is not None else da,
        da,
        ds if ds is not None else da,
        num_p, num_p * num_c,
        D=D, HAS_WEIGHT=has_weight, HAS_BIAS=has_bias, HAS_SHIFT=has_shift,
        DW_IS_FP16=(dw is not None and dw.dtype == torch.float16),
        DB_IS_FP16=(db is not None and db.dtype == torch.float16),
        DA_IS_FP16=(da.dtype == torch.float16),
        DS_IS_FP16=(ds is not None and ds.dtype == torch.float16),
        BLOCK_P=64, BLOCK_D=rd_blk,
        enable_fp_fusion=True,
    )
    return dx, da, ds, dw, db


if _HAS_TORCH:
    class _DynamicRaTanhFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, alpha, shift, weight, bias, D: int, b_val: float):  # type: ignore[override]
            y = _launch_dyn_ra_tanh_fwd(x, alpha, shift, weight, bias, D, b_val)
            ctx.D = D
            ctx.b_val = b_val
            ctx.has_shift = shift is not None
            ctx.has_weight = weight is not None
            ctx.has_bias = bias is not None
            ctx.save_for_backward(x, alpha, shift, weight, bias)
            return y

        @staticmethod
        def backward(ctx, grad_y):  # type: ignore[override]
            x, alpha, shift_t, weight_t, bias_t = ctx.saved_tensors
            dx, da, ds, dw, db = _launch_dyn_ra_tanh_bwd(
                grad_y, x, alpha, shift_t, weight_t, bias_t, ctx.D, ctx.b_val,
            )
            return dx, da, ds, dw, db, None, None


_HAS_DYN_TANH_TRITON_OP: bool = bool(
    HAS_TRITON
    and _HAS_TORCH
    and torch is not None
    and hasattr(torch, "library")
    and hasattr(torch.library, "triton_op")
    and hasattr(torch.library, "wrap_triton")
)

if _HAS_DYN_TANH_TRITON_OP:
    from torch.library import triton_op, wrap_triton

    @triton_op("luminamoon::dynamic_ra_tanh_fwd", mutates_args={})
    def _dynamic_ra_tanh_fwd_op(
        x: torch.Tensor,
        alpha: torch.Tensor,
        shift: Optional[torch.Tensor],
        weight: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        D: int,
        b_val: float,
    ) -> torch.Tensor:
        return _launch_dyn_ra_tanh_fwd(x, alpha, shift, weight, bias, D, b_val, wrap_fn=wrap_triton)

    @triton_op("luminamoon::dynamic_ra_tanh_bwd", mutates_args={})
    def _dynamic_ra_tanh_bwd_op(
        grad_y: torch.Tensor,
        x: torch.Tensor,
        alpha: torch.Tensor,
        shift: Optional[torch.Tensor],
        weight: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        D: int,
        b_val: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dx, da, ds, dw, db = _launch_dyn_ra_tanh_bwd(
            grad_y, x, alpha, shift, weight, bias, D, b_val, wrap_fn=wrap_triton,
        )
        empty = x.new_empty(0)
        return (
            dx,
            da,
            ds if ds is not None else empty,
            dw if dw is not None else empty,
            db if db is not None else empty,
        )

    def _dyn_tanh_setup_context(ctx, inputs, output) -> None:
        x, alpha, shift, weight, bias, D, b_val = inputs
        ctx.D = int(D)
        ctx.b_val = float(b_val)
        ctx.has_shift = shift is not None
        ctx.has_weight = weight is not None
        ctx.has_bias = bias is not None
        ctx.save_for_backward(x, alpha, shift, weight, bias)

    def _dyn_tanh_autograd_bwd(ctx, grad_y: torch.Tensor):
        x, alpha, shift, weight, bias = ctx.saved_tensors
        dx, da, ds, dw, db = _dynamic_ra_tanh_bwd_op(
            grad_y, x, alpha,
            shift if ctx.has_shift else None,
            weight if ctx.has_weight else None,
            bias if ctx.has_bias else None,
            ctx.D, ctx.b_val,
        )
        return (
            dx,
            da,
            ds if ctx.has_shift else None,
            dw if ctx.has_weight else None,
            db if ctx.has_bias else None,
            None,
            None,
        )

    _dynamic_ra_tanh_fwd_op.register_autograd(  # type: ignore[attr-defined]
        _dyn_tanh_autograd_bwd, setup_context=_dyn_tanh_setup_context,
    )


def triton_dynamic_ra_tanh(
    x: Any,
    alpha: Any,
    shift: Optional[Any],
    weight: Optional[Any],
    bias: Optional[Any],
    D: int,
    b_val: float,
    *,
    compiling: bool = False,
) -> Any:
    """Run fused SM-agnostic Triton DynamicRaTanh (autograd-enabled; triton_op under torch.compile)."""
    if compiling and _HAS_DYN_TANH_TRITON_OP:
        return _dynamic_ra_tanh_fwd_op(x, alpha, shift, weight, bias, int(D), float(b_val))
    return _DynamicRaTanhFn.apply(x, alpha, shift, weight, bias, int(D), float(b_val))


__all__ = ["can_use_triton_dynamic_ra_tanh", "triton_dynamic_ra_tanh"]
