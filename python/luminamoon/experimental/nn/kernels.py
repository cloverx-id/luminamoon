from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Tuple

import torch

from luminamoon.nn._compat import _is_torch_compiling, is_triton_available

_TRITON_H16_KERNEL: Any = None
_HRN_FWD_KERNEL: Any = None
_HRN_BWD_KERNEL: Any = None
_HRN_REDUCE_KERNEL: Any = None

if not TYPE_CHECKING and is_triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _fwht16_reg(v, B16: tl.constexpr, BLOCK_SIZE: tl.constexpr):
        # 4-stage coalesced register-resident Walsh-Hadamard butterfly (exact 0.25 = 2^-2 scaling).
        a, b = tl.split(tl.reshape(v, (B16, 8, 2)))
        v = tl.reshape(tl.join(a + b, a - b), (B16, 16))
        t = tl.permute(tl.reshape(v, (B16, 4, 2, 2)), (0, 1, 3, 2))
        a, b = tl.split(t)
        v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (B16, 16))
        t = tl.permute(tl.reshape(v, (B16, 2, 2, 4)), (0, 1, 3, 2))
        a, b = tl.split(t)
        v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (B16, 16))
        t = tl.permute(tl.reshape(v, (B16, 2, 8)), (0, 2, 1))
        a, b = tl.split(t)
        v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (BLOCK_SIZE,))
        return v * 0.25

    @triton.jit
    def _triton_h16_block_kernel(
        x_ptr,
        y_ptr,
        n_elements,
        IS_FP16: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        B16: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = _fwht16_reg(x, B16, BLOCK_SIZE)
        if IS_FP16:
            out = tl.where(out == out, tl.maximum(tl.minimum(out, 65504.0), -65504.0), out)
        tl.store(y_ptr + offs, out, mask=mask)

    def _prune_hrn_fwd_configs(configs: Any, named_args: Any, **kwargs: Any) -> Any:
        block_size = int(named_args.get("BLOCK_SIZE", kwargs.get("BLOCK_SIZE", 512)))
        if block_size <= 1024:
            kept = [c for c in configs if c.num_warps == 2]
        else:
            kept = [c for c in configs if c.num_warps >= 4]
        return kept if kept else configs[-1:]

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=2, num_stages=2),
            triton.Config({}, num_warps=4, num_stages=2),
            triton.Config({}, num_warps=8, num_stages=2),
        ],
        key=["D", "INVERSE", "HAS_BIAS"],
        prune_configs_by={"early_config_prune": _prune_hrn_fwd_configs},
    )
    @triton.jit
    def _hadamard_ranorm_fwd_kernel(
        x_ptr,
        y_ptr,
        w_ptr,
        b_ptr,
        inv_d_ptr,
        n_rows,
        D: tl.constexpr,
        eps: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        INVERSE: tl.constexpr,
        EVEN_D: tl.constexpr,
        IS_FP16: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        B16: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_p = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask_c = cols < D
        inv_d_const = 1.0 / D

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

        rows_per_p = (n_rows + num_p - 1) // num_p
        row_start = pid * rows_per_p
        row_end = tl.minimum(row_start + rows_per_p, n_rows)
        for row_idx in range(row_start, row_end):
            off = row_idx.to(tl.int64) * D
            x = (
                tl.load(x_ptr + off + cols).to(tl.float32)
                if EVEN_D
                else tl.load(x_ptr + off + cols, mask=mask_c, other=0.0).to(tl.float32)
            )
            xr = _fwht16_reg(x, B16, BLOCK_SIZE)
            if not EVEN_D:
                xr = tl.where(mask_c, xr, 0.0)
            inv_d = 1.0 / (tl.sum(tl.abs(xr) * inv_d_const, axis=0) + eps)
            tl.store(inv_d_ptr + row_idx, inv_d)
            yr = xr * inv_d
            if HAS_WEIGHT:
                yr = yr * w
            if HAS_BIAS:
                yr = yr + bias
            if not EVEN_D:
                yr = tl.where(mask_c, yr, 0.0)
            out = _fwht16_reg(yr, B16, BLOCK_SIZE) if INVERSE else yr
            if IS_FP16:
                out = tl.where(out == out, tl.maximum(tl.minimum(out, 65504.0), -65504.0), out)
            if EVEN_D:
                tl.store(y_ptr + off + cols, out)
            else:
                tl.store(y_ptr + off + cols, out, mask=mask_c)

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=2),
            triton.Config({}, num_warps=2, num_stages=2),
            triton.Config({}, num_warps=8, num_stages=2),
        ],
        key=["D", "INVERSE", "HAS_BIAS"],
    )
    @triton.jit
    def _hadamard_ranorm_bwd_kernel(
        gy_ptr,
        x_ptr,
        w_ptr,
        inv_d_ptr,
        dx_ptr,
        p_dw_ptr,
        p_db_ptr,
        n_rows,
        D: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        INVERSE: tl.constexpr,
        EVEN_D: tl.constexpr,
        IS_FP16: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        B16: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_p = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask_c = cols < D
        inv_d_const = 1.0 / D

        if HAS_WEIGHT:
            w = (
                tl.load(w_ptr + cols).to(tl.float32)
                if EVEN_D
                else tl.load(w_ptr + cols, mask=mask_c, other=1.0).to(tl.float32)
            )
            dw_acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        if HAS_BIAS:
            db_acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

        rows_per_p = (n_rows + num_p - 1) // num_p
        row_start = pid * rows_per_p
        row_end = tl.minimum(row_start + rows_per_p, n_rows)

        for row_idx in range(row_start, row_end):
            off = row_idx.to(tl.int64) * D
            if EVEN_D:
                gy = tl.load(gy_ptr + off + cols).to(tl.float32)
                x = tl.load(x_ptr + off + cols).to(tl.float32)
            else:
                gy = tl.load(gy_ptr + off + cols, mask=mask_c, other=0.0).to(tl.float32)
                x = tl.load(x_ptr + off + cols, mask=mask_c, other=0.0).to(tl.float32)
            inv_d = tl.load(inv_d_ptr + row_idx).to(tl.float32)
            xr = _fwht16_reg(x, B16, BLOCK_SIZE)
            gyr = _fwht16_reg(gy, B16, BLOCK_SIZE) if INVERSE else gy
            if not EVEN_D:
                xr = tl.where(mask_c, xr, 0.0)
                gyr = tl.where(mask_c, gyr, 0.0)
            x_hat = xr * inv_d
            if HAS_WEIGHT:
                dy_w = gyr * w
                dw_acc += gyr * x_hat
            else:
                dy_w = gyr
            if HAS_BIAS:
                db_acc += gyr
            c = tl.sum(dy_w * x_hat, axis=0) * inv_d_const
            sgn = (xr > 0.0).to(tl.float32) - (xr < 0.0).to(tl.float32)
            dxr = inv_d * (dy_w - sgn * c)
            if not EVEN_D:
                dxr = tl.where(mask_c, dxr, 0.0)
            dx = _fwht16_reg(dxr, B16, BLOCK_SIZE)
            if IS_FP16:
                dx = tl.where(dx == dx, tl.maximum(tl.minimum(dx, 65504.0), -65504.0), dx)
            if EVEN_D:
                tl.store(dx_ptr + off + cols, dx)
            else:
                tl.store(dx_ptr + off + cols, dx, mask=mask_c)

        pid_off = pid.to(tl.int64) * D
        if HAS_WEIGHT:
            tl.store(p_dw_ptr + pid_off + cols, dw_acc, mask=mask_c)
        if HAS_BIAS:
            tl.store(p_db_ptr + pid_off + cols, db_acc, mask=mask_c)

    @triton.jit
    def _hadamard_ranorm_reduce_kernel(
        p_dw_ptr,
        p_db_ptr,
        dw_ptr,
        db_ptr,
        num_p,
        D: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        DW_IS_FP16: tl.constexpr,
        DB_IS_FP16: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = pid * BLOCK_D + tl.arange(0, BLOCK_D)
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

    _TRITON_H16_KERNEL = _triton_h16_block_kernel
    _HRN_FWD_KERNEL = _hadamard_ranorm_fwd_kernel
    _HRN_BWD_KERNEL = _hadamard_ranorm_bwd_kernel
    _HRN_REDUCE_KERNEL = _hadamard_ranorm_reduce_kernel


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


def is_triton_h16_available() -> bool:
    """Return True if the experimental Triton H_16 CUDA kernel is compiled and available."""
    return _TRITON_H16_KERNEL is not None and torch.cuda.is_available()


def can_use_triton_hadamard_ranorm(
    x: Any,
    weight: Optional[Any],
    bias: Optional[Any],
    block_size: int,
) -> bool:
    if not (
        _HRN_FWD_KERNEL is not None
        and block_size == 16
        and isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.ndim >= 1
        and x.numel() > 0
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and x.shape[-1] % 16 == 0
        and x.shape[-1] <= 8192
    ):
        return False
    if weight is not None and (not isinstance(weight, torch.Tensor) or weight.device != x.device):
        return False
    if bias is not None and (not isinstance(bias, torch.Tensor) or bias.device != x.device):
        return False
    return True


def _launch_triton_h16(x: torch.Tensor, *, wrap_fn: Any = None) -> torch.Tensor:
    if _TRITON_H16_KERNEL is None or not x.is_cuda:
        raise RuntimeError("Triton H_16 kernel requires CUDA and Triton.")
    if x.ndim < 1 or x.shape[-1] % 16 != 0:
        raise ValueError(f"triton_h16_transform requires x.shape[-1] divisible by 16, got shape {tuple(x.shape)}.")
    if x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"triton_h16_transform supports float32/bfloat16/float16, got {x.dtype}.")
    if x.numel() == 0:
        return x.clone()
    x_contig = x if x.is_contiguous() else x.contiguous()
    y = torch.empty_like(x_contig)
    n_elements = x_contig.numel()
    block_size = 1024
    grid = ((n_elements + block_size - 1) // block_size,)
    kern = wrap_fn(_TRITON_H16_KERNEL) if wrap_fn is not None else _TRITON_H16_KERNEL
    kern[grid](
        x_contig, y, n_elements,
        IS_FP16=(x_contig.dtype == torch.float16),
        BLOCK_SIZE=block_size, B16=block_size // 16,
        num_warps=4, enable_fp_fusion=True,
    )
    return y


def _launch_hrn_fwd(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
    inverse: bool,
    *,
    wrap_fn: Any = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    import triton

    x_c = x if x.is_contiguous() else x.contiguous()
    D = x_c.shape[-1]
    n_rows = x_c.numel() // D
    bs = max(16, triton.next_power_of_2(D))
    even_d = D == bs
    is_fp16 = x_c.dtype == torch.float16
    eff_eps = max(float(eps), 2e-5) if is_fp16 else float(eps)
    w_c = weight.contiguous() if weight is not None else x_c
    b_c = bias.contiguous() if bias is not None else x_c
    y = torch.empty_like(x_c)
    inv_d = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)
    num_p = min(n_rows, max(_sm_count(x_c.device) * 4, 32))
    kern = wrap_fn(_HRN_FWD_KERNEL) if wrap_fn is not None else _HRN_FWD_KERNEL
    kern[(num_p,)](
        x_c, y, w_c, b_c, inv_d, n_rows,
        D=D, eps=eff_eps,
        HAS_WEIGHT=weight is not None, HAS_BIAS=bias is not None,
        INVERSE=inverse, EVEN_D=even_d, IS_FP16=is_fp16,
        BLOCK_SIZE=bs, B16=bs // 16,
        enable_fp_fusion=True,
    )
    return y, inv_d


def _launch_hrn_bwd(
    grad_y: torch.Tensor,
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    inv_d: torch.Tensor,
    inverse: bool,
    *,
    wrap_fn: Any = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    import triton

    gy_c = grad_y if grad_y.is_contiguous() else grad_y.contiguous()
    x_c = x if x.is_contiguous() else x.contiguous()
    D = x_c.shape[-1]
    n_rows = x_c.numel() // D
    bs = max(16, triton.next_power_of_2(D))
    even_d = D == bs
    is_fp16 = x_c.dtype == torch.float16
    has_w = weight is not None
    has_b = bias is not None
    w_c = weight.contiguous() if has_w else x_c
    dx = torch.empty_like(x_c)
    num_p = min(n_rows, max(_sm_count(x_c.device) * 4, 32))
    p_dw = torch.empty((num_p, D), device=x_c.device, dtype=torch.float32) if has_w else dx
    p_db = torch.empty((num_p, D), device=x_c.device, dtype=torch.float32) if has_b else dx
    bwd_kern = wrap_fn(_HRN_BWD_KERNEL) if wrap_fn is not None else _HRN_BWD_KERNEL
    bwd_kern[(num_p,)](
        gy_c, x_c, w_c, inv_d, dx, p_dw, p_db, n_rows,
        D=D, HAS_WEIGHT=has_w, HAS_BIAS=has_b,
        INVERSE=inverse, EVEN_D=even_d, IS_FP16=is_fp16,
        BLOCK_SIZE=bs, B16=bs // 16,
        enable_fp_fusion=True,
    )
    dw = torch.empty_like(w_c) if has_w else None
    db = torch.empty_like(bias) if has_b else None
    if has_w or has_b:
        rd_blk = 256
        red_kern = wrap_fn(_HRN_REDUCE_KERNEL) if wrap_fn is not None else _HRN_REDUCE_KERNEL
        red_kern[(triton.cdiv(D, rd_blk),)](
            p_dw, p_db,
            dw if dw is not None else dx,
            db if db is not None else dx,
            num_p, D=D, HAS_WEIGHT=has_w, HAS_BIAS=has_b,
            DW_IS_FP16=(dw is not None and dw.dtype == torch.float16),
            DB_IS_FP16=(db is not None and db.dtype == torch.float16),
            BLOCK_P=64, BLOCK_D=rd_blk,
            enable_fp_fusion=True,
        )
    return dx, dw, db


class _TritonH16Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return _launch_triton_h16(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return _launch_triton_h16(grad_output)


class _HadamardRaNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps: float, inverse: bool):  # type: ignore[override]
        y, inv_d = _launch_hrn_fwd(x, weight, bias, eps, inverse)
        ctx.inverse = inverse
        ctx.has_w = weight is not None
        ctx.has_b = bias is not None
        ctx.save_for_backward(x, weight, bias, inv_d)
        return y

    @staticmethod
    def backward(ctx, grad_y):  # type: ignore[override]
        x, w_t, b_t, inv_d = ctx.saved_tensors
        dx, dw, db = _launch_hrn_bwd(grad_y, x, w_t, b_t, inv_d, ctx.inverse)
        return dx, dw, db, None, None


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
        return _launch_triton_h16(x, wrap_fn=wrap_triton)

    def _triton_h16_setup_context(ctx, inputs, output) -> None:
        return None

    def _triton_h16_backward(ctx, grad_output: torch.Tensor):
        return (_triton_h16_op(grad_output),)

    _triton_h16_op.register_autograd(_triton_h16_backward, setup_context=_triton_h16_setup_context)  # type: ignore[attr-defined]

    @triton_op("luminamoon_exp::hadamard_ranorm_fwd", mutates_args={})
    def _hadamard_ranorm_fwd_op(
        x: torch.Tensor,
        weight: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        eps: float,
        inverse: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _launch_hrn_fwd(x, weight, bias, eps, inverse, wrap_fn=wrap_triton)

    @triton_op("luminamoon_exp::hadamard_ranorm_bwd", mutates_args={})
    def _hadamard_ranorm_bwd_op(
        grad_y: torch.Tensor,
        x: torch.Tensor,
        weight: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        inv_d: torch.Tensor,
        inverse: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dx, dw, db = _launch_hrn_bwd(grad_y, x, weight, bias, inv_d, inverse, wrap_fn=wrap_triton)
        empty = x.new_empty(0)
        return dx, (dw if dw is not None else empty), (db if db is not None else empty)

    def _hrn_setup_context(ctx, inputs, output) -> None:
        x, weight, bias, _eps, inverse = inputs
        _y, inv_d = output
        ctx.inverse = bool(inverse)
        ctx.has_w = weight is not None
        ctx.has_b = bias is not None
        ctx.save_for_backward(x, weight, bias, inv_d)

    def _hrn_autograd_bwd(ctx, grad_y: torch.Tensor, _grad_inv_d: torch.Tensor):
        x, weight, bias, inv_d = ctx.saved_tensors
        dx, dw, db = _hadamard_ranorm_bwd_op(
            grad_y, x,
            weight if ctx.has_w else None,
            bias if ctx.has_b else None,
            inv_d, ctx.inverse,
        )
        return dx, (dw if ctx.has_w else None), (db if ctx.has_b else None), None, None

    _hadamard_ranorm_fwd_op.register_autograd(_hrn_autograd_bwd, setup_context=_hrn_setup_context)  # type: ignore[attr-defined]


def triton_h16_transform(x: torch.Tensor) -> torch.Tensor:
    """Run the coalesced Triton H_16 orthonormal transform on a CUDA tensor."""
    if _HAS_EXP_H16_CUSTOM_OP and _is_torch_compiling():
        return _triton_h16_op(x)
    return _TritonH16Fn.apply(x)


def triton_hadamard_ranorm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
    inverse: bool,
) -> torch.Tensor:
    """Run 1-pass SRAM-fused H_16 -> RaNorm -> [H_16] Triton kernel."""
    if _HAS_EXP_H16_CUSTOM_OP and _is_torch_compiling():
        y, _inv_d = _hadamard_ranorm_fwd_op(x, weight, bias, float(eps), bool(inverse))
        return y
    return _HadamardRaNormFn.apply(x, weight, bias, float(eps), bool(inverse))


__all__ = [
    "can_use_triton_hadamard_ranorm",
    "is_triton_h16_available",
    "triton_h16_transform",
    "triton_hadamard_ranorm",
]
