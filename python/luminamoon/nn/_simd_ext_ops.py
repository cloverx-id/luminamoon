"""Extended CPU Rust SIMD dispatch helpers for RaGELU, DynamicRa*, Hadamard, and E8M0/FP4."""

from __future__ import annotations

from typing import Any, Optional

from ._compat import _HAS_RUST_SIMD, _HAS_TORCH, _is_torch_compiling, _rs_engine, torch
from ._simd_ops import _cpu_ra_norm_bwd, _cpu_ra_tanh_bwd, _cpu_ra_tanh_fwd, _is_cpu_f32


def _no_grad_needed(*tensors: Optional[Any]) -> bool:
    return not (
        torch.is_grad_enabled()
        and any(t is not None and isinstance(t, torch.Tensor) and t.requires_grad for t in tensors)
    )


def _cpu_ra_gelu_fwd(x: Any) -> Optional[Any]:
    if not (_HAS_RUST_SIMD and not _is_torch_compiling() and hasattr(_rs_engine, "ra_gelu_f32_pyo3") and _is_cpu_f32(x)):
        return None
    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(x_c)
    _rs_engine.ra_gelu_f32_pyo3(x_c, out)
    return out


def _cpu_ra_gelu_bwd(grad_out: Any, x: Any) -> Optional[Any]:
    if not (
        _HAS_RUST_SIMD and not _is_torch_compiling()
        and hasattr(_rs_engine, "ra_gelu_bwd_f32_pyo3")
        and _is_cpu_f32(x) and _is_cpu_f32(grad_out) and grad_out.shape == x.shape
    ):
        return None
    g_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
    x_c = x if x.is_contiguous() else x.contiguous()
    dx = torch.empty_like(x_c)
    _rs_engine.ra_gelu_bwd_f32_pyo3(g_c, x_c, dx)
    return dx


def _cpu_ra_erf_fwd(x: Any) -> Optional[Any]:
    if not (
        _HAS_RUST_SIMD and not _is_torch_compiling()
        and hasattr(_rs_engine, "ra_erf_f32_pyo3")
        and _is_cpu_f32(x) and not (torch.is_grad_enabled() and x.requires_grad)
    ):
        return None
    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(x_c)
    _rs_engine.ra_erf_f32_pyo3(x_c, out)
    return out


def _cpu_dynamic_ra_tanh_fwd(
    x: Any, alpha: Any, shift: Optional[Any], weight: Optional[Any], bias: Optional[Any], cols: int, b: float,
) -> Optional[Any]:
    if not (
        _HAS_RUST_SIMD and not _is_torch_compiling()
        and hasattr(_rs_engine, "dynamic_ra_tanh_f32_pyo3")
        and _is_cpu_f32(x) and _is_cpu_f32(alpha)
        and (shift is None or _is_cpu_f32(shift))
        and (weight is None or _is_cpu_f32(weight))
        and (bias is None or _is_cpu_f32(bias))
        and cols > 0 and x.numel() % cols == 0
    ):
        return None
    if _no_grad_needed(x, alpha, shift, weight, bias):
        x_c = x if x.is_contiguous() else x.contiguous()
        w_c = weight.reshape(cols).contiguous() if weight is not None else None
        b_c = bias.reshape(cols).contiguous() if bias is not None else None
        out = torch.empty_like(x_c)
        _rs_engine.dynamic_ra_tanh_f32_pyo3(
            x_c, out, float(alpha.item()), float(shift.item()) if shift is not None else 0.0, w_c, b_c, cols, float(b),
        )
        return out
    return _DynamicRaTanhCPUFn.apply(x, alpha, shift, weight, bias, cols, float(b))


def _cpu_dynamic_ra_erf_fwd(
    x: Any, alpha: Any, shift: Optional[Any], weight: Optional[Any], bias: Optional[Any], cols: int,
) -> Optional[Any]:
    if not (
        _HAS_RUST_SIMD and not _is_torch_compiling()
        and hasattr(_rs_engine, "dynamic_ra_erf_f32_pyo3")
        and _is_cpu_f32(x) and _is_cpu_f32(alpha)
        and (shift is None or _is_cpu_f32(shift))
        and (weight is None or _is_cpu_f32(weight))
        and (bias is None or _is_cpu_f32(bias))
        and cols > 0 and x.numel() % cols == 0
    ):
        return None
    if _no_grad_needed(x, alpha, shift, weight, bias):
        x_c = x if x.is_contiguous() else x.contiguous()
        w_c = weight.reshape(cols).contiguous() if weight is not None else None
        b_c = bias.reshape(cols).contiguous() if bias is not None else None
        out = torch.empty_like(x_c)
        _rs_engine.dynamic_ra_erf_f32_pyo3(
            x_c, out, float(alpha.item()), float(shift.item()) if shift is not None else 0.0, w_c, b_c, cols,
        )
        return out
    return _DynamicRaErfCPUFn.apply(x, alpha, shift, weight, bias, cols)


def _cpu_hadamard_h16_fwd(x: Any) -> Optional[Any]:
    if not (
        _HAS_RUST_SIMD and not _is_torch_compiling()
        and hasattr(_rs_engine, "hadamard_h16_f32_pyo3")
        and _is_cpu_f32(x) and x.shape[-1] % 16 == 0
        and _no_grad_needed(x)
    ):
        return None
    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(x_c)
    _rs_engine.hadamard_h16_f32_pyo3(x_c, out)
    return out


def _cpu_hadamard_ranorm_h16_fwd(
    x: Any, weight: Optional[Any], bias: Optional[Any], cols: int, eps: float, inverse_transform: bool,
) -> Optional[Any]:
    if not (
        _HAS_RUST_SIMD and not _is_torch_compiling()
        and hasattr(_rs_engine, "hadamard_ranorm_h16_f32_pyo3")
        and _is_cpu_f32(x) and cols > 0 and cols % 16 == 0 and x.numel() % cols == 0
        and (weight is None or _is_cpu_f32(weight))
        and (bias is None or _is_cpu_f32(bias))
    ):
        return None
    if _no_grad_needed(x, weight, bias):
        x_c = x if x.is_contiguous() else x.contiguous()
        w_c = (weight if weight.is_contiguous() else weight.contiguous()) if weight is not None else None
        b_c = (bias if bias.is_contiguous() else bias.contiguous()) if bias is not None else None
        out = torch.empty_like(x_c)
        _rs_engine.hadamard_ranorm_h16_f32_pyo3(x_c, out, w_c, b_c, cols, float(eps), bool(inverse_transform))
        return out
    return _HadamardRaNormH16CPUFn.apply(x, weight, bias, cols, float(eps), bool(inverse_transform))


def _cpu_quantize_e8m0(x: Any, fmt: str, block_size: int) -> Optional[Any]:
    if not (
        _HAS_RUST_SIMD and not _is_torch_compiling()
        and hasattr(_rs_engine, "quantize_e8m0_f32_pyo3")
        and isinstance(x, torch.Tensor) and x.device.type == "cpu"
        and fmt in ("fp4", "fp4_e2m1", "fp16") and block_size > 0
    ):
        return None
    x_c = x.to(torch.float32).contiguous() if (x.dtype != torch.float32 or not x.is_contiguous()) else x
    out = torch.empty_like(x_c)
    _rs_engine.quantize_e8m0_f32_pyo3(x_c, out, int(block_size), fmt == "fp16")
    return out


def _cpu_quantize_fp4_2d(weight: Any, block_size: int) -> Optional[Any]:
    if not (
        _HAS_RUST_SIMD and not _is_torch_compiling()
        and hasattr(_rs_engine, "quantize_fp4_2d_f32_pyo3")
        and isinstance(weight, torch.Tensor) and weight.device.type == "cpu"
        and weight.ndim == 2 and block_size > 0
    ):
        return None
    w_c = weight.to(torch.float32).contiguous() if (weight.dtype != torch.float32 or not weight.is_contiguous()) else weight
    out = torch.empty_like(w_c)
    _rs_engine.quantize_fp4_2d_f32_pyo3(w_c, out, int(w_c.shape[0]), int(w_c.shape[1]), int(block_size))
    return out


if _HAS_TORCH and torch is not None:

    class _DynamicRaTanhCPUFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any, alpha: Any, shift: Any, weight: Any, bias: Any, cols: int, b: float) -> Any:
            x_c = x if x.is_contiguous() else x.contiguous()
            w_c = weight.reshape(cols).contiguous() if weight is not None else None
            b_c = bias.reshape(cols).contiguous() if bias is not None else None
            out = torch.empty_like(x_c)
            _rs_engine.dynamic_ra_tanh_f32_pyo3(
                x_c, out, float(alpha.item()), float(shift.item()) if shift is not None else 0.0, w_c, b_c, cols, b,
            )
            ctx.save_for_backward(x_c, alpha, shift, weight)
            ctx.has_bias = bias is not None
            ctx.cols = cols
            ctx.b = b
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> Any:  # type: ignore[override]
            x, alpha, shift, weight = ctx.saved_tensors
            z = x * alpha + (shift if shift is not None else 0.0)
            y_act = _cpu_ra_tanh_fwd(z, ctx.b)
            gy = grad_out * weight if weight is not None else grad_out
            dz = _cpu_ra_tanh_bwd(gy, z, ctx.b)
            dx = dz * alpha if ctx.needs_input_grad[0] else None
            d_alpha = (dz * x).sum().reshape_as(alpha) if ctx.needs_input_grad[1] else None
            d_shift = dz.sum().reshape_as(shift) if (shift is not None and ctx.needs_input_grad[2]) else None
            reduce_dims = tuple(range(grad_out.ndim - weight.ndim)) if weight is not None else ()
            if weight is not None and ctx.needs_input_grad[3]:
                prod = grad_out * y_act
                dw = (prod.sum(dim=reduce_dims) if reduce_dims else prod).reshape_as(weight)
            else:
                dw = None
            if ctx.has_bias and weight is not None and ctx.needs_input_grad[4]:
                db = (grad_out.sum(dim=reduce_dims) if reduce_dims else grad_out).reshape_as(weight)
            else:
                db = None
            return dx, d_alpha, d_shift, dw, db, None, None

    class _DynamicRaErfCPUFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any, alpha: Any, shift: Any, weight: Any, bias: Any, cols: int) -> Any:
            x_c = x if x.is_contiguous() else x.contiguous()
            w_c = weight.reshape(cols).contiguous() if weight is not None else None
            b_c = bias.reshape(cols).contiguous() if bias is not None else None
            out = torch.empty_like(x_c)
            _rs_engine.dynamic_ra_erf_f32_pyo3(
                x_c, out, float(alpha.item()), float(shift.item()) if shift is not None else 0.0, w_c, b_c, cols,
            )
            ctx.save_for_backward(x_c, alpha, shift, weight)
            ctx.has_bias = bias is not None
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> Any:  # type: ignore[override]
            x, alpha, shift, weight = ctx.saved_tensors
            z = x * alpha + (shift if shift is not None else 0.0)
            az = torch.where(z >= 0.0, z, -z).clamp(max=256.0)
            p = 1.0 + az * (0.278393 + az * (0.230389 + az * (0.000972 + az * 0.078108)))
            dp = 0.278393 + az * (2.0 * 0.230389 + az * (3.0 * 0.000972 + az * 4.0 * 0.078108))
            inv_p = 1.0 / p
            inv_p2 = inv_p * inv_p
            y_act = torch.where(z >= 0.0, 1.0 - inv_p2 * inv_p2, -(1.0 - inv_p2 * inv_p2))
            deriv = torch.where(z.abs() <= 256.0, 4.0 * dp * (inv_p2 * inv_p2 * inv_p), torch.zeros_like(z))
            gy = grad_out * weight if weight is not None else grad_out
            dz = gy * deriv
            dx = dz * alpha if ctx.needs_input_grad[0] else None
            d_alpha = (dz * x).sum().reshape_as(alpha) if ctx.needs_input_grad[1] else None
            d_shift = dz.sum().reshape_as(shift) if (shift is not None and ctx.needs_input_grad[2]) else None
            reduce_dims = tuple(range(grad_out.ndim - weight.ndim)) if weight is not None else ()
            if weight is not None and ctx.needs_input_grad[3]:
                prod = grad_out * y_act
                dw = (prod.sum(dim=reduce_dims) if reduce_dims else prod).reshape_as(weight)
            else:
                dw = None
            if ctx.has_bias and weight is not None and ctx.needs_input_grad[4]:
                db = (grad_out.sum(dim=reduce_dims) if reduce_dims else grad_out).reshape_as(weight)
            else:
                db = None
            return dx, d_alpha, d_shift, dw, db, None

    class _HadamardRaNormH16CPUFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any, weight: Any, bias: Any, cols: int, eps: float, inv: bool) -> Any:
            x_c = x if x.is_contiguous() else x.contiguous()
            w_c = (weight if weight.is_contiguous() else weight.contiguous()) if weight is not None else None
            b_c = (bias if bias.is_contiguous() else bias.contiguous()) if bias is not None else None
            out = torch.empty_like(x_c)
            _rs_engine.hadamard_ranorm_h16_f32_pyo3(x_c, out, w_c, b_c, cols, eps, inv)
            ctx.save_for_backward(x_c, w_c)
            ctx.cols, ctx.eps, ctx.inv = cols, eps, inv
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> Any:  # type: ignore[override]
            x_c, w_c = ctx.saved_tensors
            go_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
            if ctx.inv:
                gy = torch.empty_like(go_c)
                _rs_engine.hadamard_h16_f32_pyo3(go_c, gy)
            else:
                gy = go_c
            rot_x = torch.empty_like(x_c)
            _rs_engine.hadamard_h16_f32_pyo3(x_c, rot_x)
            res = _cpu_ra_norm_bwd(gy, rot_x, w_c, bool(ctx.needs_input_grad[1]), bool(ctx.needs_input_grad[2]), ctx.eps)
            assert res is not None
            d_rot, dw, db = res
            dx = None
            if ctx.needs_input_grad[0]:
                dx = torch.empty_like(d_rot)
                _rs_engine.hadamard_h16_f32_pyo3(d_rot, dx)
            return dx, dw, db, None, None, None


def _cpu_pos_ra_gate_fwd(z: Any, b: float) -> Optional[Any]:
    if not (
        _HAS_RUST_SIMD and not _is_torch_compiling()
        and hasattr(_rs_engine, "pos_ra_gate_f32_pyo3")
        and _is_cpu_f32(z) and _no_grad_needed(z)
    ):
        return None
    z_c = z if z.is_contiguous() else z.contiguous()
    out = torch.empty_like(z_c)
    _rs_engine.pos_ra_gate_f32_pyo3(z_c, out, float(b))
    return out


def _cpu_tmac_2bit_gemv(
    x: Any, packed_weights: Any, row_scales: Any, in_features: int, bias: Optional[Any] = None,
) -> Optional[Any]:
    if not (
        _HAS_RUST_SIMD and not _is_torch_compiling()
        and hasattr(_rs_engine, "tmac_2bit_gemv_batch_f32_pyo3")
        and isinstance(x, torch.Tensor) and x.device.type == "cpu"
        and isinstance(packed_weights, torch.Tensor) and packed_weights.device.type == "cpu"
        and packed_weights.dtype == torch.uint8
        and isinstance(row_scales, torch.Tensor) and row_scales.device.type == "cpu"
        and (bias is None or (isinstance(bias, torch.Tensor) and bias.device.type == "cpu"))
        and _no_grad_needed(x, row_scales, bias)
    ):
        return None
    orig_shape = x.shape[:-1]
    orig_dtype = x.dtype
    x2d = x.reshape(-1, in_features).to(torch.float32).contiguous()
    batch = int(x2d.shape[0])
    out_features = int(packed_weights.shape[0])
    pw_c = packed_weights if packed_weights.is_contiguous() else packed_weights.contiguous()
    sc_c = row_scales.to(torch.float32).contiguous()
    bi_c = bias.to(torch.float32).contiguous() if bias is not None else None
    out = torch.empty((batch, out_features), device=x2d.device, dtype=torch.float32)
    _rs_engine.tmac_2bit_gemv_batch_f32_pyo3(x2d, pw_c, sc_c, bi_c, out, batch, int(in_features), out_features)
    return out.reshape(*orig_shape, out_features).to(orig_dtype)


__all__ = [
    "_cpu_ra_gelu_fwd",
    "_cpu_ra_gelu_bwd",
    "_cpu_ra_erf_fwd",
    "_cpu_pos_ra_gate_fwd",
    "_cpu_tmac_2bit_gemv",
    "_cpu_dynamic_ra_tanh_fwd",
    "_cpu_dynamic_ra_erf_fwd",
    "_cpu_hadamard_h16_fwd",
    "_cpu_hadamard_ranorm_h16_fwd",
    "_cpu_quantize_e8m0",
    "_cpu_quantize_fp4_2d",
]
