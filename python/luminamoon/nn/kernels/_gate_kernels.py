"""Fused SM-agnostic Triton kernels for pos_ra_gate and DirectiveGate FiLM modulation."""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Optional, Tuple

from ._base import HAS_TRITON, _HAS_TORCH, _dev_idx, _int_spec, _launch_ck_direct, _ptr_aligned, _store_ck, tl, torch, triton

_GATE_CK_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

if TYPE_CHECKING:
    _pos_ra_gate_fwd_kernel: Any = None
    _pos_ra_gate_bwd_kernel: Any = None
    _directive_gate_fwd_kernel: Any = None
    _directive_gate_bwd_kernel: Any = None
elif HAS_TRITON:

    @triton.jit
    def _pos_ra_gate_fwd_kernel(x_ptr, out_ptr, n_elements, b_val, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        z = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        abs_z = tl.abs(z)
        is_sat = (abs_z == float("inf")) | ((abs_z > 1e18) & (b_val < abs_z * 1e-9))
        z_safe = tl.where(is_sat, 0.0, z)
        abs_s = tl.abs(z_safe)
        inv_m = 1.0 / tl.maximum(b_val, abs_s)
        ub = b_val * inv_m
        ua = abs_s * inv_m
        inv_dn = 1.0 / (ub * (ub + ua) + ua * ua)
        q = (0.5 * ub * ub) * inv_dn
        core = tl.where(z_safe >= 0.0, 1.0 - q, q)
        out = tl.where(is_sat, tl.where(z > 0.0, 1.0, 0.0), core)
        out = tl.where(z == z, out, z)
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _pos_ra_gate_bwd_kernel(g_ptr, x_ptr, dx_ptr, n_elements, b_val, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        z = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        abs_z = tl.abs(z)
        is_sat = (abs_z == float("inf")) | ((abs_z > 1e18) & (b_val < abs_z * 1e-9))
        z_safe = tl.where(is_sat, 0.0, z)
        abs_s = tl.abs(z_safe)
        inv_m = 1.0 / tl.maximum(b_val, abs_s)
        ub = b_val * inv_m
        ua = abs_s * inv_m
        inv_dn = 1.0 / (ub * (ub + ua) + ua * ua)
        q = (0.5 * ub * ub) * inv_dn
        deriv = tl.where(is_sat, 0.0, q * (ub + 2.0 * ua) * inv_m * inv_dn)
        dx = tl.where(z == z, g * deriv, z)
        tl.store(dx_ptr + offs, dx, mask=mask)

    @triton.jit
    def _directive_gate_fwd_kernel(
        h_ptr, d_ptr, gamma_ptr, beta_ptr, scale_ptr, out_ptr,
        B, L, D, eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // L
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        h_off = row.to(tl.int64) * D + cols
        b_off = b.to(tl.int64) * D + cols

        h = tl.load(h_ptr + h_off, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(d_ptr + b_off, mask=mask, other=0.0).to(tl.float32)
        gam = tl.load(gamma_ptr + b_off, mask=mask, other=0.0).to(tl.float32)
        bet = tl.load(beta_ptr + b_off, mask=mask, other=0.0).to(tl.float32)
        lscale = tl.load(scale_ptr).to(tl.float32)

        dot = tl.sum(h * d, axis=0)
        nh = tl.sqrt(tl.sum(h * h, axis=0))
        nd = tl.sqrt(tl.sum(d * d, axis=0))
        denom = tl.maximum(nh * nd, eps)
        align = dot / denom
        gate = tl.sigmoid(lscale * align)
        out = h * (0.25 + 1.75 * gate) * (1.0 + gam) + gate * bet
        tl.store(out_ptr + h_off, out, mask=mask)

    @triton.jit
    def _directive_gate_bwd_kernel(
        go_ptr, h_ptr, d_ptr, gamma_ptr, beta_ptr, scale_ptr,
        gh_ptr, pd_ptr, pgam_ptr, pbet_ptr, psc_ptr,
        B, L, D, n_chunks, eps,
        ROWS_PER_CTA: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0)
        chunk_id = tl.program_id(1)
        l_start = chunk_id * ROWS_PER_CTA
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        b_off = b.to(tl.int64) * D + cols

        d = tl.load(d_ptr + b_off, mask=mask, other=0.0).to(tl.float32)
        gam = tl.load(gamma_ptr + b_off, mask=mask, other=0.0).to(tl.float32)
        bet = tl.load(beta_ptr + b_off, mask=mask, other=0.0).to(tl.float32)
        lscale = tl.load(scale_ptr).to(tl.float32)
        nd2 = tl.sum(d * d, axis=0)
        nd = tl.sqrt(nd2)
        one_p_gam = 1.0 + gam

        acc_d = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_gam = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_bet = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_sc = 0.0

        for r in range(0, ROWS_PER_CTA):
            l_idx = l_start + r
            if l_idx < L:
                row = b.to(tl.int64) * L + l_idx
                h_off = row * D + cols
                h = tl.load(h_ptr + h_off, mask=mask, other=0.0).to(tl.float32)
                go = tl.load(go_ptr + h_off, mask=mask, other=0.0).to(tl.float32)

                dot = tl.sum(h * d, axis=0)
                nh2 = tl.sum(h * h, axis=0)
                nh = tl.sqrt(nh2)
                prod = nh * nd
                unclamped = prod > eps
                denom = tl.where(unclamped, prod, eps)
                inv_denom = 1.0 / denom
                align = dot * inv_denom
                gate = tl.sigmoid(lscale * align)
                s_gate = 0.25 + 1.75 * gate

                d_gate = tl.sum(go * (1.75 * h * one_p_gam + bet), axis=0)
                dg_pre = d_gate * gate * (1.0 - gate)
                acc_sc += dg_pre * align
                d_align = dg_pre * lscale

                h_coef = tl.where(unclamped, align / tl.maximum(nh2, 1e-30), 0.0)
                d_coef = tl.where(unclamped, align / tl.maximum(nd2, 1e-30), 0.0)
                gh = go * s_gate * one_p_gam + d_align * (d * inv_denom - h_coef * h)
                tl.store(gh_ptr + h_off, gh, mask=mask)

                acc_d += d_align * (h * inv_denom - d_coef * d)
                acc_gam += go * h * s_gate
                acc_bet += go * gate

        p_row = b.to(tl.int64) * n_chunks + chunk_id
        p_off = p_row * D + cols
        tl.store(pd_ptr + p_off, acc_d, mask=mask)
        tl.store(pgam_ptr + p_off, acc_gam, mask=mask)
        tl.store(pbet_ptr + p_off, acc_bet, mask=mask)
        tl.store(psc_ptr + p_row, acc_sc)

else:
    _pos_ra_gate_fwd_kernel = None
    _pos_ra_gate_bwd_kernel = None
    _directive_gate_fwd_kernel = None
    _directive_gate_bwd_kernel = None


def _launch_pos_ra_gate_fwd(x: Any, b: float) -> Any:
    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(x_c)
    n = x_c.numel()
    if n == 0:
        return out
    blk = 1024
    grid = (triton.cdiv(n, blk), 1, 1)
    args = (x_c, out, n, float(b))
    key = ("prg_f", _dev_idx(x_c.device), x_c.dtype, blk, _ptr_aligned(x_c, out), _int_spec(n))
    if not _launch_ck_direct(_GATE_CK_CACHE, key, x_c.device, grid, args):
        with torch.cuda.device(x_c.device):
            ck = _pos_ra_gate_fwd_kernel[(grid[0],)](*args, BLOCK_SIZE=blk, num_warps=4, enable_fp_fusion=True)
        if hasattr(ck, "__getitem__"):
            _store_ck(_GATE_CK_CACHE, key, ck)
    return out


def _launch_pos_ra_gate_bwd(g: Any, x: Any, b: float) -> Any:
    g_c = g if g.is_contiguous() else g.contiguous()
    x_c = x if x.is_contiguous() else x.contiguous()
    dx = torch.empty_like(x_c)
    n = x_c.numel()
    if n == 0:
        return dx
    blk = 1024
    grid = (triton.cdiv(n, blk), 1, 1)
    args = (g_c, x_c, dx, n, float(b))
    key = ("prg_b", _dev_idx(x_c.device), g_c.dtype, x_c.dtype, blk, _ptr_aligned(g_c, x_c, dx), _int_spec(n))
    if not _launch_ck_direct(_GATE_CK_CACHE, key, x_c.device, grid, args):
        with torch.cuda.device(x_c.device):
            ck = _pos_ra_gate_bwd_kernel[(grid[0],)](*args, BLOCK_SIZE=blk, num_warps=4, enable_fp_fusion=True)
        if hasattr(ck, "__getitem__"):
            _store_ck(_GATE_CK_CACHE, key, ck)
    return dx


_PosRaGateFn: Any = None
_DirectiveGateFilmFn: Any = None

if _HAS_TORCH and torch is not None:

    class _PosRaGateFnImpl(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any, b: float) -> Any:
            ctx.b = float(b)
            ctx.save_for_backward(x)
            return _launch_pos_ra_gate_fwd(x, ctx.b)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> Tuple[Optional[Any], None]:  # type: ignore[override]
            (x,) = ctx.saved_tensors
            if not ctx.needs_input_grad[0]:
                return None, None
            return _launch_pos_ra_gate_bwd(grad_out, x, ctx.b), None

    class _DirectiveGateFilmFnImpl(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, h: Any, d_vec: Any, gamma: Any, beta: Any, logit_scale: Any, eps: float) -> Any:
            h_c = h if h.is_contiguous() else h.contiguous()
            d_c = d_vec if d_vec.is_contiguous() else d_vec.contiguous()
            g_c = gamma if gamma.is_contiguous() else gamma.contiguous()
            b_c = beta if beta.is_contiguous() else beta.contiguous()
            s_c = logit_scale if logit_scale.is_contiguous() else logit_scale.contiguous()
            B, L, D = h_c.shape
            out = torch.empty_like(h_c)
            blk_d = triton.next_power_of_2(D)
            nw = 4 if blk_d <= 1024 else 8
            with torch.cuda.device(h_c.device):
                _directive_gate_fwd_kernel[(B * L,)](
                    h_c, d_c, g_c, b_c, s_c, out, B, L, D, float(eps),
                    BLOCK_D=blk_d, num_warps=nw, enable_fp_fusion=True,
                )
            ctx.eps = float(eps)
            ctx.save_for_backward(h_c, d_c, g_c, b_c, s_c)
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> Tuple[Optional[Any], Optional[Any], Optional[Any], Optional[Any], Optional[Any], None]:  # type: ignore[override]
            h_c, d_c, g_c, b_c, s_c = ctx.saved_tensors
            go_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
            B, L, D = h_c.shape
            rows_per_cta = 32 if L >= 64 else max(1, triton.next_power_of_2(L))
            n_chunks = triton.cdiv(L, rows_per_cta)
            blk_d = triton.next_power_of_2(D)
            nw = 4 if blk_d <= 1024 else 8
            gh = torch.empty_like(h_c)
            pd = torch.empty((B, n_chunks, D), device=h_c.device, dtype=torch.float32)
            pgam = torch.empty((B, n_chunks, D), device=h_c.device, dtype=torch.float32)
            pbet = torch.empty((B, n_chunks, D), device=h_c.device, dtype=torch.float32)
            psc = torch.empty((B, n_chunks), device=h_c.device, dtype=torch.float32)
            with torch.cuda.device(h_c.device):
                _directive_gate_bwd_kernel[(B, n_chunks)](
                    go_c, h_c, d_c, g_c, b_c, s_c, gh, pd, pgam, pbet, psc,
                    B, L, D, n_chunks, ctx.eps,
                    ROWS_PER_CTA=rows_per_cta, BLOCK_D=blk_d, num_warps=nw, enable_fp_fusion=True,
                )
            gd = pd.sum(dim=1, keepdim=True).to(d_c.dtype) if ctx.needs_input_grad[1] else None
            ggam = pgam.sum(dim=1, keepdim=True).to(g_c.dtype) if ctx.needs_input_grad[2] else None
            gbet = pbet.sum(dim=1, keepdim=True).to(b_c.dtype) if ctx.needs_input_grad[3] else None
            gsc = psc.sum().to(s_c.dtype).reshape(s_c.shape) if ctx.needs_input_grad[4] else None
            return (gh if ctx.needs_input_grad[0] else None), gd, ggam, gbet, gsc, None

    _PosRaGateFn = _PosRaGateFnImpl
    _DirectiveGateFilmFn = _DirectiveGateFilmFnImpl


def triton_pos_ra_gate(z: Any, b: float = 1.0) -> Optional[Any]:
    """Fused Triton pos_ra_gate forward/backward for CUDA FP16/BF16/FP32 tensors."""
    if not (
        HAS_TRITON and _HAS_TORCH and isinstance(z, torch.Tensor)
        and z.is_cuda and z.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return None
    if torch.is_grad_enabled() and z.requires_grad and _PosRaGateFn is not None:
        return _PosRaGateFn.apply(z, float(b))
    return _launch_pos_ra_gate_fwd(z, float(b))


def triton_directive_gate_film(
    h: Any, d_vec: Any, gamma: Any, beta: Any, logit_scale: Any, eps: float = 1e-6,
) -> Optional[Any]:
    """Fused Triton cosine-alignment + sigmoid + FiLM modulation for DirectiveGate."""
    if not (
        HAS_TRITON and _HAS_TORCH and _DirectiveGateFilmFn is not None
        and isinstance(h, torch.Tensor) and h.is_cuda and h.ndim == 3
        and d_vec.shape == (h.shape[0], 1, h.shape[2])
        and gamma.shape == d_vec.shape and beta.shape == d_vec.shape
        and h.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and 0 < h.shape[2] <= 8192 and h.shape[1] > 0
    ):
        return None
    return _DirectiveGateFilmFn.apply(h, d_vec, gamma, beta, logit_scale, float(eps))


__all__ = ["triton_pos_ra_gate", "triton_directive_gate_film"]
