"""Fused Triton GPU kernel and PyTorch fallback for H-Net cosine-similarity boundary routing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from luminamoon.nn._compat import is_triton_available

if TYPE_CHECKING:
    _hnet_cosine_router_fwd_kernel: Any = None
    _hnet_cosine_router_bwd_kernel: Any = None
elif is_triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _hnet_cosine_router_fwd_kernel(
        q_ptr,
        k_ptr,
        p_ptr,
        inv_nq_ptr,
        inv_nk_ptr,
        cos_ptr,
        L,
        D: tl.constexpr,
        eps,
        stride_qb,
        stride_ql,
        stride_kb,
        stride_kl,
        stride_pb,
        stride_pl,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_l = tl.program_id(1)
        p_off = pid_b.to(tl.int64) * stride_pb + pid_l.to(tl.int64) * stride_pl
        s_off = pid_b.to(tl.int64) * L + pid_l
        if pid_l == 0:
            tl.store(p_ptr + p_off, 1.0)
            tl.store(inv_nq_ptr + s_off, 0.0)
            tl.store(inv_nk_ptr + s_off, 0.0)
            tl.store(cos_ptr + s_off, 0.0)
            return

        q_base = q_ptr + pid_b.to(tl.int64) * stride_qb + pid_l.to(tl.int64) * stride_ql
        k_base = k_ptr + pid_b.to(tl.int64) * stride_kb + (pid_l - 1).to(tl.int64) * stride_kl

        nq2 = 0.0
        nk2 = 0.0
        dot = 0.0
        for c in range(0, D, BLOCK_D):
            cols = c + tl.arange(0, BLOCK_D)
            m = cols < D
            qv = tl.load(q_base + cols, mask=m, other=0.0).to(tl.float32)
            kv = tl.load(k_base + cols, mask=m, other=0.0).to(tl.float32)
            nq2 += tl.sum(qv * qv, axis=0)
            nk2 += tl.sum(kv * kv, axis=0)
            dot += tl.sum(qv * kv, axis=0)

        nq = tl.sqrt(nq2)
        nk = tl.sqrt(nk2)
        inv_nq = 1.0 / tl.maximum(nq, eps)
        inv_nk = 1.0 / tl.maximum(nk, eps)
        cos_raw = dot * inv_nq * inv_nk
        cos_clamped = tl.minimum(tl.maximum(cos_raw, -1.0), 1.0)
        tl.store(p_ptr + p_off, 0.5 * (1.0 - cos_clamped))
        # Sign bit of inv_nq/inv_nk encodes whether norm > eps so backward matches F.normalize.
        tl.store(inv_nq_ptr + s_off, tl.where(nq > eps, inv_nq, -inv_nq))
        tl.store(inv_nk_ptr + s_off, tl.where(nk > eps, inv_nk, -inv_nk))
        tl.store(cos_ptr + s_off, cos_raw)

    @triton.jit
    def _hnet_cosine_router_bwd_kernel(
        gp_ptr,
        q_ptr,
        k_ptr,
        inv_nq_ptr,
        inv_nk_ptr,
        cos_ptr,
        dq_ptr,
        dk_ptr,
        L,
        D: tl.constexpr,
        stride_gpb,
        stride_gpl,
        stride_qb,
        stride_ql,
        stride_kb,
        stride_kl,
        stride_dqb,
        stride_dql,
        stride_dkb,
        stride_dkl,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_l = tl.program_id(1)
        pid_d = tl.program_id(2)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = cols < D

        dq_off = pid_b.to(tl.int64) * stride_dqb + pid_l.to(tl.int64) * stride_dql + cols
        dk_off = pid_b.to(tl.int64) * stride_dkb + pid_l.to(tl.int64) * stride_dkl + cols

        if pid_l == 0:
            tl.store(dq_ptr + dq_off, tl.zeros([BLOCK_D], dtype=tl.float32), mask=mask_d)
        else:
            s_off = pid_b.to(tl.int64) * L + pid_l
            cos_raw = tl.load(cos_ptr + s_off)
            gp = tl.load(
                gp_ptr + pid_b.to(tl.int64) * stride_gpb + pid_l.to(tl.int64) * stride_gpl
            ).to(tl.float32)
            in_bounds = (cos_raw > -1.0) & (cos_raw < 1.0)
            gc = tl.where(in_bounds, -0.5 * gp, 0.0)
            signed_nq = tl.load(inv_nq_ptr + s_off)
            signed_nk = tl.load(inv_nk_ptr + s_off)
            inv_nq = tl.abs(signed_nq)
            inv_nk = tl.abs(signed_nk)
            qv = tl.load(
                q_ptr + pid_b.to(tl.int64) * stride_qb + pid_l.to(tl.int64) * stride_ql + cols,
                mask=mask_d,
                other=0.0,
            ).to(tl.float32)
            kv = tl.load(
                k_ptr
                + pid_b.to(tl.int64) * stride_kb
                + (pid_l - 1).to(tl.int64) * stride_kl
                + cols,
                mask=mask_d,
                other=0.0,
            ).to(tl.float32)
            q_hat = qv * inv_nq
            k_hat = kv * inv_nk
            proj = tl.where(signed_nq > 0.0, cos_raw * q_hat, 0.0)
            dq_val = gc * inv_nq * (k_hat - proj)
            tl.store(dq_ptr + dq_off, dq_val, mask=mask_d)

        if pid_l == L - 1:
            tl.store(dk_ptr + dk_off, tl.zeros([BLOCK_D], dtype=tl.float32), mask=mask_d)
        else:
            s_off = pid_b.to(tl.int64) * L + (pid_l + 1)
            cos_raw = tl.load(cos_ptr + s_off)
            gp = tl.load(
                gp_ptr + pid_b.to(tl.int64) * stride_gpb + (pid_l + 1).to(tl.int64) * stride_gpl
            ).to(tl.float32)
            in_bounds = (cos_raw > -1.0) & (cos_raw < 1.0)
            gc = tl.where(in_bounds, -0.5 * gp, 0.0)
            signed_nq = tl.load(inv_nq_ptr + s_off)
            signed_nk = tl.load(inv_nk_ptr + s_off)
            inv_nq = tl.abs(signed_nq)
            inv_nk = tl.abs(signed_nk)
            qv = tl.load(
                q_ptr
                + pid_b.to(tl.int64) * stride_qb
                + (pid_l + 1).to(tl.int64) * stride_ql
                + cols,
                mask=mask_d,
                other=0.0,
            ).to(tl.float32)
            kv = tl.load(
                k_ptr + pid_b.to(tl.int64) * stride_kb + pid_l.to(tl.int64) * stride_kl + cols,
                mask=mask_d,
                other=0.0,
            ).to(tl.float32)
            q_hat = qv * inv_nq
            k_hat = kv * inv_nk
            proj = tl.where(signed_nk > 0.0, cos_raw * k_hat, 0.0)
            dk_val = gc * inv_nk * (q_hat - proj)
            tl.store(dk_ptr + dk_off, dk_val, mask=mask_d)


class _HNetCosineRouterFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, q_raw: torch.Tensor, k_raw: torch.Tensor, eps: float) -> torch.Tensor:
        q_c = q_raw if q_raw.stride(-1) == 1 else q_raw.contiguous()
        k_c = k_raw if k_raw.stride(-1) == 1 else k_raw.contiguous()
        B, L, D = q_c.shape
        p_out = torch.empty((B, L), device=q_c.device, dtype=q_c.dtype)
        inv_nq = torch.empty((B, L), device=q_c.device, dtype=torch.float32)
        inv_nk = torch.empty((B, L), device=q_c.device, dtype=torch.float32)
        cos_raw = torch.empty((B, L), device=q_c.device, dtype=torch.float32)
        block_d = min(1024, max(64, 1 << (D - 1).bit_length()))
        _hnet_cosine_router_fwd_kernel[(B, L)](
            q_c,
            k_c,
            p_out,
            inv_nq,
            inv_nk,
            cos_raw,
            L,
            D,
            float(eps),
            q_c.stride(0),
            q_c.stride(1),
            k_c.stride(0),
            k_c.stride(1),
            p_out.stride(0),
            p_out.stride(1),
            BLOCK_D=block_d,
            num_warps=4,
        )
        ctx.save_for_backward(q_c, k_c, inv_nq, inv_nk, cos_raw)
        return p_out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, None]:
        gp = grad_outputs[0].contiguous()
        q_c, k_c, inv_nq, inv_nk, cos_raw = ctx.saved_tensors
        B, L, D = q_c.shape
        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        block_d = 256 if D >= 256 else (128 if D >= 128 else 64)
        n_d = (D + block_d - 1) // block_d
        _hnet_cosine_router_bwd_kernel[(B, L, n_d)](
            gp,
            q_c,
            k_c,
            inv_nq,
            inv_nk,
            cos_raw,
            dq,
            dk,
            L,
            D,
            gp.stride(0),
            gp.stride(1),
            q_c.stride(0),
            q_c.stride(1),
            k_c.stride(0),
            k_c.stride(1),
            dq.stride(0),
            dq.stride(1),
            dk.stride(0),
            dk.stride(1),
            BLOCK_D=block_d,
            num_warps=4,
        )
        return dq, dk, None


def hnet_cosine_router(q_raw: torch.Tensor, k_raw: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Computes `p[:, 0] = 1` and `p[:, t] = 0.5 * (1 - cos(q[:, t], k[:, t - 1]))`."""
    B, L, _ = q_raw.shape
    if L == 1:
        return torch.ones((B, 1), device=q_raw.device, dtype=q_raw.dtype)
    if (
        is_triton_available()
        and q_raw.is_cuda
        and k_raw.is_cuda
        and q_raw.dtype in (torch.float32, torch.float16, torch.bfloat16)
    ):
        return _HNetCosineRouterFn.apply(q_raw, k_raw, eps)
    ones = torch.ones((B, 1), device=q_raw.device, dtype=q_raw.dtype)
    q = F.normalize(q_raw[:, 1:], dim=-1, eps=eps)
    k = F.normalize(k_raw[:, :-1], dim=-1, eps=eps)
    cos_sim = (q * k).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.cat([ones, 0.5 * (1.0 - cos_sim)], dim=1)
