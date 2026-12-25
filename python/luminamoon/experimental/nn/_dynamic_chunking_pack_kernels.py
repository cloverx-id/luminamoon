"""Fused Triton GPU kernels and PyTorch fallbacks for H-Net chunk packing and dechunk upsampling."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from luminamoon.nn._compat import is_triton_available

if TYPE_CHECKING:
    _hnet_chunk_pack_fwd_kernel: Any = None
    _hnet_chunk_pack_bwd_kernel: Any = None
    _hnet_dechunk_upsample_fwd_kernel: Any = None
    _hnet_dechunk_upsample_bwd_kernel: Any = None
elif is_triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _hnet_chunk_pack_fwd_kernel(
        h_ptr,
        p_ptr,
        b_ptr,
        slot_ptr,
        zc_ptr,
        pc_ptr,
        starts_ptr,
        D: tl.constexpr,
        stride_hb,
        stride_hl,
        stride_pb,
        stride_pl,
        stride_bb,
        stride_bl,
        stride_sb,
        stride_sl,
        stride_zcb,
        stride_zcm,
        stride_pcb,
        stride_pcm,
        stride_stb,
        stride_stm,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_l = tl.program_id(1)
        pid_d = tl.program_id(2)

        is_sel = tl.load(b_ptr + pid_b.to(tl.int64) * stride_bb + pid_l.to(tl.int64) * stride_bl)
        if is_sel == 0:
            return

        slot = tl.load(
            slot_ptr + pid_b.to(tl.int64) * stride_sb + pid_l.to(tl.int64) * stride_sl
        ).to(tl.int64)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = cols < D

        hv = tl.load(
            h_ptr + pid_b.to(tl.int64) * stride_hb + pid_l.to(tl.int64) * stride_hl + cols,
            mask=mask_d,
            other=0.0,
        )
        tl.store(
            zc_ptr + pid_b.to(tl.int64) * stride_zcb + slot * stride_zcm + cols,
            hv,
            mask=mask_d,
        )
        if pid_d == 0:
            pv = tl.load(p_ptr + pid_b.to(tl.int64) * stride_pb + pid_l.to(tl.int64) * stride_pl)
            tl.store(pc_ptr + pid_b.to(tl.int64) * stride_pcb + slot * stride_pcm, pv)
            tl.store(starts_ptr + pid_b.to(tl.int64) * stride_stb + slot * stride_stm, pid_l)

    @triton.jit
    def _hnet_chunk_pack_bwd_kernel(
        dzc_ptr,
        dpc_ptr,
        b_ptr,
        slot_ptr,
        dh_ptr,
        dp_ptr,
        D: tl.constexpr,
        stride_dzcb,
        stride_dzcm,
        stride_dpcb,
        stride_dpcm,
        stride_bb,
        stride_bl,
        stride_sb,
        stride_sl,
        stride_dhb,
        stride_dhl,
        stride_dpb,
        stride_dpl,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_l = tl.program_id(1)
        pid_d = tl.program_id(2)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = cols < D

        is_sel = tl.load(b_ptr + pid_b.to(tl.int64) * stride_bb + pid_l.to(tl.int64) * stride_bl)
        dh_off = pid_b.to(tl.int64) * stride_dhb + pid_l.to(tl.int64) * stride_dhl + cols
        dp_off = pid_b.to(tl.int64) * stride_dpb + pid_l.to(tl.int64) * stride_dpl

        if is_sel == 0:
            tl.store(dh_ptr + dh_off, tl.zeros([BLOCK_D], dtype=tl.float32), mask=mask_d)
            if pid_d == 0:
                tl.store(dp_ptr + dp_off, 0.0)
            return

        slot = tl.load(
            slot_ptr + pid_b.to(tl.int64) * stride_sb + pid_l.to(tl.int64) * stride_sl
        ).to(tl.int64)
        dzv = tl.load(
            dzc_ptr + pid_b.to(tl.int64) * stride_dzcb + slot * stride_dzcm + cols,
            mask=mask_d,
            other=0.0,
        )
        tl.store(dh_ptr + dh_off, dzv, mask=mask_d)
        if pid_d == 0:
            dpv = tl.load(dpc_ptr + pid_b.to(tl.int64) * stride_dpcb + slot * stride_dpcm)
            tl.store(dp_ptr + dp_off, dpv)

    @triton.jit
    def _hnet_dechunk_upsample_fwd_kernel(
        zbar_ptr,
        cidx_ptr,
        skip_ptr,
        out_ptr,
        HAS_SKIP: tl.constexpr,
        D: tl.constexpr,
        stride_zb,
        stride_zm,
        stride_cb,
        stride_cl,
        stride_sb,
        stride_sl,
        stride_ob,
        stride_ol,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_l = tl.program_id(1)
        pid_d = tl.program_id(2)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = cols < D

        cidx = tl.load(
            cidx_ptr + pid_b.to(tl.int64) * stride_cb + pid_l.to(tl.int64) * stride_cl
        ).to(tl.int64)
        z = tl.load(
            zbar_ptr + pid_b.to(tl.int64) * stride_zb + cidx * stride_zm + cols,
            mask=mask_d,
            other=0.0,
        )
        if HAS_SKIP:
            sk = tl.load(
                skip_ptr + pid_b.to(tl.int64) * stride_sb + pid_l.to(tl.int64) * stride_sl + cols,
                mask=mask_d,
                other=0.0,
            )
            z = z + sk
        tl.store(
            out_ptr + pid_b.to(tl.int64) * stride_ob + pid_l.to(tl.int64) * stride_ol + cols,
            z,
            mask=mask_d,
        )

    @triton.jit
    def _hnet_dechunk_upsample_bwd_kernel(
        go_ptr,
        zbar_ptr,
        bhard_ptr,
        starts_ptr,
        counts_ptr,
        dzbar_ptr,
        dp_part_ptr,
        L,
        D: tl.constexpr,
        num_d_blocks: tl.constexpr,
        stride_gob,
        stride_gol,
        stride_zb,
        stride_zm,
        stride_bb,
        stride_bl,
        stride_stb,
        stride_stm,
        stride_dzb,
        stride_dzm,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_d = tl.program_id(2)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = cols < D

        cnt = tl.load(counts_ptr + pid_b).to(tl.int32)
        dz_off = pid_b.to(tl.int64) * stride_dzb + pid_m.to(tl.int64) * stride_dzm + cols

        # Determine contiguous span [t_start, t_end) mapping to chunk pid_m.
        t_start = tl.zeros((), dtype=tl.int32)
        t_end = tl.zeros((), dtype=tl.int32)
        if pid_m == 0:
            t_start = tl.zeros((), dtype=tl.int32)
            if cnt <= 1:
                t_end = L
            else:
                t_end = tl.load(
                    starts_ptr + pid_b.to(tl.int64) * stride_stb + stride_stm
                ).to(tl.int32)
        elif pid_m < cnt:
            t_start = tl.load(
                starts_ptr + pid_b.to(tl.int64) * stride_stb + pid_m.to(tl.int64) * stride_stm
            ).to(tl.int32)
            if pid_m + 1 < cnt:
                t_end = tl.load(
                    starts_ptr
                    + pid_b.to(tl.int64) * stride_stb
                    + (pid_m + 1).to(tl.int64) * stride_stm
                ).to(tl.int32)
            else:
                t_end = L
        else:
            tl.store(dzbar_ptr + dz_off, tl.zeros([BLOCK_D], dtype=tl.float32), mask=mask_d)
            return

        zv = tl.load(
            zbar_ptr + pid_b.to(tl.int64) * stride_zb + pid_m.to(tl.int64) * stride_zm + cols,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)

        go_base = go_ptr + pid_b.to(tl.int64) * stride_gob
        b_base = bhard_ptr + pid_b.to(tl.int64) * stride_bb
        dp_base = dp_part_ptr + pid_b.to(tl.int64) * L * num_d_blocks + pid_d

        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for t in range(t_start, t_end):
            gv = tl.load(go_base + t.to(tl.int64) * stride_gol + cols, mask=mask_d, other=0.0).to(
                tl.float32
            )
            acc += gv
            bh = tl.load(b_base + t.to(tl.int64) * stride_bl).to(tl.float32)
            sign = 2.0 * bh - 1.0
            dp_t = sign * tl.sum(tl.where(mask_d, gv * zv, 0.0), axis=0)
            tl.store(dp_base + t.to(tl.int64) * num_d_blocks, dp_t)

        tl.store(dzbar_ptr + dz_off, acc, mask=mask_d)


class _HNetChunkPackFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        h_enc: torch.Tensor,
        p: torch.Tensor,
        b_u8: torch.Tensor,
        slot_idx: torch.Tensor,
        m_max: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_c = h_enc.contiguous()
        p_c = p.contiguous()
        b_c = b_u8.contiguous()
        s_c = slot_idx.contiguous()
        B, L, D = h_c.shape
        z_chunks = torch.zeros((B, m_max, D), device=h_c.device, dtype=h_c.dtype)
        p_chunks = torch.ones((B, m_max), device=h_c.device, dtype=p_c.dtype)
        chunk_starts = torch.full((B, m_max), L, device=h_c.device, dtype=torch.int32)
        block_d = 256 if D >= 256 else (128 if D >= 128 else 64)
        n_d = (D + block_d - 1) // block_d
        _hnet_chunk_pack_fwd_kernel[(B, L, n_d)](
            h_c, p_c, b_c, s_c, z_chunks, p_chunks, chunk_starts, D,
            h_c.stride(0), h_c.stride(1), p_c.stride(0), p_c.stride(1),
            b_c.stride(0), b_c.stride(1), s_c.stride(0), s_c.stride(1),
            z_chunks.stride(0), z_chunks.stride(1), p_chunks.stride(0), p_chunks.stride(1),
            chunk_starts.stride(0), chunk_starts.stride(1),
            BLOCK_D=block_d, num_warps=4,
        )
        ctx.save_for_backward(b_c, s_c)
        ctx.h_shape = (B, L, D)
        ctx.h_dtype = h_c.dtype
        ctx.p_dtype = p_c.dtype
        ctx.mark_non_differentiable(chunk_starts)
        return z_chunks, p_chunks, chunk_starts

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        dzc = grad_outputs[0].contiguous()
        dpc = grad_outputs[1].contiguous()
        b_c, s_c = ctx.saved_tensors
        B, L, D = ctx.h_shape
        dh = torch.empty((B, L, D), device=dzc.device, dtype=ctx.h_dtype)
        dp = torch.empty((B, L), device=dzc.device, dtype=ctx.p_dtype)
        block_d = 256 if D >= 256 else (128 if D >= 128 else 64)
        n_d = (D + block_d - 1) // block_d
        _hnet_chunk_pack_bwd_kernel[(B, L, n_d)](
            dzc, dpc, b_c, s_c, dh, dp, D,
            dzc.stride(0), dzc.stride(1), dpc.stride(0), dpc.stride(1),
            b_c.stride(0), b_c.stride(1), s_c.stride(0), s_c.stride(1),
            dh.stride(0), dh.stride(1), dp.stride(0), dp.stride(1),
            BLOCK_D=block_d, num_warps=4,
        )
        return dh, dp, None, None, None


class _HNetDechunkUpsampleFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        z_bar: torch.Tensor,
        p: torch.Tensor,
        skip: torch.Tensor | None,
        chunk_idx: torch.Tensor,
        b_hard: torch.Tensor,
        chunk_starts: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        zb_c = z_bar.contiguous()
        ci_c = chunk_idx.contiguous()
        bh_c = b_hard.contiguous()
        st_c = chunk_starts.contiguous()
        cnt_c = counts.contiguous()
        B, L = ci_c.shape
        D = zb_c.shape[2]
        has_skip = skip is not None
        sk_c = skip.contiguous() if has_skip else zb_c
        out = torch.empty((B, L, D), device=zb_c.device, dtype=zb_c.dtype)
        block_d = 256 if D >= 256 else (128 if D >= 128 else 64)
        n_d = (D + block_d - 1) // block_d
        _hnet_dechunk_upsample_fwd_kernel[(B, L, n_d)](
            zb_c, ci_c, sk_c, out, has_skip, D,
            zb_c.stride(0), zb_c.stride(1), ci_c.stride(0), ci_c.stride(1),
            sk_c.stride(0), sk_c.stride(1), out.stride(0), out.stride(1),
            BLOCK_D=block_d, num_warps=4,
        )
        ctx.save_for_backward(zb_c, bh_c, st_c, cnt_c)
        ctx.has_skip = has_skip
        ctx.p_dtype = p.dtype
        ctx.L = L
        return out

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, None, None, None, None]:
        go = grad_outputs[0].contiguous()
        zb_c, bh_c, st_c, cnt_c = ctx.saved_tensors
        B, M, D = zb_c.shape
        L = ctx.L
        dz_bar = torch.empty_like(zb_c)
        block_d = 256 if D >= 256 else (128 if D >= 128 else 64)
        n_d = (D + block_d - 1) // block_d
        dp_part = torch.empty((B, L, n_d), device=zb_c.device, dtype=torch.float32)
        _hnet_dechunk_upsample_bwd_kernel[(B, M, n_d)](
            go, zb_c, bh_c, st_c, cnt_c, dz_bar, dp_part, L, D, n_d,
            go.stride(0), go.stride(1), zb_c.stride(0), zb_c.stride(1),
            bh_c.stride(0), bh_c.stride(1), st_c.stride(0), st_c.stride(1),
            dz_bar.stride(0), dz_bar.stride(1),
            BLOCK_D=block_d, num_warps=4,
        )
        dp = dp_part.sum(dim=-1).to(ctx.p_dtype)
        d_skip = go if ctx.has_skip else None
        return dz_bar, dp, d_skip, None, None, None, None


def hnet_chunk_pack(
    h_enc: torch.Tensor,
    p: torch.Tensor,
    b_bool: torch.Tensor,
    slot_idx: torch.Tensor,
    m_max: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Packs selected `[B, L, D]` tokens into `[B, m_max, D]` chunks; returns `(z_chunks, p_chunks, chunk_starts)`."""
    if (
        is_triton_available()
        and h_enc.is_cuda
        and p.is_cuda
        and h_enc.dtype in (torch.float32, torch.float16, torch.bfloat16)
    ):
        return _HNetChunkPackFn.apply(h_enc, p, b_bool.to(torch.uint8), slot_idx, m_max)
    B, _, D = h_enc.shape
    b_idx, t_idx = torch.nonzero(b_bool, as_tuple=True)
    s_idx = slot_idx[b_idx, t_idx]
    z_chunks = torch.zeros((B, m_max, D), device=h_enc.device, dtype=h_enc.dtype)
    p_chunks = torch.ones((B, m_max), device=h_enc.device, dtype=p.dtype)
    z_chunks[b_idx, s_idx] = h_enc[b_idx, t_idx]
    p_chunks[b_idx, s_idx] = p[b_idx, t_idx]
    return z_chunks, p_chunks, None


def hnet_dechunk_upsample(
    z_bar: torch.Tensor,
    p: torch.Tensor,
    skip: torch.Tensor | None,
    chunk_idx: torch.Tensor,
    b_hard: torch.Tensor,
    chunk_starts: torch.Tensor | None,
    counts: torch.Tensor | None,
) -> torch.Tensor:
    """Fused causal upsampling, STE confidence scaling, and optional residual skip addition."""
    if (
        is_triton_available()
        and z_bar.is_cuda
        and chunk_starts is not None
        and counts is not None
        and z_bar.dtype in (torch.float32, torch.float16, torch.bfloat16)
    ):
        return _HNetDechunkUpsampleFn.apply(
            z_bar, p, skip, chunk_idx, b_hard, chunk_starts, counts
        )
    D = z_bar.size(2)
    z_up = torch.gather(z_bar, 1, chunk_idx.unsqueeze(-1).expand(-1, -1, D))
    c_soft = b_hard * p + (1.0 - b_hard) * (1.0 - p)
    c_ste = c_soft + (1.0 - c_soft).detach()
    out = c_ste.unsqueeze(-1) * z_up
    if skip is not None:
        out = out + skip
    return out
