from __future__ import annotations

import torch

from luminamoon.nn._compat import is_triton_available

_TRITON_FP8_PACKED16_KERNEL = None
_TRITON_MIX_FP8_FP4_KERNEL = None
_TRITON_FP4_PACKED8_KERNEL = None

if is_triton_available():
    import triton
    import triton.language as tl

    from ._kernels_device import (
        _triton_f32_to_fp8,
        _triton_fp4_decode_pos,
        _triton_fp4_decode_signed,
        _triton_fp4_encode_pos,
        _triton_fp4_encode_signed,
        _triton_fp8_to_f32,
        _triton_sanitize_f32,
        _triton_store_weight,
    )

    @triton.jit(do_not_specialize=["sr_seed_p", "weyl_p", "n_elements", "n_blocks"])
    def _triton_t2_l1_fp8_packed16_kernel(
        w_ptr, g_ptr, ms_ptr, m_exp_ptr, s_exp_ptr,
        n_elements, n_blocks,
        lr, beta1, beta2, inv_bc1, inv_bc2, inv_bc2_prev, eps, wd, var_temper, sr_seed_p, weyl_p,
        IS_STEP_ONE: tl.constexpr,
        USE_RTV: tl.constexpr,
        USE_BOUND: tl.constexpr,
        USE_CAUTIOUS: tl.constexpr,
        USE_CWD: tl.constexpr,
        USE_NATIVE_FP8: tl.constexpr,
        USE_BF16_SR: tl.constexpr,
        USE_FP16_SR: tl.constexpr,
        BLK: tl.constexpr,
        BLOCKS_PER_PROG: tl.constexpr,
        RESET_S: tl.constexpr,
    ):
        """Fused T2-L1 fp8_packed16 + RTV kernel (supports optional USE_NATIVE_FP8 or portable bit-shift FP8)."""
        pid = tl.program_id(0)
        blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
        blk_mask = blk_ids < n_blocks
        lanes = tl.arange(0, BLK)
        elem_idx = blk_ids[:, None] * BLK + lanes[None, :]
        elem_mask = (elem_idx < n_elements) & blk_mask[:, None]

        lr_f = lr.to(tl.float32)
        b1_f = beta1.to(tl.float32); o_b1 = (1.0 - b1_f).to(tl.float32)
        b2_f = beta2.to(tl.float32); o_b2 = (1.0 - b2_f).to(tl.float32)
        ibc1 = inv_bc1.to(tl.float32); ibc2 = inv_bc2.to(tl.float32); ibc2p = inv_bc2_prev.to(tl.float32)
        eps_f = eps.to(tl.float32); wd_f = wd.to(tl.float32); vt_f = var_temper.to(tl.float32)

        g_val = _triton_sanitize_f32(
            tl.load(g_ptr + elem_idx, mask=elem_mask, other=0.0, eviction_policy="evict_first")
        )

        if IS_STEP_ONE:
            m_new = o_b1 * g_val
            s_new = o_b2 * tl.abs(g_val - m_new)
        else:
            packed = tl.load(ms_ptr + elem_idx, mask=elem_mask, other=0, eviction_policy="evict_first")
            u16 = packed.to(tl.int32) & 0xFFFF
            em = tl.load(m_exp_ptr + blk_ids, mask=blk_mask, other=0).to(tl.int32)
            sm = ((em + 127) << 23).to(tl.uint32).to(tl.float32, bitcast=True)[:, None]

            m_prev = _triton_fp8_to_f32((u16 & 0xFF).to(tl.uint32), USE_NATIVE_FP8) * sm
            m_new = b1_f * m_prev + o_b1 * g_val
            abs_d = tl.abs(g_val - m_prev)
            if RESET_S:
                # Periodic second-moment reset clears s history while preserving m_prev.
                s_new = o_b2 * abs_d
            else:
                es = tl.load(s_exp_ptr + blk_ids, mask=blk_mask, other=0).to(tl.int32)
                ss = ((es + 127) << 23).to(tl.uint32).to(tl.float32, bitcast=True)[:, None]
                s_prev = tl.maximum(_triton_fp8_to_f32(((u16 >> 8) & 0xFF).to(tl.uint32), USE_NATIVE_FP8) * ss, 0.0)
                if USE_RTV:
                    bnd = vt_f * tl.maximum(s_prev * ibc2p, tl.abs(m_prev)) + eps_f
                    d_mem = abs_d * (bnd / (bnd + abs_d))
                else:
                    d_mem = abs_d
                s_new = b2_f * s_prev + o_b2 * d_mem

        max_m = tl.max(tl.where(elem_mask, tl.abs(m_new), 0.0), axis=1).to(tl.float32)  # type: ignore[attr-defined]
        max_s = tl.max(tl.where(elem_mask, s_new, 0.0), axis=1).to(tl.float32)  # type: ignore[attr-defined]
        raw_em = (((tl.maximum(max_m, 1e-38) * (1.0 / 448.0)).to(tl.float32).to(tl.uint32, bitcast=True) >> 23).to(tl.int32) - 126)
        raw_es = (((tl.maximum(max_s, 1e-38) * (1.0 / 448.0)).to(tl.float32).to(tl.uint32, bitcast=True) >> 23).to(tl.int32) - 126)
        new_em = tl.where(max_m > 0.0, tl.minimum(tl.maximum(raw_em, -126), 126), 0)
        new_es = tl.where(max_s > 0.0, tl.minimum(tl.maximum(raw_es, -126), 126), 0)

        inv_m = (((-new_em + 127) << 23).to(tl.uint32).to(tl.float32, bitcast=True))[:, None]
        inv_s = (((-new_es + 127) << 23).to(tl.uint32).to(tl.float32, bitcast=True))[:, None]
        mc_new = _triton_f32_to_fp8(m_new * inv_m, USE_NATIVE_FP8)
        sc_new = _triton_f32_to_fp8(tl.maximum(s_new, 0.0) * inv_s, USE_NATIVE_FP8)

        tl.store(ms_ptr + elem_idx, ((mc_new & 0xFF) | ((sc_new & 0xFF) << 8)).to(tl.int16), mask=elem_mask, eviction_policy="evict_first")
        tl.store(m_exp_ptr + blk_ids, new_em.to(tl.int8), mask=blk_mask)
        tl.store(s_exp_ptr + blk_ids, new_es.to(tl.int8), mask=blk_mask)

        raw_u = (m_new * ibc1) / (tl.maximum(s_new, 0.0) * ibc2 + eps_f)
        if USE_BOUND:
            abs_ru = tl.abs(raw_u)
            u = tl.where(abs_ru == float("inf"), tl.where(raw_u > 0.0, 1.0, -1.0), raw_u / (1.0 + abs_ru))
        else:
            u = raw_u

        if USE_CAUTIOUS:
            c_mask = tl.where((u * g_val > 0.0) & elem_mask, 1.0, 0.0).to(tl.float32)
            n_valid = tl.maximum(tl.sum(tl.where(elem_mask, 1.0, 0.0), axis=1), 1.0).to(tl.float32)
            phi = tl.maximum(tl.sum(c_mask, axis=1) / n_valid, 1e-3).to(tl.float32)[:, None]
            u = u * (c_mask / phi)

        w_val = tl.load(w_ptr + elem_idx, mask=elem_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        lr_wd = (lr_f * wd_f).to(tl.float32)
        # Branchless decay avoids Triton MLIR sm_75 runtime-if materialization failures.
        if USE_CWD:
            cwd_ok = ((u >= 0.0) & (w_val >= 0.0)) | ((u <= 0.0) & (w_val <= 0.0))
            w_val = w_val - lr_wd * w_val * tl.where(cwd_ok, 1.0, 0.0).to(tl.float32)
        else:
            w_val = w_val - lr_wd * w_val

        w_next = (w_val - lr_f * u).to(tl.float32)
        _triton_store_weight(w_ptr, elem_idx, w_next, elem_mask, sr_seed_p, weyl_p, USE_BF16_SR, USE_FP16_SR)

    @triton.jit(do_not_specialize=["sr_seed_p", "weyl_p", "n_elements", "n_blocks"])
    def _triton_t2_l1_mix_fp8_fp4_kernel(
        w_ptr, g_ptr, m_u8_ptr, s_pack_ptr, m_exp_ptr, s_exp_ptr, s_tm_ptr,
        n_elements, n_blocks,
        lr, beta1, beta2, inv_bc1, inv_bc2, inv_bc2_prev, eps, wd, var_temper, sr_seed_p, weyl_p,
        IS_STEP_ONE: tl.constexpr,
        USE_RTV: tl.constexpr,
        USE_BOUND: tl.constexpr,
        USE_CAUTIOUS: tl.constexpr,
        USE_CWD: tl.constexpr,
        USE_NATIVE_FP8: tl.constexpr,
        USE_BF16_SR: tl.constexpr,
        USE_FP16_SR: tl.constexpr,
        PAIRS_PER_BLK: tl.constexpr,
        BLOCKS_PER_PROG: tl.constexpr,
        RESET_S: tl.constexpr,
    ):
        """Fused Mix FP8(m) + signed FP4(s) + Tile-Mean + RTV kernel (~1.69 B/p state VRAM)."""
        pid = tl.program_id(0)
        blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
        blk_mask = blk_ids < n_blocks
        p_lanes = tl.arange(0, PAIRS_PER_BLK)
        pair_idx = blk_ids[:, None] * PAIRS_PER_BLK + p_lanes[None, :]
        e0 = pair_idx * 2
        e1 = e0 + 1
        m0 = (e0 < n_elements) & blk_mask[:, None]
        m1 = (e1 < n_elements) & blk_mask[:, None]
        pair_mask = m0

        lr_f = lr.to(tl.float32)
        b1_f = beta1.to(tl.float32); o_b1 = (1.0 - b1_f).to(tl.float32)
        b2_f = beta2.to(tl.float32); o_b2 = (1.0 - b2_f).to(tl.float32)
        ibc1 = inv_bc1.to(tl.float32); ibc2 = inv_bc2.to(tl.float32); ibc2p = inv_bc2_prev.to(tl.float32)
        eps_f = eps.to(tl.float32); wd_f = wd.to(tl.float32); vt_f = var_temper.to(tl.float32)

        g0 = _triton_sanitize_f32(
            tl.load(g_ptr + e0, mask=m0, other=0.0, eviction_policy="evict_first")
        )
        g1 = _triton_sanitize_f32(
            tl.load(g_ptr + e1, mask=m1, other=0.0, eviction_policy="evict_first")
        )

        if IS_STEP_ONE:
            mn0 = o_b1 * g0; mn1 = o_b1 * g1
            sn0 = o_b2 * tl.abs(g0 - mn0); sn1 = o_b2 * tl.abs(g1 - mn1)
        else:
            mc0 = tl.load(m_u8_ptr + e0, mask=m0, other=0, eviction_policy="evict_first").to(tl.uint32)
            mc1 = tl.load(m_u8_ptr + e1, mask=m1, other=0, eviction_policy="evict_first").to(tl.uint32)
            em = tl.load(m_exp_ptr + blk_ids, mask=blk_mask, other=0).to(tl.int32)
            sm = ((em + 127) << 23).to(tl.uint32).to(tl.float32, bitcast=True)[:, None]

            mp0 = _triton_fp8_to_f32(mc0, USE_NATIVE_FP8) * sm
            mp1 = _triton_fp8_to_f32(mc1, USE_NATIVE_FP8) * sm
            mn0 = b1_f * mp0 + o_b1 * g0; mn1 = b1_f * mp1 + o_b1 * g1
            ad0 = tl.abs(g0 - mp0); ad1 = tl.abs(g1 - mp1)
            if RESET_S:
                sn0 = o_b2 * ad0
                sn1 = o_b2 * ad1
            else:
                spack = tl.load(s_pack_ptr + pair_idx, mask=pair_mask, other=0, eviction_policy="evict_first").to(tl.uint32)
                es = tl.load(s_exp_ptr + blk_ids, mask=blk_mask, other=0).to(tl.int32)
                tm_prev = tl.load(s_tm_ptr + blk_ids, mask=blk_mask, other=0.0).to(tl.float32)[:, None]
                ss = ((es + 127) << 23).to(tl.uint32).to(tl.float32, bitcast=True)[:, None]
                sp0 = tl.maximum(tm_prev + _triton_fp4_decode_signed(spack & 0x0F) * ss, 0.0)
                sp1 = tl.maximum(tm_prev + _triton_fp4_decode_signed((spack >> 4) & 0x0F) * ss, 0.0)
                if USE_RTV:
                    bnd0 = vt_f * tl.maximum(sp0 * ibc2p, tl.abs(mp0)) + eps_f
                    bnd1 = vt_f * tl.maximum(sp1 * ibc2p, tl.abs(mp1)) + eps_f
                    dm0 = ad0 * (bnd0 / (bnd0 + ad0))
                    dm1 = ad1 * (bnd1 / (bnd1 + ad1))
                else:
                    dm0 = ad0; dm1 = ad1
                sn0 = b2_f * sp0 + o_b2 * dm0
                sn1 = b2_f * sp1 + o_b2 * dm1

        n_val = tl.maximum(tl.sum(tl.where(m0, 1.0, 0.0) + tl.where(m1, 1.0, 0.0), axis=1), 1.0).to(tl.float32)
        s_mean = tl.sum(tl.where(m0, sn0 / n_val[:, None], 0.0) + tl.where(m1, sn1 / n_val[:, None], 0.0), axis=1).to(tl.float32)
        res_s0 = sn0 - s_mean[:, None]
        res_s1 = sn1 - s_mean[:, None]

        max_m = tl.max(
            tl.maximum(tl.where(m0, tl.abs(mn0), 0.0), tl.where(m1, tl.abs(mn1), 0.0)), axis=1
        ).to(tl.float32)  # type: ignore[attr-defined]
        max_s = tl.max(
            tl.maximum(tl.where(m0, tl.abs(res_s0), 0.0), tl.where(m1, tl.abs(res_s1), 0.0)), axis=1
        ).to(tl.float32)  # type: ignore[attr-defined]
        raw_em = (((tl.maximum(max_m, 1e-38) * (1.0 / 448.0)).to(tl.float32).to(tl.uint32, bitcast=True) >> 23).to(tl.int32) - 126)
        raw_es = (((tl.maximum(max_s, 1e-38) * (1.0 / 6.0)).to(tl.float32).to(tl.uint32, bitcast=True) >> 23).to(tl.int32) - 126)
        new_em = tl.where(max_m > 0.0, tl.minimum(tl.maximum(raw_em, -126), 126), 0)
        new_es = tl.where(max_s > 0.0, tl.minimum(tl.maximum(raw_es, -126), 126), 0)

        inv_m = (((-new_em + 127) << 23).to(tl.uint32).to(tl.float32, bitcast=True))[:, None]
        inv_s = (((-new_es + 127) << 23).to(tl.uint32).to(tl.float32, bitcast=True))[:, None]

        m0_o = _triton_f32_to_fp8(mn0 * inv_m, USE_NATIVE_FP8).to(tl.uint8)
        m1_o = _triton_f32_to_fp8(mn1 * inv_m, USE_NATIVE_FP8).to(tl.uint8)
        s0_o = _triton_fp4_encode_signed(res_s0 * inv_s)
        s1_o = _triton_fp4_encode_signed(res_s1 * inv_s)

        tl.store(m_u8_ptr + e0, m0_o, mask=m0, eviction_policy="evict_first")
        tl.store(m_u8_ptr + e1, m1_o, mask=m1, eviction_policy="evict_first")
        tl.store(s_pack_ptr + pair_idx, (s0_o | (s1_o << 4)).to(tl.uint8), mask=pair_mask, eviction_policy="evict_first")
        tl.store(m_exp_ptr + blk_ids, new_em.to(tl.int8), mask=blk_mask)
        tl.store(s_exp_ptr + blk_ids, new_es.to(tl.int8), mask=blk_mask)
        tl.store(s_tm_ptr + blk_ids, s_mean, mask=blk_mask)

        ru0 = (mn0 * ibc1) / (tl.maximum(sn0, 0.0) * ibc2 + eps_f)
        ru1 = (mn1 * ibc1) / (tl.maximum(sn1, 0.0) * ibc2 + eps_f)
        if USE_BOUND:
            aru0 = tl.abs(ru0); aru1 = tl.abs(ru1)
            u0 = tl.where(aru0 == float("inf"), tl.where(ru0 > 0.0, 1.0, -1.0), ru0 / (1.0 + aru0))
            u1 = tl.where(aru1 == float("inf"), tl.where(ru1 > 0.0, 1.0, -1.0), ru1 / (1.0 + aru1))
        else:
            u0 = ru0; u1 = ru1

        if USE_CAUTIOUS:
            cm0 = tl.where((u0 * g0 > 0.0) & m0, 1.0, 0.0).to(tl.float32)
            cm1 = tl.where((u1 * g1 > 0.0) & m1, 1.0, 0.0).to(tl.float32)
            phi = tl.maximum(tl.sum(cm0 + cm1, axis=1) / n_val, 1e-3).to(tl.float32)[:, None]
            u0 = u0 * (cm0 / phi); u1 = u1 * (cm1 / phi)

        w0 = tl.load(w_ptr + e0, mask=m0, other=0.0, eviction_policy="evict_first").to(tl.float32)
        w1 = tl.load(w_ptr + e1, mask=m1, other=0.0, eviction_policy="evict_first").to(tl.float32)
        lr_wd = (lr_f * wd_f).to(tl.float32)
        # Branchless decay avoids Triton MLIR sm_75 runtime-if materialization failures.
        if USE_CWD:
            cwd0 = ((u0 >= 0.0) & (w0 >= 0.0)) | ((u0 <= 0.0) & (w0 <= 0.0))
            cwd1 = ((u1 >= 0.0) & (w1 >= 0.0)) | ((u1 <= 0.0) & (w1 <= 0.0))
            w0 = w0 - lr_wd * w0 * tl.where(cwd0, 1.0, 0.0).to(tl.float32)
            w1 = w1 - lr_wd * w1 * tl.where(cwd1, 1.0, 0.0).to(tl.float32)
        else:
            w0 = w0 - lr_wd * w0
            w1 = w1 - lr_wd * w1

        w0_next = (w0 - lr_f * u0).to(tl.float32)
        w1_next = (w1 - lr_f * u1).to(tl.float32)
        _triton_store_weight(w_ptr, e0, w0_next, m0, sr_seed_p, weyl_p, USE_BF16_SR, USE_FP16_SR)
        _triton_store_weight(w_ptr, e1, w1_next, m1, sr_seed_p, weyl_p, USE_BF16_SR, USE_FP16_SR)

    @triton.jit(do_not_specialize=["sr_seed_p", "weyl_p", "n_elements", "n_blocks"])
    def _triton_t2_l1_fp4_packed8_kernel(
        w_ptr, g_ptr, ms_u8_ptr, m_exp_ptr, s_exp_ptr,
        n_elements, n_blocks,
        lr, beta1, beta2, inv_bc1, inv_bc2, inv_bc2_prev, eps, wd, var_temper, sr_seed_p, weyl_p,
        IS_STEP_ONE: tl.constexpr,
        USE_RTV: tl.constexpr,
        USE_BOUND: tl.constexpr,
        USE_CAUTIOUS: tl.constexpr,
        USE_CWD: tl.constexpr,
        USE_BF16_SR: tl.constexpr,
        USE_FP16_SR: tl.constexpr,
        BLK: tl.constexpr,
        BLOCKS_PER_PROG: tl.constexpr,
        RESET_S: tl.constexpr,
    ):
        """Fused Pure FP4 4x4 + RTV kernel (1 byte/param = m_fp4 | s_fp4<<4, 8.125 B/p RW)."""
        pid = tl.program_id(0)
        blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
        blk_mask = blk_ids < n_blocks
        lanes = tl.arange(0, BLK)
        elem_idx = blk_ids[:, None] * BLK + lanes[None, :]
        elem_mask = (elem_idx < n_elements) & blk_mask[:, None]

        lr_f = lr.to(tl.float32)
        b1_f = beta1.to(tl.float32); o_b1 = (1.0 - b1_f).to(tl.float32)
        b2_f = beta2.to(tl.float32); o_b2 = (1.0 - b2_f).to(tl.float32)
        ibc1 = inv_bc1.to(tl.float32); ibc2 = inv_bc2.to(tl.float32); ibc2p = inv_bc2_prev.to(tl.float32)
        eps_f = eps.to(tl.float32); wd_f = wd.to(tl.float32); vt_f = var_temper.to(tl.float32)

        g_val = _triton_sanitize_f32(
            tl.load(g_ptr + elem_idx, mask=elem_mask, other=0.0, eviction_policy="evict_first")
        )

        if IS_STEP_ONE:
            m_new = o_b1 * g_val
            s_new = o_b2 * tl.abs(g_val - m_new)
        else:
            ms_u8 = tl.load(ms_u8_ptr + elem_idx, mask=elem_mask, other=0, eviction_policy="evict_first").to(tl.uint32)
            em = tl.load(m_exp_ptr + blk_ids, mask=blk_mask, other=0).to(tl.int32)
            sm = ((em + 127) << 23).to(tl.uint32).to(tl.float32, bitcast=True)[:, None]

            m_prev = _triton_fp4_decode_signed(ms_u8 & 0x0F) * sm
            m_new = b1_f * m_prev + o_b1 * g_val
            abs_d = tl.abs(g_val - m_prev)
            if RESET_S:
                s_new = o_b2 * abs_d
            else:
                es = tl.load(s_exp_ptr + blk_ids, mask=blk_mask, other=0).to(tl.int32)
                ss = ((es + 127) << 23).to(tl.uint32).to(tl.float32, bitcast=True)[:, None]
                s_prev = _triton_fp4_decode_pos((ms_u8 >> 4) & 0x07) * ss
                if USE_RTV:
                    bnd = vt_f * tl.maximum(s_prev * ibc2p, tl.abs(m_prev)) + eps_f
                    d_mem = abs_d * (bnd / (bnd + abs_d))
                else:
                    d_mem = abs_d
                s_new = b2_f * s_prev + o_b2 * d_mem

        max_m = tl.max(tl.where(elem_mask, tl.abs(m_new), 0.0), axis=1).to(tl.float32)  # type: ignore[attr-defined]
        max_s = tl.max(tl.where(elem_mask, s_new, 0.0), axis=1).to(tl.float32)  # type: ignore[attr-defined]
        raw_em = (((tl.maximum(max_m, 1e-38) * (1.0 / 6.0)).to(tl.float32).to(tl.uint32, bitcast=True) >> 23).to(tl.int32) - 126)
        raw_es = (((tl.maximum(max_s, 1e-38) * (1.0 / 6.0)).to(tl.float32).to(tl.uint32, bitcast=True) >> 23).to(tl.int32) - 126)
        new_em = tl.where(max_m > 0.0, tl.minimum(tl.maximum(raw_em, -126), 126), 0)
        new_es = tl.where(max_s > 0.0, tl.minimum(tl.maximum(raw_es, -126), 126), 0)

        inv_m = (((-new_em + 127) << 23).to(tl.uint32).to(tl.float32, bitcast=True))[:, None]
        inv_s = (((-new_es + 127) << 23).to(tl.uint32).to(tl.float32, bitcast=True))[:, None]
        mc = _triton_fp4_encode_signed(m_new * inv_m)
        sc = _triton_fp4_encode_pos(s_new * inv_s)

        tl.store(ms_u8_ptr + elem_idx, (mc | (sc << 4)).to(tl.uint8), mask=elem_mask, eviction_policy="evict_first")
        tl.store(m_exp_ptr + blk_ids, new_em.to(tl.int8), mask=blk_mask)
        tl.store(s_exp_ptr + blk_ids, new_es.to(tl.int8), mask=blk_mask)

        raw_u = (m_new * ibc1) / (tl.maximum(s_new, 0.0) * ibc2 + eps_f)
        if USE_BOUND:
            abs_ru = tl.abs(raw_u)
            u = tl.where(abs_ru == float("inf"), tl.where(raw_u > 0.0, 1.0, -1.0), raw_u / (1.0 + abs_ru))
        else:
            u = raw_u

        if USE_CAUTIOUS:
            c_mask = tl.where((u * g_val > 0.0) & elem_mask, 1.0, 0.0).to(tl.float32)
            n_valid = tl.maximum(tl.sum(tl.where(elem_mask, 1.0, 0.0), axis=1), 1.0).to(tl.float32)
            phi = tl.maximum(tl.sum(c_mask, axis=1) / n_valid, 1e-3).to(tl.float32)[:, None]
            u = u * (c_mask / phi)

        w_val = tl.load(w_ptr + elem_idx, mask=elem_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        lr_wd = (lr_f * wd_f).to(tl.float32)
        # Branchless decay avoids Triton MLIR sm_75 runtime-if materialization failures.
        if USE_CWD:
            cwd_ok = ((u >= 0.0) & (w_val >= 0.0)) | ((u <= 0.0) & (w_val <= 0.0))
            w_val = w_val - lr_wd * w_val * tl.where(cwd_ok, 1.0, 0.0).to(tl.float32)
        else:
            w_val = w_val - lr_wd * w_val

        w_next = (w_val - lr_f * u).to(tl.float32)
        _triton_store_weight(w_ptr, elem_idx, w_next, elem_mask, sr_seed_p, weyl_p, USE_BF16_SR, USE_FP16_SR)

    _TRITON_FP8_PACKED16_KERNEL = _triton_t2_l1_fp8_packed16_kernel
    _TRITON_MIX_FP8_FP4_KERNEL = _triton_t2_l1_mix_fp8_fp4_kernel
    _TRITON_FP4_PACKED8_KERNEL = _triton_t2_l1_fp4_packed8_kernel


def _derive_weyl_sr_i32(sr_seed: int, step_num: int) -> tuple[int, int]:
    seed_p = (int(sr_seed) + 0x55555555) & 0x7FFFFFFF
    raw_weyl = (max(int(step_num), 1) * 0x9E3779B9) & 0xFFFFFFFF
    weyl_i32 = raw_weyl - 0x100000000 if raw_weyl >= 0x80000000 else raw_weyl
    return seed_p, weyl_i32


def _device_supports_native_fp8(device: torch.device) -> bool:
    # Portable zero-LUT bit-shift FP8 E4M3 is memory-bandwidth-bound in internal L4 tests (~248 GB/s) and avoids a
    # Triton 3.8.0 float8e4nv packed-int16 codegen divergence observed on sm_89 during
    # multi-step BF16 training; keep portable bit-shift active until Triton upstream fixes it.
    _ = device
    return False


def _prepare_t2_l1_launch(
    w: torch.Tensor,
    *,
    beta1: float,
    beta2: float,
    step_num: int,
    block_size: int,
    use_bf16_sr: bool,
    use_fp16_sr: bool,
    sr_seed: int,
    s_step: int | None,
) -> tuple[int, int, float, float, float, int, int, bool, bool, bool, int, int, tuple[int]]:
    if not w.is_contiguous():
        raise ValueError("Triton T2-L1 kernels require a contiguous weight tensor.")
    if block_size not in (16, 32):
        raise ValueError(f"Triton T2-L1 kernels require block_size in (16, 32), got {block_size}.")
    n_elements = int(w.numel())
    n_blocks = (n_elements + block_size - 1) // block_size
    eff_s_step = int(step_num) if s_step is None else int(s_step)
    reset_s = (step_num > 1) and (eff_s_step == 1)
    inv_bc1 = float(1.0 / max(1.0 - (beta1 ** step_num), 1e-15))
    inv_bc2 = float(1.0 / max(1.0 - (beta2 ** eff_s_step), 1e-15))
    inv_bc2_prev = float(1.0 / max(1.0 - (beta2 ** max(eff_s_step - 1, 1)), 1e-15))
    seed_p, weyl_p = _derive_weyl_sr_i32(sr_seed, step_num)
    bf16_sr = bool(use_bf16_sr and w.dtype == torch.bfloat16)
    fp16_sr = bool(use_fp16_sr and w.dtype == torch.float16)
    bpp = 32 if block_size == 32 else 16
    warps = 8 if block_size == 32 else 4
    grid = ((n_blocks + bpp - 1) // bpp,)
    return n_elements, n_blocks, inv_bc1, inv_bc2, inv_bc2_prev, seed_p, weyl_p, bf16_sr, fp16_sr, reset_s, bpp, warps, grid


def is_triton_fp8_packed16_available() -> bool:
    """Return True when experimental Triton T2-L1 kernels and a CUDA device are available."""
    return _TRITON_FP8_PACKED16_KERNEL is not None and torch.cuda.is_available()


def launch_triton_fp8_packed16_step(
    w: torch.Tensor, g: torch.Tensor, ms_i16: torch.Tensor, m_exp: torch.Tensor, s_exp: torch.Tensor,
    *, lr: float, beta1: float, beta2: float, eps: float, wd: float, var_temper: float, step_num: int,
    block_size: int = 32, use_rtv: bool, use_bound: bool, use_cautious: bool, use_cwd: bool,
    use_bf16_sr: bool = False, use_fp16_sr: bool = False, sr_seed: int = 1337,
    s_step: int | None = None,
) -> None:
    """Launch the fused Triton FP8-packed16 T2-L1 optimizer step kernel on CUDA."""
    if _TRITON_FP8_PACKED16_KERNEL is None or not w.is_cuda:
        raise RuntimeError("Triton fp8_packed16 kernel requires CUDA and Triton.")
    n_elements, n_blocks, inv_bc1, inv_bc2, inv_bc2_prev, seed_p, weyl_p, bf16_sr, fp16_sr, reset_s, bpp, warps, grid = (
        _prepare_t2_l1_launch(
            w, beta1=beta1, beta2=beta2, step_num=step_num, block_size=block_size,
            use_bf16_sr=use_bf16_sr, use_fp16_sr=use_fp16_sr, sr_seed=sr_seed, s_step=s_step,
        )
    )
    _TRITON_FP8_PACKED16_KERNEL[grid](  # type: ignore[index]
        w, g.contiguous(), ms_i16, m_exp, s_exp, n_elements, n_blocks,
        float(lr), float(beta1), float(beta2), inv_bc1, inv_bc2, inv_bc2_prev,
        float(eps), float(wd), float(var_temper), seed_p, weyl_p,
        IS_STEP_ONE=(step_num == 1), USE_RTV=bool(use_rtv), USE_BOUND=bool(use_bound),
        USE_CAUTIOUS=bool(use_cautious), USE_CWD=bool(use_cwd),
        USE_NATIVE_FP8=_device_supports_native_fp8(w.device),
        USE_BF16_SR=bf16_sr, USE_FP16_SR=fp16_sr,
        BLK=block_size, BLOCKS_PER_PROG=bpp, RESET_S=reset_s, num_warps=warps, enable_fp_fusion=True,  # type: ignore[call-arg]
    )


def launch_triton_mix_fp8_fp4_step(
    w: torch.Tensor, g: torch.Tensor, m_u8: torch.Tensor, s_pack: torch.Tensor, m_exp: torch.Tensor, s_exp: torch.Tensor,
    s_tm: torch.Tensor,
    *, lr: float, beta1: float, beta2: float, eps: float, wd: float, var_temper: float, step_num: int,
    block_size: int = 32, use_rtv: bool, use_bound: bool, use_cautious: bool, use_cwd: bool,
    use_bf16_sr: bool = False, use_fp16_sr: bool = False, sr_seed: int = 1337,
    s_step: int | None = None,
) -> None:
    """Launch the fused Triton mixed FP8 momentum + FP4 tile-mean variance step kernel on CUDA."""
    if _TRITON_MIX_FP8_FP4_KERNEL is None or not w.is_cuda:
        raise RuntimeError("Triton mix_fp8_fp4 kernel requires CUDA and Triton.")
    n_elements, n_blocks, inv_bc1, inv_bc2, inv_bc2_prev, seed_p, weyl_p, bf16_sr, fp16_sr, reset_s, bpp, warps, grid = (
        _prepare_t2_l1_launch(
            w, beta1=beta1, beta2=beta2, step_num=step_num, block_size=block_size,
            use_bf16_sr=use_bf16_sr, use_fp16_sr=use_fp16_sr, sr_seed=sr_seed, s_step=s_step,
        )
    )
    _TRITON_MIX_FP8_FP4_KERNEL[grid](  # type: ignore[index]
        w, g.contiguous(), m_u8, s_pack, m_exp, s_exp, s_tm, n_elements, n_blocks,
        float(lr), float(beta1), float(beta2), inv_bc1, inv_bc2, inv_bc2_prev,
        float(eps), float(wd), float(var_temper), seed_p, weyl_p,
        IS_STEP_ONE=(step_num == 1), USE_RTV=bool(use_rtv), USE_BOUND=bool(use_bound),
        USE_CAUTIOUS=bool(use_cautious), USE_CWD=bool(use_cwd),
        USE_NATIVE_FP8=_device_supports_native_fp8(w.device),
        USE_BF16_SR=bf16_sr, USE_FP16_SR=fp16_sr,
        PAIRS_PER_BLK=block_size // 2, BLOCKS_PER_PROG=bpp, RESET_S=reset_s, num_warps=warps, enable_fp_fusion=True,  # type: ignore[call-arg]
    )


def launch_triton_fp4_packed8_step(
    w: torch.Tensor, g: torch.Tensor, ms_u8: torch.Tensor, m_exp: torch.Tensor, s_exp: torch.Tensor,
    *, lr: float, beta1: float, beta2: float, eps: float, wd: float, var_temper: float, step_num: int,
    block_size: int = 32, use_rtv: bool, use_bound: bool, use_cautious: bool, use_cwd: bool,
    use_bf16_sr: bool = False, use_fp16_sr: bool = False, sr_seed: int = 1337,
    s_step: int | None = None,
) -> None:
    """Launch the fused Triton FP4-packed8 T2-L1 optimizer step kernel on CUDA."""
    if _TRITON_FP4_PACKED8_KERNEL is None or not w.is_cuda:
        raise RuntimeError("Triton fp4_packed8 kernel requires CUDA and Triton.")
    n_elements, n_blocks, inv_bc1, inv_bc2, inv_bc2_prev, seed_p, weyl_p, bf16_sr, fp16_sr, reset_s, bpp, warps, grid = (
        _prepare_t2_l1_launch(
            w, beta1=beta1, beta2=beta2, step_num=step_num, block_size=block_size,
            use_bf16_sr=use_bf16_sr, use_fp16_sr=use_fp16_sr, sr_seed=sr_seed, s_step=s_step,
        )
    )
    _TRITON_FP4_PACKED8_KERNEL[grid](  # type: ignore[index]
        w, g.contiguous(), ms_u8, m_exp, s_exp, n_elements, n_blocks,
        float(lr), float(beta1), float(beta2), inv_bc1, inv_bc2, inv_bc2_prev,
        float(eps), float(wd), float(var_temper), seed_p, weyl_p,
        IS_STEP_ONE=(step_num == 1), USE_RTV=bool(use_rtv), USE_BOUND=bool(use_bound),
        USE_CAUTIOUS=bool(use_cautious), USE_CWD=bool(use_cwd),
        USE_BF16_SR=bf16_sr, USE_FP16_SR=fp16_sr,
        BLK=block_size, BLOCKS_PER_PROG=bpp, RESET_S=reset_s, num_warps=warps, enable_fp_fusion=True,  # type: ignore[call-arg]
    )


__all__ = [
    "is_triton_fp8_packed16_available",
    "launch_triton_fp4_packed8_step",
    "launch_triton_fp8_packed16_step",
    "launch_triton_mix_fp8_fp4_step",
]
