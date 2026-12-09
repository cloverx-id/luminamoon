"""Shared Triton device helpers for experimental T2-L1 quantized optimizer kernels."""

from __future__ import annotations

from luminamoon.nn._compat import is_triton_available

if is_triton_available():
    import triton
    import triton.language as tl

    from luminamoon.optimizer.backends.triton.common import (
        _sr_bf16_bits,
        _sr_fp16_bits,
    )

    @triton.jit
    def _triton_fp8_to_f32(code_u32, USE_NATIVE_FP8: tl.constexpr):
        if USE_NATIVE_FP8:
            return code_u32.to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        sign = (code_u32 & 0x80) << 24
        exp = (code_u32 >> 3) & 0x0F
        mant = code_u32 & 0x07
        norm_val = (sign | ((exp + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True)
        sub_mag = mant.to(tl.float32) * (1.0 / 512.0)
        sub_val = tl.where(sign != 0, -sub_mag, sub_mag)
        return tl.where(exp == 0, sub_val, norm_val)

    @triton.jit
    def _triton_f32_to_fp8(val_f32, USE_NATIVE_FP8: tl.constexpr):
        v = tl.clamp(val_f32.to(tl.float32), -448.0, 448.0).to(tl.float32)
        if USE_NATIVE_FP8:
            # Mask & 0xFF so negative FP8 bytes (bit 7=1) cannot sign-extend and clobber packed high bytes.
            return (v.to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.uint32)) & 0xFF
        bits = v.to(tl.uint32, bitcast=True)
        sign = (bits >> 24) & 0x80
        mag = tl.abs(v).to(tl.float32)
        sub_q = tl.minimum((mag * 512.0 + 0.5).to(tl.uint32), 8)
        mag_bits = mag.to(tl.uint32, bitcast=True)
        rounded = mag_bits + (1 << 19)
        bias_floor = 120 << 23
        shifted = tl.where(rounded > bias_floor, (rounded - bias_floor) >> 20, 0)
        norm_code = tl.minimum(shifted, 0x7E)
        code = tl.where(mag < (1.0 / 64.0), sub_q, norm_code)
        return (sign | code).to(tl.uint32)

    @triton.jit
    def _triton_fp4_decode_pos(c3):
        c = c3 & 0x07
        return tl.where(
            c <= 4,
            c.to(tl.float32) * 0.5,
            tl.where(c == 5, 3.0, tl.where(c == 6, 4.0, 6.0)),
        ).to(tl.float32)

    @triton.jit
    def _triton_fp4_encode_pos(v):
        x = tl.clamp(v.to(tl.float32), 0.0, 6.0)
        return tl.where(
            x < 0.25, 0,
            tl.where(
                x < 0.75, 1,
                tl.where(
                    x < 1.25, 2,
                    tl.where(
                        x < 1.75, 3,
                        tl.where(
                            x < 2.50, 4,
                            tl.where(x < 3.50, 5, tl.where(x < 5.00, 6, 7)),
                        ),
                    ),
                ),
            ),
        ).to(tl.uint32)

    @triton.jit
    def _triton_fp4_decode_signed(c4):
        mag = _triton_fp4_decode_pos(c4 & 0x07)
        return tl.where((c4 & 0x08) != 0, -mag, mag)

    @triton.jit
    def _triton_fp4_encode_signed(v):
        sign = tl.where(v < 0.0, 8, 0).to(tl.uint32)
        return sign | _triton_fp4_encode_pos(tl.abs(v))

    @triton.jit
    def _triton_store_weight(
        w_ptr, idx, w_next, mask, sr_seed_p, weyl_p, USE_BF16_SR: tl.constexpr, USE_FP16_SR: tl.constexpr
    ):
        if USE_BF16_SR:
            tl.store(
                w_ptr + idx,
                _sr_bf16_bits(w_next, sr_seed_p, idx.to(tl.int32), weyl_p),
                mask=mask,
                eviction_policy="evict_first",
            )
        elif USE_FP16_SR:
            tl.store(
                w_ptr + idx,
                _sr_fp16_bits(w_next, sr_seed_p, idx.to(tl.int32), weyl_p),
                mask=mask,
                eviction_policy="evict_first",
            )
        elif w_ptr.dtype.element_ty == tl.bfloat16:
            w_clamped = tl.where(
                w_next == w_next,
                tl.maximum(tl.minimum(w_next, 3.3895313892515355e38), -3.3895313892515355e38),
                w_next,
            )
            tl.store(w_ptr + idx, w_clamped.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")
        elif w_ptr.dtype.element_ty == tl.float16:
            w_clamped = tl.where(w_next == w_next, tl.maximum(tl.minimum(w_next, 65504.0), -65504.0), w_next)
            tl.store(w_ptr + idx, w_clamped.to(tl.float16), mask=mask, eviction_policy="evict_first")
        else:
            tl.store(w_ptr + idx, w_next.to(w_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")

    @triton.jit
    def _triton_sanitize_f32(x):
        xf = x.to(tl.float32)
        is_finite = (xf.to(tl.int32, bitcast=True) & 0x7F800000) != 0x7F800000
        return tl.where(is_finite, xf, 0.0).to(tl.float32)
