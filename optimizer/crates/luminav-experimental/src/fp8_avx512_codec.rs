//! 16-lane AVX-512F+BW FP8 E4M3 <-> FP32 vector codecs for `fp8_simd`.

use core::arch::x86_64::*;

#[target_feature(enable = "avx512f,avx512bw")]
pub(crate) unsafe fn fp8_to_f32_zmm(code: __m512i) -> __m512 {
    let sign = _mm512_slli_epi32::<24>(_mm512_and_si512(code, _mm512_set1_epi32(0x80)));
    let exp = _mm512_and_si512(_mm512_srli_epi32::<3>(code), _mm512_set1_epi32(0x0F));
    let mant = _mm512_and_si512(code, _mm512_set1_epi32(0x07));

    let norm_bits = _mm512_or_si512(
        sign,
        _mm512_or_si512(
            _mm512_slli_epi32::<23>(_mm512_add_epi32(exp, _mm512_set1_epi32(120))),
            _mm512_slli_epi32::<20>(mant),
        ),
    );
    let norm_val = _mm512_castsi512_ps(norm_bits);

    let sub_mag = _mm512_mul_ps(
        _mm512_cvtepi32_ps(mant),
        _mm512_set1_ps(1.0_f32 / 512.0_f32),
    );
    let sub_val = _mm512_castsi512_ps(_mm512_or_si512(sign, _mm512_castps_si512(sub_mag)));
    let is_sub = _mm512_cmpeq_epi32_mask(exp, _mm512_setzero_si512());
    let val = _mm512_mask_blend_ps(is_sub, norm_val, sub_val);
    let is_nan = _mm512_cmpeq_epi32_mask(
        _mm512_and_si512(code, _mm512_set1_epi32(0x7F)),
        _mm512_set1_epi32(0x7F),
    );
    _mm512_mask_blend_ps(is_nan, val, _mm512_set1_ps(f32::NAN))
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(crate) unsafe fn f32_to_fp8_zmm(val: __m512) -> __m512i {
    let bits = _mm512_castps_si512(val);
    let sign = _mm512_and_si512(_mm512_srli_epi32::<24>(bits), _mm512_set1_epi32(0x80));
    let abs_bits = _mm512_and_si512(bits, _mm512_set1_epi32(0x7FFF_FFFF));
    let mag = _mm512_min_ps(_mm512_castsi512_ps(abs_bits), _mm512_set1_ps(448.0_f32));

    // Normal path: round bit 19, shift bias 127 -> 7, clamp to 0x7E (448.0, never 0x7F NaN).
    let mag_bits = _mm512_castps_si512(mag);
    let rounded = _mm512_add_epi32(mag_bits, _mm512_set1_epi32(1 << 19));
    let bias_floor = _mm512_set1_epi32(120 << 23);
    let gt_floor = _mm512_cmpgt_epu32_mask(rounded, bias_floor);
    let shifted = _mm512_maskz_srli_epi32::<20>(gt_floor, _mm512_sub_epi32(rounded, bias_floor));
    let norm_code = _mm512_min_epu32(shifted, _mm512_set1_epi32(0x7E));

    // Subnormal path: round(mag * 512), clamped to [0, 8].
    let sub_q = _mm512_min_epu32(
        _mm512_cvtps_epi32(_mm512_mul_ps(mag, _mm512_set1_ps(512.0_f32))),
        _mm512_set1_epi32(8),
    );
    let is_sub = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(mag, _mm512_set1_ps(1.0_f32 / 64.0_f32));
    let code = _mm512_mask_blend_epi32(is_sub, norm_code, sub_q);
    let encoded = _mm512_or_si512(sign, code);
    let is_nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(val, val);
    _mm512_mask_blend_epi32(is_nan, encoded, _mm512_set1_epi32(0x7F))
}
