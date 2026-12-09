pub mod dual;
pub mod tdclm;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256, __m256i, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LE_OQ, _CMP_LT_OQ, _CMP_ORD_Q, _CMP_UNORD_Q,
    _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps, _mm256_add_epi32,
    _mm256_add_ps, _mm256_and_ps, _mm256_and_si256, _mm256_andnot_ps, _mm256_andnot_si256,
    _mm256_blendv_ps, _mm256_castps_si256, _mm256_castps256_ps128, _mm256_castsi256_ps,
    _mm256_cmp_ps, _mm256_cmpeq_epi32, _mm256_cmpgt_epi32, _mm256_div_ps, _mm256_extractf128_ps,
    _mm256_fmadd_ps, _mm256_fnmadd_ps, _mm256_loadu_ps, _mm256_max_epi32, _mm256_max_ps,
    _mm256_min_epi32, _mm256_min_ps, _mm256_movemask_ps, _mm256_mul_ps, _mm256_mullo_epi32,
    _mm256_or_ps, _mm256_or_si256, _mm256_permute_ps, _mm256_set_epi32, _mm256_set1_epi32,
    _mm256_set1_ps, _mm256_setzero_ps, _mm256_setzero_si256, _mm256_sllv_epi32, _mm256_sqrt_ps,
    _mm256_srli_epi32, _mm256_srlv_epi32, _mm256_storeu_ps, _mm256_storeu_si256, _mm256_sub_epi32,
    _mm256_sub_ps, _mm256_xor_si256,
};

#[cfg(target_arch = "x86_64")]
use luminav_core::{DTypeMode, stochastic_round_fp16_weyl};

#[cfg(target_arch = "x86_64")]
pub use dual::{
    dual_pass1_chunk_avx2, dual_pass2_chunk_avx2, dual_single_pass_chunk_avx2, dual_step_avx2,
};
#[cfg(target_arch = "x86_64")]
pub use tdclm::{
    tdclm_pass1_chunk_avx2, tdclm_pass2_chunk_avx2, tdclm_single_pass_chunk_avx2, tdclm_step_avx2,
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn reduce_add_ps_avx2_pair(v_lo: __m256, v_hi: __m256) -> f32 {
    let sum256 = _mm256_add_ps(v_lo, v_hi);
    let lo128 = _mm256_castps256_ps128(sum256);
    let hi128 = _mm256_extractf128_ps::<1>(sum256);
    let sum128 = _mm_add_ps(lo128, hi128);

    let hi64 = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, hi64);

    let hi32 = _mm_movehdup_ps(sum64);
    let sum32 = _mm_add_ss(sum64, hi32);
    _mm_cvtss_f32(sum32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn abs_ps_avx2(v: __m256) -> __m256 {
    _mm256_andnot_ps(_mm256_set1_ps(-0.0_f32), v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn clamp_diff_avx2(v: __m256) -> __m256 {
    let v_hi = _mm256_set1_ps(1.0e18_f32);
    let v_lo = _mm256_set1_ps(-1.0e18_f32);
    _mm256_min_ps(v_hi, _mm256_max_ps(v_lo, v))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn sanitize_gradient_avx2(v_g: __m256) -> __m256 {
    unsafe {
        let v_max_g = _mm256_set1_ps(1.0e38_f32);
        let m_ord = _mm256_cmp_ps::<_CMP_ORD_Q>(v_g, v_g);
        let m_lt = _mm256_cmp_ps::<_CMP_LT_OQ>(abs_ps_avx2(v_g), v_max_g);
        let v_valid = _mm256_and_ps(_mm256_and_ps(m_ord, m_lt), v_g);
        clamp_diff_avx2(v_valid)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn prng_avx2(v_seed: __m256i, v_offsets: __m256i) -> __m256i {
    let c0 = _mm256_set1_epi32(-1_640_531_527);
    let c1 = _mm256_set1_epi32(-2_048_173_461);
    let c2 = _mm256_set1_epi32(-1_028_477_387);

    let mut z = _mm256_add_epi32(_mm256_add_epi32(v_offsets, v_seed), c0);
    z = _mm256_mullo_epi32(_mm256_xor_si256(z, _mm256_srli_epi32::<16>(z)), c1);
    z = _mm256_mullo_epi32(_mm256_xor_si256(z, _mm256_srli_epi32::<13>(z)), c2);
    _mm256_xor_si256(z, _mm256_srli_epi32::<16>(z))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn prng_weyl_avx2(
    v_seed: __m256i,
    v_offsets: __m256i,
    v_step_offset: __m256i,
) -> __m256i {
    _mm256_add_epi32(prng_avx2(v_seed, v_offsets), v_step_offset)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn stochastic_round_bf16_weyl_avx2(
    p: __m256,
    v_seed: __m256i,
    v_offsets: __m256i,
    v_step_offset: __m256i,
) -> __m256 {
    let p_int = _mm256_castps_si256(p);
    let abs_int = _mm256_and_si256(p_int, _mm256_set1_epi32(0x7FFF_FFFF));
    let m_not_nan = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x7F80_0001), abs_int);

    let noise = _mm256_srli_epi32::<16>(prng_weyl_avx2(v_seed, v_offsets, v_step_offset));
    let added_abs = _mm256_and_si256(_mm256_add_epi32(abs_int, noise), _mm256_set1_epi32(!0xFFFF));
    let rounded_abs = _mm256_min_epi32(added_abs, _mm256_set1_epi32(0x7F7F_0000));
    let sign_bit = _mm256_and_si256(p_int, _mm256_set1_epi32(i32::MIN));
    let out_int = _mm256_or_si256(sign_bit, rounded_abs);
    let out_f32 = _mm256_castsi256_ps(out_int);
    let qnan_f32 = _mm256_castsi256_ps(_mm256_and_si256(
        _mm256_or_si256(p_int, _mm256_set1_epi32(0x0040_0000)),
        _mm256_set1_epi32(!0xFFFF),
    ));

    _mm256_blendv_ps(qnan_f32, out_f32, _mm256_castsi256_ps(m_not_nan))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn round_to_nearest_bf16_avx2(p: __m256) -> __m256 {
    let p_int = _mm256_castps_si256(p);
    let abs_int = _mm256_and_si256(p_int, _mm256_set1_epi32(0x7FFF_FFFF));
    let m_not_nan = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x7F80_0001), abs_int);

    let lsb = _mm256_and_si256(_mm256_srli_epi32::<16>(abs_int), _mm256_set1_epi32(1));
    let bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
    let added_abs = _mm256_and_si256(_mm256_add_epi32(abs_int, bias), _mm256_set1_epi32(!0xFFFF));
    let rounded_abs = _mm256_min_epi32(added_abs, _mm256_set1_epi32(0x7F7F_0000));
    let sign_bit = _mm256_and_si256(p_int, _mm256_set1_epi32(i32::MIN));
    let out_f32 = _mm256_castsi256_ps(_mm256_or_si256(sign_bit, rounded_abs));
    let qnan_f32 = _mm256_castsi256_ps(_mm256_and_si256(
        _mm256_or_si256(p_int, _mm256_set1_epi32(0x0040_0000)),
        _mm256_set1_epi32(!0xFFFF),
    ));

    _mm256_blendv_ps(qnan_f32, out_f32, _mm256_castsi256_ps(m_not_nan))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn stochastic_round_fp16_weyl_avx2(
    v_val: __m256,
    v_seed: __m256i,
    v_offsets: __m256i,
    v_step_offset: __m256i,
) -> __m256 {
    unsafe {
        let p_int = _mm256_castps_si256(v_val);
        let abs_int = _mm256_and_si256(p_int, _mm256_set1_epi32(0x7FFF_FFFF));
        let exp_f32 = _mm256_and_si256(_mm256_srli_epi32::<23>(abs_int), _mm256_set1_epi32(0xFF));

        let diff_113 = _mm256_sub_epi32(_mm256_set1_epi32(113), exp_f32);
        let sub_shift = _mm256_min_epi32(
            _mm256_max_epi32(diff_113, _mm256_setzero_si256()),
            _mm256_set1_epi32(11),
        );
        let total_shift = _mm256_add_epi32(_mm256_set1_epi32(13), sub_shift);
        let one = _mm256_set1_epi32(1);
        let mask_bits = _mm256_sub_epi32(_mm256_sllv_epi32(one, total_shift), one);
        let rshift = _mm256_sub_epi32(_mm256_set1_epi32(32), total_shift);

        let noise = _mm256_srlv_epi32(prng_weyl_avx2(v_seed, v_offsets, v_step_offset), rshift);
        let added = _mm256_andnot_si256(mask_bits, _mm256_add_epi32(abs_int, noise));

        let m_not_underflow = _mm256_cmpgt_epi32(exp_f32, _mm256_set1_epi32(102));
        let m_zero = _mm256_cmpeq_epi32(abs_int, _mm256_setzero_si256());
        let m_fast_lo = _mm256_or_si256(m_not_underflow, m_zero);
        let rounded_abs = _mm256_and_si256(added, m_not_underflow);
        let sign_bit = _mm256_and_si256(p_int, _mm256_set1_epi32(i32::MIN));
        let out_int = _mm256_or_si256(sign_bit, rounded_abs);

        let exp_out = _mm256_srli_epi32::<23>(rounded_abs);
        let m_valid_in = _mm256_cmpgt_epi32(_mm256_set1_epi32(143), exp_f32);
        let m_valid_out = _mm256_cmpgt_epi32(_mm256_set1_epi32(143), exp_out);
        let valid_mask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_and_si256(
            m_fast_lo,
            _mm256_and_si256(m_valid_in, m_valid_out),
        )));

        if valid_mask == 0xFF {
            _mm256_castsi256_ps(out_int)
        } else {
            let mut lanes = [0.0_f32; 8];
            let mut seeds = [0_i32; 8];
            let mut offs = [0_i32; 8];
            let mut step_offs = [0_u32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), v_val);
            _mm256_storeu_si256(seeds.as_mut_ptr().cast(), v_seed);
            _mm256_storeu_si256(offs.as_mut_ptr().cast(), v_offsets);
            _mm256_storeu_si256(step_offs.as_mut_ptr().cast(), v_step_offset);
            for i in 0..8 {
                lanes[i] = stochastic_round_fp16_weyl(lanes[i], seeds[i], offs[i], step_offs[i]);
            }
            _mm256_loadu_ps(lanes.as_ptr())
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn round_to_nearest_fp16_avx2(v_val: __m256) -> __m256 {
    unsafe {
        let p_int = _mm256_castps_si256(v_val);
        let abs_int = _mm256_and_si256(p_int, _mm256_set1_epi32(0x7FFF_FFFF));
        let exp_f32 = _mm256_and_si256(_mm256_srli_epi32::<23>(abs_int), _mm256_set1_epi32(0xFF));

        let lsb = _mm256_and_si256(_mm256_srli_epi32::<13>(abs_int), _mm256_set1_epi32(1));
        let bias = _mm256_add_epi32(_mm256_set1_epi32(0x0FFF), lsb);
        let added = _mm256_and_si256(_mm256_add_epi32(abs_int, bias), _mm256_set1_epi32(!0x1FFF));

        let m_normal = _mm256_cmpgt_epi32(exp_f32, _mm256_set1_epi32(112));
        let m_underflow = _mm256_cmpgt_epi32(_mm256_set1_epi32(102), exp_f32);
        let rounded_abs = _mm256_and_si256(added, m_normal);
        let sign_bit = _mm256_and_si256(p_int, _mm256_set1_epi32(i32::MIN));
        let out_int = _mm256_or_si256(sign_bit, rounded_abs);

        let exp_out = _mm256_srli_epi32::<23>(rounded_abs);
        let m_fast_range = _mm256_or_si256(m_normal, m_underflow);
        let m_valid_in = _mm256_cmpgt_epi32(_mm256_set1_epi32(143), exp_f32);
        let m_valid_out = _mm256_cmpgt_epi32(_mm256_set1_epi32(143), exp_out);
        let valid_mask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_and_si256(
            m_fast_range,
            _mm256_and_si256(m_valid_in, m_valid_out),
        )));

        if valid_mask == 0xFF {
            _mm256_castsi256_ps(out_int)
        } else {
            let mut lanes = [0.0_f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), v_val);
            for v in &mut lanes {
                *v = luminav_core::round_to_nearest_fp16(*v);
            }
            _mm256_loadu_ps(lanes.as_ptr())
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn quantize_avx2(
    v_val: __m256,
    v_seed: __m256i,
    v_offsets: __m256i,
    v_step_offset: __m256i,
    dtype_mode: DTypeMode,
    use_sr: bool,
) -> __m256 {
    unsafe {
        match dtype_mode {
            DTypeMode::Float32 => v_val,
            DTypeMode::BFloat16 => {
                if use_sr {
                    stochastic_round_bf16_weyl_avx2(v_val, v_seed, v_offsets, v_step_offset)
                } else {
                    round_to_nearest_bf16_avx2(v_val)
                }
            }
            DTypeMode::Float16 => {
                if use_sr {
                    stochastic_round_fp16_weyl_avx2(v_val, v_seed, v_offsets, v_step_offset)
                } else {
                    round_to_nearest_fp16_avx2(v_val)
                }
            }
        }
    }
}

// Degree-(13, 6) minimax rational approximation of tanh(x) (LLVM/MLIR / Eigen, see NOTICE).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn tanh_minimax_avx2(v_x_in: __m256) -> __m256 {
    let v_clamp_hi = _mm256_set1_ps(7.998_811_7_f32);
    let v_clamp_lo = _mm256_set1_ps(-7.998_811_7_f32);

    let v_a13 = _mm256_set1_ps(-2.760_768_4e-16_f32);
    let v_a11 = _mm256_set1_ps(2.000_188e-13_f32);
    let v_a9 = _mm256_set1_ps(-8.604_672e-11_f32);
    let v_a7 = _mm256_set1_ps(5.122_297e-8_f32);
    let v_a5 = _mm256_set1_ps(1.485_722_4e-5_f32);
    let v_a3 = _mm256_set1_ps(6.372_619_3e-4_f32);
    let v_a1 = _mm256_set1_ps(4.893_524_6e-3_f32);

    let v_b6 = _mm256_set1_ps(1.198_258_4e-6_f32);
    let v_b4 = _mm256_set1_ps(1.185_347_1e-4_f32);
    let v_b2 = _mm256_set1_ps(2.268_434_6e-3_f32);
    let v_b0 = _mm256_set1_ps(4.893_524_6e-3_f32);

    let v_x = _mm256_min_ps(v_clamp_hi, _mm256_max_ps(v_clamp_lo, v_x_in));
    let v_x2 = _mm256_mul_ps(v_x, v_x);

    let mut v_p = _mm256_fmadd_ps(v_a13, v_x2, v_a11);
    let mut v_q = _mm256_fmadd_ps(v_b6, v_x2, v_b4);
    v_p = _mm256_fmadd_ps(v_p, v_x2, v_a9);
    v_q = _mm256_fmadd_ps(v_q, v_x2, v_b2);
    v_p = _mm256_fmadd_ps(v_p, v_x2, v_a7);
    v_q = _mm256_fmadd_ps(v_q, v_x2, v_b0);
    v_p = _mm256_fmadd_ps(v_p, v_x2, v_a5);
    v_p = _mm256_fmadd_ps(v_p, v_x2, v_a3);
    v_p = _mm256_fmadd_ps(v_p, v_x2, v_a1);

    _mm256_div_ps(_mm256_mul_ps(v_x, v_p), v_q)
}

#[deprecated(since = "2.2.0", note = "Renamed to `tanh_minimax_avx2`.")]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn tanh_pade_avx2(v_x_in: __m256) -> __m256 {
    unsafe { tanh_minimax_avx2(v_x_in) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn apply_rational_bound_avx2(v_step: __m256, v_bound: __m256) -> __m256 {
    unsafe {
        let v_zero = _mm256_setzero_ps();
        let v_one = _mm256_set1_ps(1.0_f32);
        let v_b = _mm256_max_ps(v_bound, v_zero);
        let v_abs_s = abs_ps_avx2(v_step);
        let v_m = _mm256_min_ps(v_b, v_abs_s);
        let v_big_m = _mm256_max_ps(v_b, v_abs_s);
        let v_pos = _mm256_cmp_ps(v_big_m, v_zero, _CMP_GT_OQ);
        let v_safe_m = _mm256_blendv_ps(v_one, v_big_m, v_pos);
        let v_t = _mm256_and_ps(v_pos, _mm256_div_ps(v_m, v_safe_m));
        let v_one_plus_t = _mm256_add_ps(v_one, v_t);
        let v_den = _mm256_fmadd_ps(v_t, v_t, v_one_plus_t);
        let v_mag = _mm256_mul_ps(v_m, _mm256_div_ps(v_one_plus_t, v_den));
        let v_sign = _mm256_and_ps(v_step, _mm256_set1_ps(-0.0_f32));
        let v_out = _mm256_or_ps(v_mag, v_sign);
        let v_nan = _mm256_or_ps(
            _mm256_cmp_ps(v_step, v_step, _CMP_UNORD_Q),
            _mm256_cmp_ps(v_bound, v_bound, _CMP_UNORD_Q),
        );
        _mm256_blendv_ps(v_out, _mm256_set1_ps(f32::NAN), v_nan)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn apply_decoupled_weight_decay_avx2(
    v_p_init: __m256,
    v_step: __m256,
    v_lr_wd: __m256,
    cautious_wd: bool,
) -> __m256 {
    let v_decayed = _mm256_fnmadd_ps(v_lr_wd, v_p_init, v_p_init);
    if cautious_wd {
        let v_zero = _mm256_setzero_ps();
        let v_both_ge = _mm256_and_ps(
            _mm256_cmp_ps(v_step, v_zero, _CMP_GE_OQ),
            _mm256_cmp_ps(v_p_init, v_zero, _CMP_GE_OQ),
        );
        let v_both_le = _mm256_and_ps(
            _mm256_cmp_ps(v_step, v_zero, _CMP_LE_OQ),
            _mm256_cmp_ps(v_p_init, v_zero, _CMP_LE_OQ),
        );
        let v_ge = _mm256_or_ps(v_both_ge, v_both_le);
        _mm256_blendv_ps(v_p_init, v_decayed, v_ge)
    } else {
        v_decayed
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn apply_coordinate_bound_avx2(
    v_step: __m256,
    v_p_init: __m256,
    v_bound_ratio: __m256,
    v_bound_floor: __m256,
    is_fp16: bool,
) -> __m256 {
    unsafe {
        let v_abs_p = abs_ps_avx2(v_p_init);
        let v_abs_f = abs_ps_avx2(v_bound_floor);
        let v_hi = _mm256_max_ps(v_abs_p, v_abs_f);
        let v_lo = _mm256_min_ps(v_abs_p, v_abs_f);
        let v_one = _mm256_set1_ps(1.0_f32);
        let v_pos = _mm256_cmp_ps(v_hi, _mm256_setzero_ps(), _CMP_GT_OQ);
        let v_safe_hi = _mm256_blendv_ps(v_one, v_hi, v_pos);
        let v_r = _mm256_and_ps(v_pos, _mm256_div_ps(v_lo, v_safe_hi));
        let v_norm = _mm256_mul_ps(v_hi, _mm256_sqrt_ps(_mm256_fmadd_ps(v_r, v_r, v_one)));
        let mut v_bi = _mm256_mul_ps(v_bound_ratio, v_norm);
        if is_fp16 {
            let v_bsafe = _mm256_max_ps(
                _mm256_mul_ps(v_abs_p, _mm256_set1_ps(0.01_f32)),
                _mm256_set1_ps(1.5e-4_f32),
            );
            v_bi = _mm256_min_ps(v_bi, v_bsafe);
        }
        let v_bi_safe = _mm256_max_ps(v_bi, _mm256_set1_ps(1.0e-12_f32));
        _mm256_mul_ps(v_bi, tanh_minimax_avx2(_mm256_div_ps(v_step, v_bi_safe)))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn apply_coordinate_bound_t2_avx2(
    v_step: __m256,
    v_p_init: __m256,
    v_bound_ratio: __m256,
    v_bound_floor: __m256,
    is_fp16: bool,
) -> __m256 {
    unsafe {
        let v_abs_p = abs_ps_avx2(v_p_init);
        let mut v_bi = _mm256_mul_ps(v_bound_ratio, _mm256_add_ps(v_abs_p, v_bound_floor));
        if is_fp16 {
            let v_bsafe = _mm256_max_ps(
                _mm256_mul_ps(v_abs_p, _mm256_set1_ps(0.01_f32)),
                _mm256_set1_ps(1.5e-4_f32),
            );
            v_bi = _mm256_min_ps(v_bi, v_bsafe);
        }
        apply_rational_bound_avx2(v_step, v_bi)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn apply_fp16_safety_bound_avx2(v_step: __m256, v_p_init: __m256) -> __m256 {
    unsafe {
        let v_scale = _mm256_set1_ps(0.01_f32);
        let v_min = _mm256_set1_ps(1.5e-4_f32);
        let v_bsafe = _mm256_max_ps(_mm256_mul_ps(abs_ps_avx2(v_p_init), v_scale), v_min);
        _mm256_mul_ps(v_bsafe, tanh_minimax_avx2(_mm256_div_ps(v_step, v_bsafe)))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn apply_fp16_safety_bound_t2_avx2(v_step: __m256, v_p_init: __m256) -> __m256 {
    unsafe {
        let v_scale = _mm256_set1_ps(0.01_f32);
        let v_min = _mm256_set1_ps(1.5e-4_f32);
        let v_bsafe = _mm256_max_ps(_mm256_mul_ps(abs_ps_avx2(v_p_init), v_scale), v_min);
        apply_rational_bound_avx2(v_step, v_bsafe)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(super) unsafe fn apply_rpm_avx2(
    v_m: __m256,
    v_g: __m256,
    v_one_minus_beta1: __m256,
    v_eps: __m256,
) -> __m256 {
    let v_mp = _mm256_permute_ps::<0xB1>(v_m);
    let v_gp = _mm256_permute_ps::<0xB1>(v_g);
    let v_zero = _mm256_setzero_ps();
    let v_one = _mm256_set1_ps(1.0_f32);
    let v_two = _mm256_set1_ps(2.0_f32);
    let v_inf = _mm256_set1_ps(f32::INFINITY);

    let v_sm = _mm256_max_ps(abs_ps_avx2(v_m), abs_ps_avx2(v_mp));
    let v_sg = _mm256_max_ps(abs_ps_avx2(v_g), abs_ps_avx2(v_gp));
    let v_sm_pos = _mm256_cmp_ps(v_sm, v_zero, _CMP_GT_OQ);
    let v_sg_pos = _mm256_cmp_ps(v_sg, v_zero, _CMP_GT_OQ);
    let v_safe_sm = _mm256_blendv_ps(v_one, v_sm, v_sm_pos);
    let v_safe_sg = _mm256_blendv_ps(v_one, v_sg, v_sg_pos);

    let v_eps_scaled = _mm256_div_ps(_mm256_div_ps(v_eps, v_safe_sm), v_safe_sg);
    let v_active = _mm256_and_ps(
        _mm256_and_ps(v_sm_pos, v_sg_pos),
        _mm256_cmp_ps(abs_ps_avx2(v_eps_scaled), v_inf, _CMP_LT_OQ),
    );

    let v_nm = _mm256_div_ps(v_m, v_safe_sm);
    let v_nmp = _mm256_div_ps(v_mp, v_safe_sm);
    let v_ng = _mm256_div_ps(v_g, v_safe_sg);
    let v_ngp = _mm256_div_ps(v_gp, v_safe_sg);

    let v_c = _mm256_sub_ps(_mm256_mul_ps(v_nm, v_ngp), _mm256_mul_ps(v_nmp, v_ng));
    let v_d = _mm256_fmadd_ps(v_nm, v_ng, _mm256_mul_ps(v_nmp, v_ngp));
    let v_abs_d = abs_ps_avx2(v_d);
    let v_abs_c = abs_ps_avx2(v_c);
    let v_denom = _mm256_add_ps(_mm256_fmadd_ps(v_two, v_abs_d, v_abs_c), v_eps_scaled);
    let v_s = _mm256_mul_ps(v_one_minus_beta1, _mm256_div_ps(v_c, v_denom));
    let v_s2 = _mm256_mul_ps(v_s, v_s);
    let v_inv = _mm256_div_ps(v_one, _mm256_add_ps(v_one, v_s2));
    let v_c_rot = _mm256_mul_ps(_mm256_sub_ps(v_one, v_s2), v_inv);
    let v_s_rot = _mm256_mul_ps(_mm256_mul_ps(v_two, v_s), v_inv);
    let v_rot = _mm256_sub_ps(_mm256_mul_ps(v_m, v_c_rot), _mm256_mul_ps(v_mp, v_s_rot));
    _mm256_blendv_ps(v_m, v_rot, v_active)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn offset_vector_avx2(base_offset: i32) -> __m256i {
    _mm256_add_epi32(
        _mm256_set1_epi32(base_offset),
        _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0),
    )
}
