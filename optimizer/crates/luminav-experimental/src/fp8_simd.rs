//! Fused T2-L1 `fp8_packed16` (2 x 8-bit sliced in `u16`) + RTV optimizer kernel
//! with explicit 16-lane AVX-512F+BW ZMM dispatch and portable scalar fallback.

use crate::optimizer::{
    f32_to_fp8_e4m3, fp8_e4m3_to_f32, pack_2x_fp8_in_u16, unpack_2x_fp8_from_u16,
};

#[derive(Debug, Clone, Copy)]
pub struct T2L1Fp8Config {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub wd: f32,
    pub var_temper: f32,
    pub step_num: u64,
    pub use_rtv: bool,
    pub use_bound: bool,
    pub use_cautious: bool,
    pub use_cwd: bool,
}

#[inline(always)]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline(always)]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        // Convert NaN payloads to quiet NaN without overflowing into infinity or unrelated bit patterns.
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rne_bias = 0x7FFF_u32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rne_bias) >> 16) as u16
}

#[inline(always)]
fn extract_e8m0_exp(max_abs: f32) -> i8 {
    if max_abs <= 0.0 || !max_abs.is_finite() {
        return 0;
    }
    let scaled = (max_abs * (1.0_f32 / 448.0_f32)).max(1e-38_f32);
    (((scaled.to_bits() >> 23) as i32) - 126).clamp(-126, 127) as i8
}

/// Fused T2-L1 `fp8_packed16 + RTV` update on BF16 weights/grads (`u16` bits) and 16-bit packed state.
///
/// Automatically dispatches to explicit 16-lane AVX-512F+BW ZMM registers on supported x86_64 CPUs,
/// falling back to the scalar kernel on other architectures or trailing `< 16` tails.
pub fn step_t2_l1_fp8_packed16_bf16(
    w_bf16: &mut [u16],
    g_bf16: &[u16],
    ms_packed16: &mut [u16],
    m_exp: &mut [i8],
    s_exp: &mut [i8],
    cfg: T2L1Fp8Config,
) -> Result<(), &'static str> {
    let n = w_bf16.len();
    let n_blocks = n.div_ceil(16);
    if g_bf16.len() != n || ms_packed16.len() != n {
        return Err("w_bf16, g_bf16, and ms_packed16 must have equal length");
    }
    if m_exp.len() != n_blocks || s_exp.len() != n_blocks {
        return Err("m_exp and s_exp length must equal ceil(n / 16)");
    }

    let full_blocks = n / 16;
    let simd_elems = full_blocks * 16;

    #[cfg(target_arch = "x86_64")]
    {
        if full_blocks > 0
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            // SAFETY: AVX-512F and AVX-512BW verified at runtime; lengths checked above.
            unsafe {
                step_t2_l1_fp8_packed16_bf16_avx512(
                    &mut w_bf16[..simd_elems],
                    &g_bf16[..simd_elems],
                    &mut ms_packed16[..simd_elems],
                    &mut m_exp[..full_blocks],
                    &mut s_exp[..full_blocks],
                    cfg,
                );
            }
            if simd_elems < n {
                step_t2_l1_fp8_packed16_bf16_scalar(
                    &mut w_bf16[simd_elems..],
                    &g_bf16[simd_elems..],
                    &mut ms_packed16[simd_elems..],
                    &mut m_exp[full_blocks..],
                    &mut s_exp[full_blocks..],
                    cfg,
                );
            }
            return Ok(());
        }
    }

    let _ = simd_elems;
    step_t2_l1_fp8_packed16_bf16_scalar(w_bf16, g_bf16, ms_packed16, m_exp, s_exp, cfg);
    Ok(())
}

/// Portable scalar reference implementation for `step_t2_l1_fp8_packed16_bf16`.
pub fn step_t2_l1_fp8_packed16_bf16_scalar(
    w_bf16: &mut [u16],
    g_bf16: &[u16],
    ms_packed16: &mut [u16],
    m_exp: &mut [i8],
    s_exp: &mut [i8],
    cfg: T2L1Fp8Config,
) {
    let step = cfg.step_num.max(1);
    let bc1 = (1.0_f64 - (cfg.beta1 as f64).powi(step as i32)).max(1e-15) as f32;
    let bc2 = (1.0_f64 - (cfg.beta2 as f64).powi(step as i32)).max(1e-15) as f32;
    let bc2_prev = (1.0_f64 - (cfg.beta2 as f64).powi((step.saturating_sub(1)).max(1) as i32))
        .max(1e-15) as f32;
    let inv_bc1 = 1.0_f32 / bc1;
    let inv_bc2 = 1.0_f32 / bc2;
    let inv_bc2_prev = 1.0_f32 / bc2_prev;

    for b in 0..m_exp.len() {
        let start = b * 16;
        let end = (start + 16).min(w_bf16.len());
        let len = end - start;

        let sm = f32::from_bits(((m_exp[b] as i32 + 127) as u32) << 23);
        let ss = f32::from_bits(((s_exp[b] as i32 + 127) as u32) << 23);

        let mut g_buf = [0.0_f32; 16];
        let mut mn_buf = [0.0_f32; 16];
        let mut sn_buf = [0.0_f32; 16];
        let mut u_buf = [0.0_f32; 16];
        let mut max_m = 0.0_f32;
        let mut max_s = 0.0_f32;

        for j in 0..len {
            let idx = start + j;
            let gi = bf16_to_f32(g_bf16[idx]);
            g_buf[j] = gi;
            let (mp, sp) = if step == 1 {
                (0.0_f32, 0.0_f32)
            } else {
                let (mc, sc) = unpack_2x_fp8_from_u16(ms_packed16[idx]);
                (fp8_e4m3_to_f32(mc) * sm, (fp8_e4m3_to_f32(sc) * ss).max(0.0))
            };

            let mn = cfg.beta1 * mp + (1.0 - cfg.beta1) * gi;
            let abs_d = if step > 1 { (gi - mp).abs() } else { (gi - mn).abs() };
            let d_mem = if cfg.use_rtv && step > 1 {
                let scale_ref = (sp * inv_bc2_prev).max(mp.abs());
                let bnd = cfg.var_temper * scale_ref + cfg.eps;
                abs_d / (1.0 + abs_d / bnd)
            } else {
                abs_d
            };
            let sn = cfg.beta2 * sp + (1.0 - cfg.beta2) * d_mem;
            mn_buf[j] = mn;
            sn_buf[j] = sn;
            max_m = max_m.max(mn.abs());
            max_s = max_s.max(sn);
        }

        let new_em = extract_e8m0_exp(max_m);
        let new_es = extract_e8m0_exp(max_s);
        m_exp[b] = new_em;
        s_exp[b] = new_es;

        let inv_m = f32::from_bits(((-new_em as i32 + 127) as u32) << 23);
        let inv_s = f32::from_bits(((-new_es as i32 + 127) as u32) << 23);

        let mut cautious_hits = 0usize;
        for j in 0..len {
            let idx = start + j;
            let mc = f32_to_fp8_e4m3(mn_buf[j] * inv_m);
            let sc = f32_to_fp8_e4m3(sn_buf[j].max(0.0) * inv_s);
            ms_packed16[idx] = pack_2x_fp8_in_u16(mc, sc);

            let raw_u = (mn_buf[j] * inv_bc1) / (sn_buf[j].max(0.0) * inv_bc2 + cfg.eps);
            let u = if cfg.use_bound { raw_u / (1.0 + raw_u.abs()) } else { raw_u };
            u_buf[j] = u;
            if cfg.use_cautious && u * g_buf[j] > 0.0 {
                cautious_hits += 1;
            }
        }

        let inv_phi = if cfg.use_cautious {
            1.0_f32 / ((cautious_hits as f32) / (len.max(1) as f32)).max(1e-3_f32)
        } else {
            1.0_f32
        };

        for j in 0..len {
            let idx = start + j;
            let u = if cfg.use_cautious {
                if u_buf[j] * g_buf[j] > 0.0 { u_buf[j] * inv_phi } else { 0.0_f32 }
            } else {
                u_buf[j]
            };
            let mut wi = bf16_to_f32(w_bf16[idx]);
            if cfg.wd != 0.0 && (!cfg.use_cwd || u * wi >= 0.0) {
                wi -= cfg.lr * cfg.wd * wi;
            }
            w_bf16[idx] = f32_to_bf16(wi - cfg.lr * u);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn fp8_to_f32_zmm(code: core::arch::x86_64::__m512i) -> core::arch::x86_64::__m512 {
    use core::arch::x86_64::*;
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

    let sub_mag = _mm512_mul_ps(_mm512_cvtepi32_ps(mant), _mm512_set1_ps(1.0_f32 / 512.0_f32));
    let sub_val = _mm512_castsi512_ps(_mm512_or_si512(sign, _mm512_castps_si512(sub_mag)));
    let is_sub = _mm512_cmpeq_epi32_mask(exp, _mm512_setzero_si512());
    _mm512_mask_blend_ps(is_sub, norm_val, sub_val)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn f32_to_fp8_zmm(val: core::arch::x86_64::__m512) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::*;
    let bits = _mm512_castps_si512(val);
    let sign = _mm512_and_si512(_mm512_srli_epi32::<24>(bits), _mm512_set1_epi32(0x80));
    let abs_bits = _mm512_and_si512(bits, _mm512_set1_epi32(0x7FFF_FFFF));
    let mag = _mm512_min_ps(_mm512_castsi512_ps(abs_bits), _mm512_set1_ps(448.0_f32));

    // Normal path: round bit 19, shift bias 127 -> 7, clamp to 0x7E (448.0, never 0x7F NaN)
    let mag_bits = _mm512_castps_si512(mag);
    let rounded = _mm512_add_epi32(mag_bits, _mm512_set1_epi32(1 << 19));
    let bias_floor = _mm512_set1_epi32(120 << 23);
    let gt_floor = _mm512_cmpgt_epu32_mask(rounded, bias_floor);
    let shifted = _mm512_maskz_srli_epi32::<20>(gt_floor, _mm512_sub_epi32(rounded, bias_floor));
    let norm_code = _mm512_min_epu32(shifted, _mm512_set1_epi32(0x7E));

    // Subnormal path: round(mag * 512), clamped to [0, 8]
    let sub_q = _mm512_min_epu32(
        _mm512_cvtps_epi32(_mm512_mul_ps(mag, _mm512_set1_ps(512.0_f32))),
        _mm512_set1_epi32(8),
    );
    let is_sub = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(mag, _mm512_set1_ps(1.0_f32 / 64.0_f32));
    let code = _mm512_mask_blend_epi32(is_sub, norm_code, sub_q);
    _mm512_or_si512(sign, code)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn step_t2_l1_fp8_packed16_bf16_avx512(
    w_bf16: &mut [u16],
    g_bf16: &[u16],
    ms_packed16: &mut [u16],
    m_exp: &mut [i8],
    s_exp: &mut [i8],
    cfg: T2L1Fp8Config,
) {
    use core::arch::x86_64::*;

    let step = cfg.step_num.max(1);
    let bc1 = (1.0_f64 - (cfg.beta1 as f64).powi(step as i32)).max(1e-15) as f32;
    let bc2 = (1.0_f64 - (cfg.beta2 as f64).powi(step as i32)).max(1e-15) as f32;
    let bc2_prev = (1.0_f64 - (cfg.beta2 as f64).powi((step.saturating_sub(1)).max(1) as i32))
        .max(1e-15) as f32;

    let v_lr = _mm512_set1_ps(cfg.lr);
    let v_wd_lr = _mm512_set1_ps(cfg.lr * cfg.wd);
    let v_b1 = _mm512_set1_ps(cfg.beta1);
    let v_1mb1 = _mm512_set1_ps(1.0 - cfg.beta1);
    let v_b2 = _mm512_set1_ps(cfg.beta2);
    let v_1mb2 = _mm512_set1_ps(1.0 - cfg.beta2);
    let v_eps = _mm512_set1_ps(cfg.eps);
    let v_one = _mm512_set1_ps(1.0_f32);
    let v_zero = _mm512_setzero_ps();
    let v_temper = _mm512_set1_ps(cfg.var_temper);
    let v_inv_bc1 = _mm512_set1_ps(1.0_f32 / bc1);
    let v_inv_bc2 = _mm512_set1_ps(1.0_f32 / bc2);
    let v_inv_bc2_prev = _mm512_set1_ps(1.0_f32 / bc2_prev);
    let v_abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
    let v_0xff = _mm512_set1_epi32(0xFF);
    let v_bf16_round = _mm512_set1_epi32(0x7FFF);

    let n_blocks = m_exp.len();
    for b in 0..n_blocks {
        let base = b * 16;
        let w_ptr = unsafe { w_bf16.as_mut_ptr().add(base) as *mut __m256i };
        let g_ptr = unsafe { g_bf16.as_ptr().add(base) as *const __m256i };
        let ms_ptr = unsafe { ms_packed16.as_mut_ptr().add(base) as *mut __m256i };

        let g_u32 = _mm512_cvtepu16_epi32(unsafe { _mm256_loadu_si256(g_ptr) });
        let g_val = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(g_u32));

        let (m_prev, s_prev) = if step == 1 {
            (v_zero, v_zero)
        } else {
            let ms_u32 = _mm512_cvtepu16_epi32(unsafe { _mm256_loadu_si256(ms_ptr) });
            let mc = _mm512_and_si512(ms_u32, v_0xff);
            let sc = _mm512_srli_epi32::<8>(ms_u32);
            let sm = _mm512_set1_ps(f32::from_bits(((m_exp[b] as i32 + 127) as u32) << 23));
            let ss = _mm512_set1_ps(f32::from_bits(((s_exp[b] as i32 + 127) as u32) << 23));
            let mp = _mm512_mul_ps(unsafe { fp8_to_f32_zmm(mc) }, sm);
            let sp = _mm512_max_ps(_mm512_mul_ps(unsafe { fp8_to_f32_zmm(sc) }, ss), v_zero);
            (mp, sp)
        };

        let m_new = _mm512_fmadd_ps(v_b1, m_prev, _mm512_mul_ps(v_1mb1, g_val));
        let diff = if step > 1 {
            _mm512_sub_ps(g_val, m_prev)
        } else {
            _mm512_sub_ps(g_val, m_new)
        };
        let abs_d = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(diff), v_abs_mask));

        let v_two = _mm512_set1_ps(2.0_f32);
        let d_mem = if cfg.use_rtv && step > 1 {
            let abs_mp =
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(m_prev), v_abs_mask));
            let scale_ref = _mm512_max_ps(_mm512_mul_ps(s_prev, v_inv_bc2_prev), abs_mp);
            let bnd = _mm512_fmadd_ps(v_temper, scale_ref, v_eps);
            // Algebraically identical to abs_d / (1 + abs_d / bnd) with 1 rcp14+NR instead of 2 vdivps.
            let sum_d = _mm512_add_ps(bnd, abs_d);
            let r0 = _mm512_rcp14_ps(sum_d);
            let r1 = _mm512_mul_ps(r0, _mm512_fnmadd_ps(sum_d, r0, v_two));
            _mm512_mul_ps(_mm512_mul_ps(abs_d, bnd), r1)
        } else {
            abs_d
        };
        let s_new = _mm512_fmadd_ps(v_b2, s_prev, _mm512_mul_ps(v_1mb2, d_mem));

        let abs_mn = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(m_new), v_abs_mask));
        let max_m = _mm512_reduce_max_ps(abs_mn);
        let max_s = _mm512_reduce_max_ps(s_new);

        let new_em = extract_e8m0_exp(max_m);
        let new_es = extract_e8m0_exp(max_s);
        m_exp[b] = new_em;
        s_exp[b] = new_es;

        let inv_m = _mm512_set1_ps(f32::from_bits(((-new_em as i32 + 127) as u32) << 23));
        let inv_s = _mm512_set1_ps(f32::from_bits(((-new_es as i32 + 127) as u32) << 23));
        let mc_new = unsafe { f32_to_fp8_zmm(_mm512_mul_ps(m_new, inv_m)) };
        let sc_new = unsafe { f32_to_fp8_zmm(_mm512_mul_ps(_mm512_max_ps(s_new, v_zero), inv_s)) };

        let packed32 = _mm512_or_si512(mc_new, _mm512_slli_epi32::<8>(sc_new));
        unsafe { _mm256_storeu_si256(ms_ptr, _mm512_cvtepi32_epi16(packed32)) };

        // Compute weight update directly from in-register FP32 m_new / s_new (0 vdivps: rcp14 + 1 NR).
        let u_den = _mm512_fmadd_ps(_mm512_max_ps(s_new, v_zero), v_inv_bc2, v_eps);
        let ur0 = _mm512_rcp14_ps(u_den);
        let ur1 = _mm512_mul_ps(ur0, _mm512_fnmadd_ps(u_den, ur0, v_two));
        let raw_u = _mm512_mul_ps(_mm512_mul_ps(m_new, v_inv_bc1), ur1);
        let mut u = if cfg.use_bound {
            let abs_u =
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(raw_u), v_abs_mask));
            let denom = _mm512_add_ps(v_one, abs_u);
            let r0 = _mm512_rcp14_ps(denom);
            let r1 = _mm512_mul_ps(r0, _mm512_fnmadd_ps(denom, r0, v_two));
            _mm512_mul_ps(raw_u, r1)
        } else {
            raw_u
        };

        if cfg.use_cautious {
            let ug = _mm512_mul_ps(u, g_val);
            let c_mask = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(ug, v_zero);
            let phi = ((c_mask.count_ones() as f32) / 16.0_f32).max(1e-3_f32);
            u = _mm512_maskz_mul_ps(c_mask, u, _mm512_set1_ps(1.0_f32 / phi));
        }

        let w_u32 = _mm512_cvtepu16_epi32(unsafe { _mm256_loadu_si256(w_ptr as *const __m256i) });
        let mut w_val = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(w_u32));
        if cfg.wd != 0.0 {
            let decayed = _mm512_fnmadd_ps(v_wd_lr, w_val, w_val);
            if cfg.use_cwd {
                let wd_mask = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(_mm512_mul_ps(u, w_val), v_zero);
                w_val = _mm512_mask_blend_ps(wd_mask, w_val, decayed);
            } else {
                w_val = decayed;
            }
        }
        let w_next = _mm512_fnmadd_ps(v_lr, u, w_val);
        // IEEE-754 RNE BF16 conversion with quiet-NaN handling matching scalar f32_to_bf16.
        let w_bits = _mm512_castps_si512(w_next);
        let w_abs_bits = _mm512_and_si512(w_bits, v_abs_mask);
        let is_nan = _mm512_cmpgt_epu32_mask(w_abs_bits, _mm512_set1_epi32(0x7F80_0000));
        let lsb = _mm512_and_si512(_mm512_srli_epi32::<16>(w_bits), _mm512_set1_epi32(1));
        let rne_bias = _mm512_add_epi32(v_bf16_round, lsb);
        let rne_out = _mm512_srli_epi32::<16>(_mm512_add_epi32(w_bits, rne_bias));
        let nan_out = _mm512_or_si512(_mm512_srli_epi32::<16>(w_bits), _mm512_set1_epi32(0x0040));
        let w_out16 = _mm512_cvtepi32_epi16(_mm512_mask_blend_epi32(is_nan, rne_out, nan_out));
        unsafe { _mm256_storeu_si256(w_ptr, w_out16) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_to_bf16_uses_ieee_rne_and_quiets_nan_and_preserves_inf() {
        // Exact tie halfway between 1.0 (0x3F80) and 1.0078125 (0x3F81) rounds to even (0x3F80).
        let tie_even = f32::from_bits(0x3F80_8000);
        assert_eq!(f32_to_bf16(tie_even), 0x3F80);
        // Exact tie halfway between 0x3F81 and 0x3F82 rounds up to even (0x3F82).
        let tie_odd = f32::from_bits(0x3F81_8000);
        assert_eq!(f32_to_bf16(tie_odd), 0x3F82);
        // Infinities preserved identically; signaling NaN becomes quiet NaN.
        assert_eq!(f32_to_bf16(f32::INFINITY), 0x7F80);
        assert_eq!(f32_to_bf16(f32::NEG_INFINITY), 0xFF80);
        let qnan = f32_to_bf16(f32::from_bits(0x7F80_0001));
        assert!(bf16_to_f32(qnan).is_nan());
    }

    #[test]
    fn avx512_zmm_fp8_packed16_matches_scalar_reference() {
        let n = 1037usize; // tests full 16-lane ZMM blocks + non-aligned tail (13 elems)
        let n_blocks = n.div_ceil(16);
        let w_init: Vec<u16> = (0..n).map(|i| f32_to_bf16(((i as f32) - 500.0) * 1e-3)).collect();
        let g: Vec<u16> = (0..n).map(|i| f32_to_bf16((((i * 7) % 101) as f32 - 50.0) * 2e-3)).collect();

        for &(use_cautious, use_cwd) in &[(false, false), (true, true)] {
            let mut w_simd = w_init.clone();
            let mut ms_simd = vec![0u16; n];
            let mut em_simd = vec![0i8; n_blocks];
            let mut es_simd = vec![0i8; n_blocks];

            let mut w_ref = w_init.clone();
            let mut ms_ref = vec![0u16; n];
            let mut em_ref = vec![0i8; n_blocks];
            let mut es_ref = vec![0i8; n_blocks];

            for step in 1..=5u64 {
                let cfg = T2L1Fp8Config {
                    lr: 3e-3,
                    beta1: 0.9,
                    beta2: 0.99,
                    eps: 1e-8,
                    wd: 0.01,
                    var_temper: 3.0,
                    step_num: step,
                    use_rtv: true,
                    use_bound: true,
                    use_cautious,
                    use_cwd,
                };
                step_t2_l1_fp8_packed16_bf16(&mut w_simd, &g, &mut ms_simd, &mut em_simd, &mut es_simd, cfg).unwrap();
                step_t2_l1_fp8_packed16_bf16_scalar(&mut w_ref, &g, &mut ms_ref, &mut em_ref, &mut es_ref, cfg);
            }

            assert_eq!(em_simd, em_ref);
            assert_eq!(es_simd, es_ref);
            for i in 0..n {
                let diff = (bf16_to_f32(w_simd[i]) - bf16_to_f32(w_ref[i])).abs();
                assert!(diff <= 2e-2, "weight mismatch at {i} (cautious={use_cautious}, cwd={use_cwd}): simd={} ref={}", bf16_to_f32(w_simd[i]), bf16_to_f32(w_ref[i]));
            }
        }
    }
}
