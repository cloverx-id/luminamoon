use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use crate::common::ra_norm_terms_avx512;
use crate::common::ra_norm_terms_scalar;

const PAR_ELEM_THRESHOLD: usize = 32_768;
const PAR_CHUNK_ELEMS: usize = 16_384;
const SQRT_2_OVER_PI: f32 = 0.797_884_6_f32;
const HALF_INV_SQRT_2_OVER_PI: f32 = 0.5_f32 / SQRT_2_OVER_PI;
const ERF_A1: f32 = 0.278_393_f32;
const ERF_A2: f32 = 0.230_389_f32;
const ERF_A3: f32 = 0.000_972_f32;
const ERF_A4: f32 = 0.078_108_f32;

#[inline(always)]
fn ra_gelu_scalar_elem(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() || x.abs() > 1.0e18_f32 {
        return if x > 0.0_f32 { x } else { 0.0_f32 };
    }
    let z = SQRT_2_OVER_PI * x;
    let (ub, ua, uz) = ra_norm_terms_scalar(z, 1.0_f32);
    let inv_dn = 1.0_f32 / (ub * (ub + ua) + ua * ua);
    let q = 0.5_f32 * (ub * ub) * inv_dn;
    if x >= 0.0_f32 {
        x * (1.0_f32 - q)
    } else {
        HALF_INV_SQRT_2_OVER_PI * ub * uz * inv_dn
    }
}

#[inline(always)]
fn ra_gelu_bwd_scalar_elem(g: f32, x: f32) -> f32 {
    let z = SQRT_2_OVER_PI * x;
    let (ub, ua, _) = ra_norm_terms_scalar(z, 1.0_f32);
    let inv_dn = 1.0_f32 / (ub * (ub + ua) + ua * ua);
    let q = 0.5_f32 * (ub * ub) * inv_dn;
    let deriv = if z >= 0.0_f32 {
        let sigma = 1.0_f32 - q;
        sigma + q * ua * (ub + 2.0_f32 * ua) * inv_dn
    } else {
        q * (ub * ub - ua * ua) * inv_dn
    };
    g * deriv
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn ra_gelu_chunk_avx512(input: &[f32], output: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = input.len();
    let chunks = len / 16;
    let c_vec = _mm512_set1_ps(SQRT_2_OVER_PI);
    let half_inv_c = _mm512_set1_ps(HALF_INV_SQRT_2_OVER_PI);
    let one = _mm512_set1_ps(1.0_f32);
    let half = _mm512_set1_ps(0.5_f32);
    let zero = _mm512_setzero_ps();
    let inf_vec = _mm512_set1_ps(f32::INFINITY);
    let sat_lim = _mm512_set1_ps(1.0e18_f32);
    let sign_mask_i32 = _mm512_set1_epi32(i32::MIN);

    for i in 0..chunks {
        let off = i * 16;
        let x = _mm512_loadu_ps(input.as_ptr().add(off));
        let abs_x = _mm512_abs_ps(x);
        let is_sat = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(abs_x, sat_lim);
        let x_safe = _mm512_mask_mov_ps(x, is_sat, zero);
        let z = _mm512_mul_ps(c_vec, x_safe);
        let (ub, ua, uz) = ra_norm_terms_avx512(z, one, one, inf_vec, sign_mask_i32);
        let den = _mm512_fmadd_ps(ub, _mm512_add_ps(ub, ua), _mm512_mul_ps(ua, ua));
        let inv_dn = _mm512_div_ps(one, den);
        let q = _mm512_mul_ps(_mm512_mul_ps(half, _mm512_mul_ps(ub, ub)), inv_dn);
        let pos_val = _mm512_mul_ps(x_safe, _mm512_sub_ps(one, q));
        let neg_val = _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(half_inv_c, ub), uz), inv_dn);
        let is_pos = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x_safe, zero);
        let core = _mm512_mask_mov_ps(neg_val, is_pos, pos_val);
        let sat_pos = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, zero);
        let sat_val = _mm512_mask_mov_ps(zero, sat_pos, x);
        _mm512_storeu_ps(
            output.as_mut_ptr().add(off),
            _mm512_mask_mov_ps(core, is_sat, sat_val),
        );
    }
    for i in (chunks * 16)..len {
        output[i] = ra_gelu_scalar_elem(input[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn ra_gelu_bwd_chunk_avx512(grad_out: &[f32], input: &[f32], dx: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = input.len();
    let chunks = len / 16;
    let c_vec = _mm512_set1_ps(SQRT_2_OVER_PI);
    let one = _mm512_set1_ps(1.0_f32);
    let two = _mm512_set1_ps(2.0_f32);
    let half = _mm512_set1_ps(0.5_f32);
    let zero = _mm512_setzero_ps();
    let inf_vec = _mm512_set1_ps(f32::INFINITY);
    let sign_mask_i32 = _mm512_set1_epi32(i32::MIN);

    for i in 0..chunks {
        let off = i * 16;
        let g = _mm512_loadu_ps(grad_out.as_ptr().add(off));
        let x = _mm512_loadu_ps(input.as_ptr().add(off));
        let z = _mm512_mul_ps(c_vec, x);
        let (ub, ua, _) = ra_norm_terms_avx512(z, one, one, inf_vec, sign_mask_i32);
        let den = _mm512_fmadd_ps(ub, _mm512_add_ps(ub, ua), _mm512_mul_ps(ua, ua));
        let inv_dn = _mm512_div_ps(one, den);
        let ub2 = _mm512_mul_ps(ub, ub);
        let ua2 = _mm512_mul_ps(ua, ua);
        let q = _mm512_mul_ps(_mm512_mul_ps(half, ub2), inv_dn);
        let sigma = _mm512_sub_ps(one, q);
        let pos_d = _mm512_fmadd_ps(
            _mm512_mul_ps(_mm512_mul_ps(q, ua), _mm512_fmadd_ps(two, ua, ub)),
            inv_dn,
            sigma,
        );
        let neg_d = _mm512_mul_ps(_mm512_mul_ps(q, _mm512_sub_ps(ub2, ua2)), inv_dn);
        let is_pos = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(z, zero);
        _mm512_storeu_ps(
            dx.as_mut_ptr().add(off),
            _mm512_mul_ps(g, _mm512_mask_mov_ps(neg_d, is_pos, pos_d)),
        );
    }
    for i in (chunks * 16)..len {
        dx[i] = ra_gelu_bwd_scalar_elem(grad_out[i], input[i]);
    }
}

pub fn ra_gelu_slice(input: &[f32], output: &mut [f32]) {
    assert_eq!(input.len(), output.len(), "ra_gelu length mismatch");
    if input.is_empty() {
        return;
    }
    let run = |i_c: &[f32], o_c: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { ra_gelu_chunk_avx512(i_c, o_c) };
        }
        for (o, &x) in o_c.iter_mut().zip(i_c.iter()) {
            *o = ra_gelu_scalar_elem(x);
        }
    };
    if input.len() >= PAR_ELEM_THRESHOLD {
        input
            .par_chunks(PAR_CHUNK_ELEMS)
            .zip(output.par_chunks_mut(PAR_CHUNK_ELEMS))
            .for_each(|(i, o)| run(i, o));
    } else {
        run(input, output);
    }
}

pub fn ra_gelu_bwd_slice(grad_out: &[f32], input: &[f32], dx: &mut [f32]) {
    assert_eq!(
        grad_out.len(),
        input.len(),
        "ra_gelu_bwd grad length mismatch"
    );
    assert_eq!(dx.len(), input.len(), "ra_gelu_bwd dx length mismatch");
    if input.is_empty() {
        return;
    }
    let run = |g_c: &[f32], i_c: &[f32], d_c: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { ra_gelu_bwd_chunk_avx512(g_c, i_c, d_c) };
        }
        for ((d, &g), &x) in d_c.iter_mut().zip(g_c.iter()).zip(i_c.iter()) {
            *d = ra_gelu_bwd_scalar_elem(g, x);
        }
    };
    if input.len() >= PAR_ELEM_THRESHOLD {
        grad_out
            .par_chunks(PAR_CHUNK_ELEMS)
            .zip(input.par_chunks(PAR_CHUNK_ELEMS))
            .zip(dx.par_chunks_mut(PAR_CHUNK_ELEMS))
            .for_each(|((g, i), d)| run(g, i, d));
    } else {
        run(grad_out, input, dx);
    }
}

#[inline(always)]
pub(super) fn ra_erf_scalar_elem(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let az = x.abs().min(256.0_f32);
    let poly = 1.0_f32 + az * (ERF_A1 + az * (ERF_A2 + az * (ERF_A3 + az * ERF_A4)));
    let inv_p2 = 1.0_f32 / (poly * poly);
    let mag = 1.0_f32 - inv_p2 * inv_p2;
    if x >= 0.0_f32 { mag } else { -mag }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
pub(super) unsafe fn ra_erf_vec_avx512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let one = _mm512_set1_ps(1.0_f32);
    let zero = _mm512_setzero_ps();
    let az = _mm512_min_ps(_mm512_abs_ps(x), _mm512_set1_ps(256.0_f32));
    let p = _mm512_fmadd_ps(az, _mm512_set1_ps(ERF_A4), _mm512_set1_ps(ERF_A3));
    let p = _mm512_fmadd_ps(az, p, _mm512_set1_ps(ERF_A2));
    let p = _mm512_fmadd_ps(az, p, _mm512_set1_ps(ERF_A1));
    let poly = _mm512_fmadd_ps(az, p, one);
    let inv_p2 = _mm512_div_ps(one, _mm512_mul_ps(poly, poly));
    let mag = _mm512_fnmadd_ps(inv_p2, inv_p2, one);
    let signed = _mm512_mask_mov_ps(
        _mm512_sub_ps(zero, mag),
        _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x, zero),
        mag,
    );
    _mm512_mask_mov_ps(signed, _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(x, x), x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn ra_erf_chunk_avx512(input: &[f32], output: &mut [f32]) {
    use std::arch::x86_64::*;
    let chunks = input.len() / 16;
    for i in 0..chunks {
        let off = i * 16;
        _mm512_storeu_ps(
            output.as_mut_ptr().add(off),
            ra_erf_vec_avx512(_mm512_loadu_ps(input.as_ptr().add(off))),
        );
    }
    for i in (chunks * 16)..input.len() {
        output[i] = ra_erf_scalar_elem(input[i]);
    }
}

pub fn ra_erf_slice(input: &[f32], output: &mut [f32]) {
    assert_eq!(input.len(), output.len(), "ra_erf length mismatch");
    if input.is_empty() {
        return;
    }
    let run = |i_c: &[f32], o_c: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { ra_erf_chunk_avx512(i_c, o_c) };
        }
        for (o, &x) in o_c.iter_mut().zip(i_c.iter()) {
            *o = ra_erf_scalar_elem(x);
        }
    };
    if input.len() >= PAR_ELEM_THRESHOLD {
        input
            .par_chunks(PAR_CHUNK_ELEMS)
            .zip(output.par_chunks_mut(PAR_CHUNK_ELEMS))
            .for_each(|(i, o)| run(i, o));
    } else {
        run(input, output);
    }
}

#[inline(always)]
fn pos_ra_gate_scalar_elem(z: f32, b: f32) -> f32 {
    if z.is_nan() {
        return z;
    }
    let az = z.abs();
    if z.is_infinite() || (az > 1.0e18_f32 && b < az * 1.0e-9_f32) {
        return if z > 0.0_f32 { 1.0_f32 } else { 0.0_f32 };
    }
    let (ub, ua, _) = ra_norm_terms_scalar(z, b);
    let q = (0.5_f32 * ub * ub) / (ub * (ub + ua) + ua * ua);
    if z >= 0.0_f32 { 1.0_f32 - q } else { q }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn pos_ra_gate_chunk_avx512(input: &[f32], output: &mut [f32], b: f32) {
    use std::arch::x86_64::*;
    let chunks = input.len() / 16;
    let b_vec = _mm512_set1_ps(b);
    let one = _mm512_set1_ps(1.0_f32);
    let half = _mm512_set1_ps(0.5_f32);
    let zero = _mm512_setzero_ps();
    let inf_vec = _mm512_set1_ps(f32::INFINITY);
    let sat_lim = _mm512_set1_ps(1.0e18_f32);
    let tiny_scale = _mm512_set1_ps(1.0e-9_f32);
    let sign_mask_i32 = _mm512_set1_epi32(i32::MIN);

    for i in 0..chunks {
        let off = i * 16;
        let z = _mm512_loadu_ps(input.as_ptr().add(off));
        let az = _mm512_abs_ps(z);
        let is_inf = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(az, inf_vec);
        let is_huge = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(az, sat_lim)
            & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(b_vec, _mm512_mul_ps(az, tiny_scale));
        let is_sat = is_inf | is_huge;
        let z_safe = _mm512_mask_mov_ps(z, is_sat, zero);
        let (ub, ua, _) = ra_norm_terms_avx512(z_safe, b_vec, one, inf_vec, sign_mask_i32);
        let den = _mm512_fmadd_ps(ub, _mm512_add_ps(ub, ua), _mm512_mul_ps(ua, ua));
        let q = _mm512_div_ps(_mm512_mul_ps(half, _mm512_mul_ps(ub, ub)), den);
        let core = _mm512_mask_mov_ps(
            q,
            _mm512_cmp_ps_mask::<_CMP_GE_OQ>(z_safe, zero),
            _mm512_sub_ps(one, q),
        );
        let sat_val = _mm512_mask_mov_ps(zero, _mm512_cmp_ps_mask::<_CMP_GT_OQ>(z, zero), one);
        let res = _mm512_mask_mov_ps(core, is_sat, sat_val);
        _mm512_storeu_ps(
            output.as_mut_ptr().add(off),
            _mm512_mask_mov_ps(res, _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(z, z), z),
        );
    }
    for i in (chunks * 16)..input.len() {
        output[i] = pos_ra_gate_scalar_elem(input[i], b);
    }
}

pub fn pos_ra_gate_slice(input: &[f32], output: &mut [f32], b: f32) {
    assert_eq!(input.len(), output.len(), "pos_ra_gate length mismatch");
    if input.is_empty() {
        return;
    }
    let run = |i_c: &[f32], o_c: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { pos_ra_gate_chunk_avx512(i_c, o_c, b) };
        }
        for (o, &z) in o_c.iter_mut().zip(i_c.iter()) {
            *o = pos_ra_gate_scalar_elem(z, b);
        }
    };
    if input.len() >= PAR_ELEM_THRESHOLD {
        input
            .par_chunks(PAR_CHUNK_ELEMS)
            .zip(output.par_chunks_mut(PAR_CHUNK_ELEMS))
            .for_each(|(i, o)| run(i, o));
    } else {
        run(input, output);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ra_gelu_and_ra_erf_parity() {
        let xs: Vec<f32> = (-40..=40).map(|i| (i as f32) * 0.25).collect();
        let mut gelu_out = vec![0.0_f32; xs.len()];
        let mut erf_out = vec![0.0_f32; xs.len()];
        ra_gelu_slice(&xs, &mut gelu_out);
        ra_erf_slice(&xs, &mut erf_out);
        for (i, &x) in xs.iter().enumerate() {
            assert!((gelu_out[i] - ra_gelu_scalar_elem(x)).abs() < 1e-5);
            assert!((erf_out[i] - ra_erf_scalar_elem(x)).abs() < 1e-5);
        }
    }
}
