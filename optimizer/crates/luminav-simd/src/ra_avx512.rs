#[cfg(target_arch = "x86_64")]
use crate::common::ra_norm_terms_avx512;
#[cfg(target_arch = "x86_64")]
use crate::ra::{ra_glu_slice_scalar, ra_swiglu_slice_scalar, ra_tanh_slice_scalar};

#[inline]
pub(crate) fn try_ra_norm_avx512(
    input: &[f32],
    output: &mut [f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("fma")
    {
        unsafe { ra_norm_slice_avx512(input, output, weight, bias, eps) };
        return true;
    }
    let _ = (input, output, weight, bias, eps);
    false
}

#[inline]
pub(crate) fn try_ra_tanh_avx512(input: &[f32], output: &mut [f32], b: f32) -> bool {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("fma")
    {
        unsafe { ra_tanh_slice_avx512(input, output, b) };
        return true;
    }
    let _ = (input, output, b);
    false
}

#[inline]
pub(crate) fn try_ra_swiglu_avx512(
    gate: &[f32],
    up: &[f32],
    output: &mut [f32],
    b: f32,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("fma")
    {
        unsafe { ra_swiglu_slice_avx512(gate, up, output, b) };
        return true;
    }
    let _ = (gate, up, output, b);
    false
}

#[inline]
pub(crate) fn try_ra_glu_avx512(gate: &[f32], up: &[f32], output: &mut [f32], b: f32) -> bool {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("fma")
    {
        unsafe { ra_glu_slice_avx512(gate, up, output, b) };
        return true;
    }
    let _ = (gate, up, output, b);
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
pub(crate) unsafe fn ra_norm_slice_avx512(
    input: &[f32],
    output: &mut [f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    use std::arch::x86_64::*;
    let len = input.len();
    let chunks = len / 16;
    let in_ptr = input.as_ptr();
    let out_ptr = output.as_mut_ptr();

    let mut sum0 = _mm512_setzero_ps();
    let mut sum1 = _mm512_setzero_ps();
    let mut c = 0usize;
    while c + 2 <= chunks {
        let v0 = _mm512_loadu_ps(in_ptr.add(c * 16));
        let v1 = _mm512_loadu_ps(in_ptr.add((c + 1) * 16));
        sum0 = _mm512_add_ps(sum0, _mm512_abs_ps(v0));
        sum1 = _mm512_add_ps(sum1, _mm512_abs_ps(v1));
        c += 2;
    }
    if c < chunks {
        sum0 = _mm512_add_ps(sum0, _mm512_abs_ps(_mm512_loadu_ps(in_ptr.add(c * 16))));
    }
    let mut total_sum = _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1));
    for &x in &input[chunks * 16..] {
        total_sum += x.abs();
    }

    let l1_mean = if total_sum.is_finite() {
        total_sum / (len as f32)
    } else {
        let sum_f64: f64 = input.iter().map(|&x| f64::from(x.abs())).sum();
        (sum_f64 / (len as f64)) as f32
    };
    let inv_scale = 1.0_f32 / (l1_mean + eps);
    let inv_scale_vec = _mm512_set1_ps(inv_scale);

    match (weight, bias) {
        (Some(w), Some(b)) => {
            let wp = w.as_ptr();
            let bp = b.as_ptr();
            for i in 0..chunks {
                let off = i * 16;
                let x = _mm512_loadu_ps(in_ptr.add(off));
                let wv = _mm512_loadu_ps(wp.add(off));
                let bv = _mm512_loadu_ps(bp.add(off));
                let scaled = _mm512_mul_ps(x, inv_scale_vec);
                _mm512_storeu_ps(out_ptr.add(off), _mm512_fmadd_ps(scaled, wv, bv));
            }
        }
        (Some(w), None) => {
            let wp = w.as_ptr();
            for i in 0..chunks {
                let off = i * 16;
                let x = _mm512_loadu_ps(in_ptr.add(off));
                let wv = _mm512_loadu_ps(wp.add(off));
                _mm512_storeu_ps(
                    out_ptr.add(off),
                    _mm512_mul_ps(_mm512_mul_ps(x, inv_scale_vec), wv),
                );
            }
        }
        (None, Some(b)) => {
            let bp = b.as_ptr();
            for i in 0..chunks {
                let off = i * 16;
                let x = _mm512_loadu_ps(in_ptr.add(off));
                let bv = _mm512_loadu_ps(bp.add(off));
                _mm512_storeu_ps(out_ptr.add(off), _mm512_fmadd_ps(x, inv_scale_vec, bv));
            }
        }
        (None, None) => {
            for i in 0..chunks {
                let off = i * 16;
                let x = _mm512_loadu_ps(in_ptr.add(off));
                _mm512_storeu_ps(out_ptr.add(off), _mm512_mul_ps(x, inv_scale_vec));
            }
        }
    }

    for i in (chunks * 16)..len {
        let mut val = input[i] * inv_scale;
        if let Some(w) = weight {
            val *= w[i];
        }
        if let Some(b) = bias {
            val += b[i];
        }
        output[i] = val;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
pub(crate) unsafe fn ra_tanh_slice_avx512(input: &[f32], output: &mut [f32], b: f32) {
    use std::arch::x86_64::*;
    let len = input.len();
    let chunks = len / 16;
    let b_vec = _mm512_set1_ps(b);
    let one_vec = _mm512_set1_ps(1.0_f32);
    let inf_vec = _mm512_set1_ps(f32::INFINITY);
    let sign_mask_i32 = _mm512_set1_epi32(i32::MIN);

    for c in 0..chunks {
        let off = c * 16;
        let x = _mm512_loadu_ps(input.as_ptr().add(off));
        let (ub, ua, uz) = ra_norm_terms_avx512(x, b_vec, one_vec, inf_vec, sign_mask_i32);
        let sum = _mm512_add_ps(ub, ua);
        let num = _mm512_mul_ps(_mm512_mul_ps(b_vec, sum), uz);
        let den = _mm512_fmadd_ps(ub, sum, _mm512_mul_ps(ua, ua));
        _mm512_storeu_ps(output.as_mut_ptr().add(off), _mm512_div_ps(num, den));
    }
    if chunks * 16 < len {
        ra_tanh_slice_scalar(&input[chunks * 16..], &mut output[chunks * 16..], b);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
pub(crate) unsafe fn ra_swiglu_slice_avx512(
    gate: &[f32],
    up: &[f32],
    output: &mut [f32],
    b: f32,
) {
    use std::arch::x86_64::*;
    let len = gate.len();
    let chunks = len / 16;
    let b_vec = _mm512_set1_ps(b);
    let half_vec = _mm512_set1_ps(0.5_f32);
    let half_b_vec = _mm512_set1_ps(0.5_f32 * b);
    let one_vec = _mm512_set1_ps(1.0_f32);
    let zero_vec = _mm512_setzero_ps();
    let inf_vec = _mm512_set1_ps(f32::INFINITY);
    let sign_mask_i32 = _mm512_set1_epi32(i32::MIN);

    for c in 0..chunks {
        let off = c * 16;
        let z = _mm512_loadu_ps(gate.as_ptr().add(off));
        let u = _mm512_loadu_ps(up.as_ptr().add(off));
        let (ub, ua, uz) = ra_norm_terms_avx512(z, b_vec, one_vec, inf_vec, sign_mask_i32);
        let den = _mm512_fmadd_ps(ub, _mm512_add_ps(ub, ua), _mm512_mul_ps(ua, ua));
        let inv_dn = _mm512_div_ps(one_vec, den);
        let q = _mm512_mul_ps(_mm512_mul_ps(half_vec, _mm512_mul_ps(ub, ub)), inv_dn);
        let pos_s = _mm512_mul_ps(z, _mm512_sub_ps(one_vec, q));
        let neg_s = _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(half_b_vec, ub), uz), inv_dn);
        let is_pos = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(z, zero_vec);
        let s = _mm512_mask_mov_ps(neg_s, is_pos, pos_s);
        _mm512_storeu_ps(output.as_mut_ptr().add(off), _mm512_mul_ps(s, u));
    }
    if chunks * 16 < len {
        ra_swiglu_slice_scalar(
            &gate[chunks * 16..],
            &up[chunks * 16..],
            &mut output[chunks * 16..],
            b,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
pub(crate) unsafe fn ra_glu_slice_avx512(gate: &[f32], up: &[f32], output: &mut [f32], b: f32) {
    use std::arch::x86_64::*;
    let len = gate.len();
    let chunks = len / 16;
    let b_vec = _mm512_set1_ps(b);
    let one_vec = _mm512_set1_ps(1.0_f32);
    let inf_vec = _mm512_set1_ps(f32::INFINITY);
    let sign_mask_i32 = _mm512_set1_epi32(i32::MIN);

    for c in 0..chunks {
        let off = c * 16;
        let z = _mm512_loadu_ps(gate.as_ptr().add(off));
        let u = _mm512_loadu_ps(up.as_ptr().add(off));
        let (ub, ua, uz) = ra_norm_terms_avx512(z, b_vec, one_vec, inf_vec, sign_mask_i32);
        let sum = _mm512_add_ps(ub, ua);
        let num = _mm512_mul_ps(_mm512_mul_ps(b_vec, sum), uz);
        let den = _mm512_fmadd_ps(ub, sum, _mm512_mul_ps(ua, ua));
        _mm512_storeu_ps(
            output.as_mut_ptr().add(off),
            _mm512_mul_ps(_mm512_div_ps(num, den), u),
        );
    }
    if chunks * 16 < len {
        ra_glu_slice_scalar(
            &gate[chunks * 16..],
            &up[chunks * 16..],
            &mut output[chunks * 16..],
            b,
        );
    }
}
