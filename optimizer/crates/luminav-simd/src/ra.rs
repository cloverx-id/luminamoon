#[cfg(target_arch = "x86_64")]
use crate::common::ra_norm_terms_avx2;
use crate::common::ra_norm_terms_scalar;

#[inline]
pub fn ra_norm_slice(
    input: &[f32],
    output: &mut [f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    let len = input.len();
    assert_eq!(output.len(), len, "Output slice length mismatch in ra_norm");
    if let Some(w) = weight {
        assert!(w.len() >= len, "Weight slice shorter than input in ra_norm");
    }
    if let Some(b) = bias {
        assert!(b.len() >= len, "Bias slice shorter than input in ra_norm");
    }
    if len == 0 {
        return;
    }

    if crate::ra_avx512::try_ra_norm_avx512(input, output, weight, bias, eps) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return unsafe { ra_norm_slice_avx2(input, output, weight, bias, eps) };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return unsafe { crate::neon::ra::ra_norm_slice_neon(input, output, weight, bias, eps) };
    }

    ra_norm_slice_scalar(input, output, weight, bias, eps);
}

pub fn ra_norm_batch_f32(
    input: &[f32],
    output: &mut [f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    let expected = rows.checked_mul(cols).expect("rows * cols overflow");
    assert_eq!(input.len(), expected, "input length mismatch");
    assert_eq!(output.len(), expected, "output length mismatch");
    if let Some(w) = weight {
        assert!(w.len() >= cols, "weight shorter than cols");
    }
    if let Some(b) = bias {
        assert!(b.len() >= cols, "bias shorter than cols");
    }
    if rows == 0 || cols == 0 {
        return;
    }
    let run_rows = |ic: &[f32], oc: &mut [f32]| {
        for (i, o) in ic.chunks_exact(cols).zip(oc.chunks_exact_mut(cols)) {
            ra_norm_slice(i, o, weight, bias, eps);
        }
    };
    if rows >= 32 && expected >= 4096 {
        use rayon::prelude::*;
        let task_elems = (16_384 / cols).clamp(1, 32) * cols;
        input
            .par_chunks(task_elems)
            .zip(output.par_chunks_mut(task_elems))
            .for_each(|(ic, oc)| run_rows(ic, oc));
    } else {
        run_rows(input, output);
    }
}

const RA_ELEM_PAR_THRESHOLD: usize = 32_768;

#[inline]
fn ra_tanh_chunk(input: &[f32], output: &mut [f32], b: f32) {
    if crate::ra_avx512::try_ra_tanh_avx512(input, output, b) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return unsafe { ra_tanh_slice_avx2(input, output, b) };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return unsafe { crate::neon::ra::ra_tanh_slice_neon(input, output, b) };
    }
    ra_tanh_slice_scalar(input, output, b);
}

#[inline]
pub fn ra_tanh_slice(input: &[f32], output: &mut [f32], b: f32) {
    assert_eq!(
        output.len(),
        input.len(),
        "Output slice length mismatch in ra_tanh"
    );
    if input.is_empty() {
        return;
    }
    if input.len() >= RA_ELEM_PAR_THRESHOLD {
        use rayon::prelude::*;
        input
            .par_chunks(16_384)
            .zip(output.par_chunks_mut(16_384))
            .for_each(|(i_c, o_c)| ra_tanh_chunk(i_c, o_c, b));
    } else {
        ra_tanh_chunk(input, output, b);
    }
}

#[inline]
fn ra_swiglu_chunk(gate: &[f32], up: &[f32], output: &mut [f32], b: f32) {
    if crate::ra_avx512::try_ra_swiglu_avx512(gate, up, output, b) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return unsafe { ra_swiglu_slice_avx2(gate, up, output, b) };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return unsafe { crate::neon::ra::ra_swiglu_slice_neon(gate, up, output, b) };
    }
    ra_swiglu_slice_scalar(gate, up, output, b);
}

#[inline]
pub fn ra_swiglu_slice(gate: &[f32], up: &[f32], output: &mut [f32], b: f32) {
    assert_eq!(
        up.len(),
        gate.len(),
        "Up slice length mismatch in ra_swiglu"
    );
    assert_eq!(
        output.len(),
        gate.len(),
        "Output slice length mismatch in ra_swiglu"
    );
    if gate.is_empty() {
        return;
    }
    if gate.len() >= RA_ELEM_PAR_THRESHOLD {
        use rayon::prelude::*;
        gate.par_chunks(16_384)
            .zip(up.par_chunks(16_384))
            .zip(output.par_chunks_mut(16_384))
            .for_each(|((g_c, u_c), o_c)| ra_swiglu_chunk(g_c, u_c, o_c, b));
    } else {
        ra_swiglu_chunk(gate, up, output, b);
    }
}

#[inline]
fn ra_glu_chunk(gate: &[f32], up: &[f32], output: &mut [f32], b: f32) {
    if crate::ra_avx512::try_ra_glu_avx512(gate, up, output, b) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return unsafe { ra_glu_slice_avx2(gate, up, output, b) };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return unsafe { crate::neon::ra::ra_glu_slice_neon(gate, up, output, b) };
    }
    ra_glu_slice_scalar(gate, up, output, b);
}

#[inline]
pub fn ra_glu_slice(gate: &[f32], up: &[f32], output: &mut [f32], b: f32) {
    let len = gate.len();
    assert_eq!(up.len(), len, "Up slice length mismatch in ra_glu");
    assert_eq!(output.len(), len, "Output slice length mismatch in ra_glu");
    if len == 0 {
        return;
    }
    if len >= RA_ELEM_PAR_THRESHOLD {
        use rayon::prelude::*;
        let chunk = 16_384;
        gate.par_chunks(chunk)
            .zip(up.par_chunks(chunk))
            .zip(output.par_chunks_mut(chunk))
            .for_each(|((g_c, u_c), o_c)| ra_glu_chunk(g_c, u_c, o_c, b));
    } else {
        ra_glu_chunk(gate, up, output, b);
    }
}

#[inline]
pub fn ra_norm_slice_scalar(
    input: &[f32],
    output: &mut [f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    let len = input.len();
    let mut sum_abs = 0.0_f32;
    for &x in input {
        sum_abs += x.abs();
    }
    let l1_mean = if sum_abs.is_finite() {
        sum_abs / (len as f32)
    } else {
        let sum_f64: f64 = input.iter().map(|&x| f64::from(x.abs())).sum();
        (sum_f64 / (len as f64)) as f32
    };
    let inv_scale = 1.0_f32 / (l1_mean + eps);

    match (weight, bias) {
        (Some(w), Some(b)) => {
            for i in 0..len {
                output[i] = input[i] * inv_scale * w[i] + b[i];
            }
        }
        (Some(w), None) => {
            for i in 0..len {
                output[i] = input[i] * inv_scale * w[i];
            }
        }
        (None, Some(b)) => {
            for i in 0..len {
                output[i] = input[i] * inv_scale + b[i];
            }
        }
        (None, None) => {
            for i in 0..len {
                output[i] = input[i] * inv_scale;
            }
        }
    }
}

#[inline(always)]
pub(crate) fn ra_tanh_eval_scalar(x: f32, b: f32) -> f32 {
    let (ub, ua, uz) = ra_norm_terms_scalar(x, b);
    (b * (ub + ua) * uz) / (ub * (ub + ua) + ua * ua)
}

#[inline(always)]
pub(crate) fn ra_swiglu_gate_scalar(z: f32, b: f32) -> f32 {
    let (ub, ua, uz) = ra_norm_terms_scalar(z, b);
    let inv_dn = 1.0_f32 / (ub * (ub + ua) + ua * ua);
    if z >= 0.0_f32 {
        let q = (0.5_f32 * ub * ub) * inv_dn;
        z * (1.0_f32 - q)
    } else {
        (0.5_f32 * b * ub) * uz * inv_dn
    }
}

#[inline]
pub fn ra_tanh_slice_scalar(input: &[f32], output: &mut [f32], b: f32) {
    for i in 0..input.len() {
        output[i] = ra_tanh_eval_scalar(input[i], b);
    }
}

#[inline]
pub fn ra_swiglu_slice_scalar(gate: &[f32], up: &[f32], output: &mut [f32], b: f32) {
    for i in 0..gate.len() {
        output[i] = ra_swiglu_gate_scalar(gate[i], b) * up[i];
    }
}

#[inline]
pub fn ra_glu_slice_scalar(gate: &[f32], up: &[f32], output: &mut [f32], b: f32) {
    for i in 0..gate.len() {
        output[i] = ra_tanh_eval_scalar(gate[i], b) * up[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ra_norm_slice_avx2(
    input: &[f32],
    output: &mut [f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    use std::arch::x86_64::*;
    let len = input.len();
    let chunks = len / 8;
    let remainder = len % 8;

    let sign_mask = _mm256_set1_ps(-0.0_f32);
    let mut sum_vec = _mm256_setzero_ps();

    for c in 0..chunks {
        let offset = c * 8;
        let v = _mm256_loadu_ps(input.as_ptr().add(offset));
        let abs_v = _mm256_andnot_ps(sign_mask, v);
        sum_vec = _mm256_add_ps(sum_vec, abs_v);
    }

    // Horizontal reduction of sum_vec
    let lo128 = _mm256_castps256_ps128(sum_vec);
    let hi128 = _mm256_extractf128_ps::<1>(sum_vec);
    let sum128 = _mm_add_ps(lo128, hi128);
    let hi64 = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, hi64);
    let hi32 = _mm_movehdup_ps(sum64);
    let sum32 = _mm_add_ss(sum64, hi32);
    let mut total_sum = _mm_cvtss_f32(sum32);

    for &x in input.iter().skip(chunks * 8) {
        total_sum += x.abs();
    }

    let l1_mean = if total_sum.is_finite() {
        total_sum / (len as f32)
    } else {
        let sum_f64: f64 = input.iter().map(|&x| f64::from(x.abs())).sum();
        (sum_f64 / (len as f64)) as f32
    };
    let inv_scale = 1.0_f32 / (l1_mean + eps);
    let inv_scale_vec = _mm256_set1_ps(inv_scale);

    for c in 0..chunks {
        let offset = c * 8;
        let x = _mm256_loadu_ps(input.as_ptr().add(offset));
        let mut scaled = _mm256_mul_ps(x, inv_scale_vec);

        if let Some(w) = weight {
            let w_vec = _mm256_loadu_ps(w.as_ptr().add(offset));
            scaled = _mm256_mul_ps(scaled, w_vec);
        }
        if let Some(b) = bias {
            let b_vec = _mm256_loadu_ps(b.as_ptr().add(offset));
            scaled = _mm256_add_ps(scaled, b_vec);
        }

        _mm256_storeu_ps(output.as_mut_ptr().add(offset), scaled);
    }

    if remainder > 0 {
        let start = chunks * 8;
        for i in start..len {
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
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ra_tanh_slice_avx2(input: &[f32], output: &mut [f32], b: f32) {
    use std::arch::x86_64::*;
    let len = input.len();
    let chunks = len / 8;
    let b_vec = _mm256_set1_ps(b);
    let one_vec = _mm256_set1_ps(1.0_f32);
    let inf_vec = _mm256_set1_ps(f32::INFINITY);
    let sign_mask = _mm256_set1_ps(-0.0_f32);

    for c in 0..chunks {
        let offset = c * 8;
        let x = _mm256_loadu_ps(input.as_ptr().add(offset));
        let (ub, ua, uz) = ra_norm_terms_avx2(x, b_vec, one_vec, inf_vec, sign_mask);
        let ub_plus_ua = _mm256_add_ps(ub, ua);
        let num = _mm256_mul_ps(_mm256_mul_ps(b_vec, ub_plus_ua), uz);
        let den = _mm256_fmadd_ps(ua, ua, _mm256_mul_ps(ub, ub_plus_ua));
        let res = _mm256_div_ps(num, den);
        _mm256_storeu_ps(output.as_mut_ptr().add(offset), res);
    }

    for i in (chunks * 8)..len {
        output[i] = ra_tanh_eval_scalar(input[i], b);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ra_swiglu_slice_avx2(gate: &[f32], up: &[f32], output: &mut [f32], b: f32) {
    use std::arch::x86_64::*;
    let len = gate.len();
    let chunks = len / 8;
    let b_vec = _mm256_set1_ps(b);
    let half_vec = _mm256_set1_ps(0.5_f32);
    let half_b_vec = _mm256_set1_ps(0.5_f32 * b);
    let sign_mask = _mm256_set1_ps(-0.0_f32);
    let one_vec = _mm256_set1_ps(1.0_f32);
    let inf_vec = _mm256_set1_ps(f32::INFINITY);
    let zero_vec = _mm256_setzero_ps();

    for c in 0..chunks {
        let offset = c * 8;
        let z = _mm256_loadu_ps(gate.as_ptr().add(offset));
        let u = _mm256_loadu_ps(up.as_ptr().add(offset));
        let (ub, ua, uz) = ra_norm_terms_avx2(z, b_vec, one_vec, inf_vec, sign_mask);
        let dn = _mm256_fmadd_ps(ua, ua, _mm256_mul_ps(ub, _mm256_add_ps(ub, ua)));
        let inv_dn = _mm256_div_ps(one_vec, dn);
        let q = _mm256_mul_ps(_mm256_mul_ps(half_vec, _mm256_mul_ps(ub, ub)), inv_dn);
        let pos_s = _mm256_mul_ps(z, _mm256_sub_ps(one_vec, q));
        let neg_s = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(half_b_vec, ub), uz), inv_dn);
        let ge_zero = _mm256_cmp_ps::<_CMP_GE_OQ>(z, zero_vec);
        let s = _mm256_blendv_ps(neg_s, pos_s, ge_zero);

        let out = _mm256_mul_ps(s, u);
        _mm256_storeu_ps(output.as_mut_ptr().add(offset), out);
    }

    for i in (chunks * 8)..len {
        output[i] = ra_swiglu_gate_scalar(gate[i], b) * up[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ra_glu_slice_avx2(gate: &[f32], up: &[f32], output: &mut [f32], b: f32) {
    use std::arch::x86_64::*;
    let len = gate.len();
    let chunks = len / 8;
    let b_vec = _mm256_set1_ps(b);
    let one_vec = _mm256_set1_ps(1.0_f32);
    let inf_vec = _mm256_set1_ps(f32::INFINITY);
    let sign_mask = _mm256_set1_ps(-0.0_f32);

    for c in 0..chunks {
        let offset = c * 8;
        let z = _mm256_loadu_ps(gate.as_ptr().add(offset));
        let u = _mm256_loadu_ps(up.as_ptr().add(offset));
        let (ub, ua, uz) = ra_norm_terms_avx2(z, b_vec, one_vec, inf_vec, sign_mask);
        let ub_plus_ua = _mm256_add_ps(ub, ua);
        let num = _mm256_mul_ps(_mm256_mul_ps(b_vec, ub_plus_ua), uz);
        let den = _mm256_fmadd_ps(ua, ua, _mm256_mul_ps(ub, ub_plus_ua));
        let ra_t = _mm256_div_ps(num, den);
        let out = _mm256_mul_ps(ra_t, u);
        _mm256_storeu_ps(output.as_mut_ptr().add(offset), out);
    }

    for i in (chunks * 8)..len {
        output[i] = ra_tanh_eval_scalar(gate[i], b) * up[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ra_softmax::ra_softmax_row;

    #[test]
    fn test_ra_norm_scale_homogeneity() {
        let x = [1.0_f32, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0, -10.0];
        let mut out1 = vec![0.0_f32; x.len()];
        let mut out2 = vec![0.0_f32; x.len()];

        ra_norm_slice(&x, &mut out1, None, None, 1e-6);

        let alpha = 3.5_f32;
        let x_scaled: Vec<f32> = x.iter().map(|&v| v * alpha).collect();
        ra_norm_slice(&x_scaled, &mut out2, None, None, 1e-6);

        for i in 0..x.len() {
            assert!((out1[i] - out2[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_ra_norm_batch_matches_per_row() {
        for &(rows, cols) in &[(4usize, 17usize), (40usize, 128usize)] {
            let input: Vec<f32> = (0..rows * cols)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.25)
                .collect();
            let weight: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
            let bias: Vec<f32> = (0..cols).map(|i| -0.2 + (i % 5) as f32 * 0.05).collect();
            let mut out_batch = vec![0.0_f32; rows * cols];
            let mut out_ref = vec![0.0_f32; rows * cols];

            ra_norm_batch_f32(
                &input,
                &mut out_batch,
                Some(&weight),
                Some(&bias),
                rows,
                cols,
                1e-6,
            );
            for r in 0..rows {
                let s = r * cols;
                ra_norm_slice_scalar(
                    &input[s..s + cols],
                    &mut out_ref[s..s + cols],
                    Some(&weight),
                    Some(&bias),
                    1e-6,
                );
            }
            for i in 0..out_batch.len() {
                assert!((out_batch[i] - out_ref[i]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_ra_tanh_bounds_and_symmetry() {
        let b = 1.2_f32;
        let inputs = [-500.0_f32, -10.0, -1.0, 0.0, 1.0, 10.0, 500.0];
        let mut outputs = vec![0.0_f32; inputs.len()];

        ra_tanh_slice(&inputs, &mut outputs, b);

        for &y in &outputs {
            assert!(y > -b && y < b);
        }

        // Test symmetry f(-x) == -f(x)
        assert_eq!(outputs[3], 0.0); // f(0) == 0
        assert!((outputs[2] + outputs[4]).abs() < 1e-6); // f(-1) + f(1) == 0
        assert!((outputs[1] + outputs[5]).abs() < 1e-6); // f(-10) + f(10) == 0
    }

    #[test]
    fn test_ra_swiglu_and_ra_glu_parity() {
        let gate = [
            -50.0_f32, -10.0, -2.0, -1.0, -0.5, 0.0, 0.5, 2.0, 10.0, 50.0,
        ];
        let up = [5.0_f32; 10];
        for b in [1.0_f32, 2.5_f32] {
            let mut swi = vec![0.0_f32; gate.len()];
            let mut swi_sc = vec![0.0_f32; gate.len()];
            ra_swiglu_slice(&gate, &up, &mut swi, b);
            ra_swiglu_slice_scalar(&gate, &up, &mut swi_sc, b);

            let mut glu = vec![0.0_f32; gate.len()];
            let mut glu_sc = vec![0.0_f32; gate.len()];
            ra_glu_slice(&gate, &up, &mut glu, b);
            ra_glu_slice_scalar(&gate, &up, &mut glu_sc, b);

            for i in 0..gate.len() {
                assert!((swi[i] - swi_sc[i]).abs() < 1e-5);
                assert!((glu[i] - glu_sc[i]).abs() < 1e-5);
                assert!(glu[i].abs() <= b * 5.0 + 1e-5);
            }
            // At z = 0, both RaSwiGLU and RaGLU must be 0.
            assert_eq!(swi[5], 0.0);
            assert_eq!(glu[5], 0.0);
        }
    }

    #[test]
    fn test_ra_softmax_compact_support() {
        // Token 0 is max (10.0), Token 1 is 10.0 - 5.0 = 5.0 (Delta = 5 < 16), Token 2 is 10.0 - 30.0 = -20.0 (Delta = 30 >= 16)
        let scores = [10.0_f32, 5.0, -20.0];
        let mut p = vec![0.0_f32; scores.len()];

        ra_softmax_row(&scores, &mut p, 0.0625);

        // Sum must be 1.0
        let sum: f32 = p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);

        // Token 2 has Delta = 30 >= 16 -> must be exactly 0.0
        assert_eq!(p[2], 0.0);
        assert!(p[0] > p[1]);
        assert!(p[1] > 0.0);
    }

    #[test]
    fn test_ra_activations_extreme_fp32_no_nan() {
        let gate = [
            -3.0e38_f32,
            -1.0e30,
            -1.0e20,
            -10.0,
            0.0,
            10.0,
            1.0e20,
            1.0e30,
            3.0e38,
        ];
        let up = [1.0_f32; 9];
        let mut tanh_out = vec![0.0_f32; 9];
        let mut swi_out = vec![0.0_f32; 9];
        let mut glu_out = vec![0.0_f32; 9];
        ra_tanh_slice(&gate, &mut tanh_out, 1.5);
        ra_swiglu_slice(&gate, &up, &mut swi_out, 1.5);
        ra_glu_slice(&gate, &up, &mut glu_out, 1.5);
        for i in 0..9 {
            assert!(tanh_out[i].is_finite() && swi_out[i].is_finite() && glu_out[i].is_finite());
        }
        assert!((tanh_out[0] + 1.5).abs() < 1e-6 && (tanh_out[8] - 1.5).abs() < 1e-6);
        assert!(swi_out[0].abs() < 1e-30 && swi_out[0] <= 0.0);
    }
}
