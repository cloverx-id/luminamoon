use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use crate::common::ra_norm_terms_avx512;
use crate::common::ra_norm_terms_scalar;

use super::activations::ra_erf_scalar_elem;
#[cfg(target_arch = "x86_64")]
use super::activations::ra_erf_vec_avx512;

const PAR_ELEM_THRESHOLD: usize = 32_768;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn dynamic_ra_tanh_row_avx512(
    input: &[f32],
    output: &mut [f32],
    alpha: f32,
    shift: f32,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    b: f32,
) {
    use std::arch::x86_64::*;
    let chunks = input.len() / 16;
    let (alpha_v, shift_v, b_vec) = (
        _mm512_set1_ps(alpha),
        _mm512_set1_ps(shift),
        _mm512_set1_ps(b),
    );
    let (one_vec, inf_vec, sign_mask_i32) = (
        _mm512_set1_ps(1.0_f32),
        _mm512_set1_ps(f32::INFINITY),
        _mm512_set1_epi32(i32::MIN),
    );
    for i in 0..chunks {
        let off = i * 16;
        let z = _mm512_fmadd_ps(_mm512_loadu_ps(input.as_ptr().add(off)), alpha_v, shift_v);
        let (ub, ua, uz) = ra_norm_terms_avx512(z, b_vec, one_vec, inf_vec, sign_mask_i32);
        let sum = _mm512_add_ps(ub, ua);
        let mut y = _mm512_div_ps(
            _mm512_mul_ps(_mm512_mul_ps(b_vec, sum), uz),
            _mm512_fmadd_ps(ub, sum, _mm512_mul_ps(ua, ua)),
        );
        if let Some(w) = weight {
            y = _mm512_mul_ps(y, _mm512_loadu_ps(w.as_ptr().add(off)));
        }
        if let Some(bi) = bias {
            y = _mm512_add_ps(y, _mm512_loadu_ps(bi.as_ptr().add(off)));
        }
        _mm512_storeu_ps(output.as_mut_ptr().add(off), y);
    }
    for i in (chunks * 16)..input.len() {
        let (ub, ua, uz) = ra_norm_terms_scalar(input[i] * alpha + shift, b);
        let mut y = (b * (ub + ua) * uz) / (ub * (ub + ua) + ua * ua);
        if let Some(w) = weight {
            y *= w[i];
        }
        if let Some(bi) = bias {
            y += bi[i];
        }
        output[i] = y;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dynamic_ra_tanh_batch_f32(
    input: &[f32],
    output: &mut [f32],
    alpha: f32,
    shift: f32,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
    b: f32,
) {
    let expected = rows.checked_mul(cols).expect("rows * cols overflow");
    assert_eq!(input.len(), expected);
    assert_eq!(output.len(), expected);
    if let Some(w) = weight {
        assert_eq!(w.len(), cols, "weight length must match cols");
    }
    if let Some(bi) = bias {
        assert_eq!(bi.len(), cols, "bias length must match cols");
    }
    if rows == 0 || cols == 0 {
        return;
    }
    let run_row = |i_r: &[f32], o_r: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dynamic_ra_tanh_row_avx512(i_r, o_r, alpha, shift, weight, bias, b) };
        }
        for i in 0..i_r.len() {
            let (ub, ua, uz) = ra_norm_terms_scalar(i_r[i] * alpha + shift, b);
            let mut y = (b * (ub + ua) * uz) / (ub * (ub + ua) + ua * ua);
            if let Some(w) = weight {
                y *= w[i];
            }
            if let Some(bi) = bias {
                y += bi[i];
            }
            o_r[i] = y;
        }
    };
    if rows >= 16 && expected >= PAR_ELEM_THRESHOLD {
        let rows_per_task = (16_384 / cols).clamp(1, 32);
        let task_elems = rows_per_task * cols;
        input
            .par_chunks(task_elems)
            .zip(output.par_chunks_mut(task_elems))
            .for_each(|(i_c, o_c)| {
                for (i, o) in i_c.chunks_exact(cols).zip(o_c.chunks_exact_mut(cols)) {
                    run_row(i, o);
                }
            });
    } else {
        for (i, o) in input.chunks_exact(cols).zip(output.chunks_exact_mut(cols)) {
            run_row(i, o);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn dynamic_ra_erf_row_avx512(
    input: &[f32],
    output: &mut [f32],
    alpha: f32,
    shift: f32,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
) {
    use std::arch::x86_64::*;
    let chunks = input.len() / 16;
    let (alpha_v, shift_v) = (_mm512_set1_ps(alpha), _mm512_set1_ps(shift));
    for i in 0..chunks {
        let off = i * 16;
        let z = _mm512_fmadd_ps(_mm512_loadu_ps(input.as_ptr().add(off)), alpha_v, shift_v);
        let mut y = ra_erf_vec_avx512(z);
        if let Some(w) = weight {
            y = _mm512_mul_ps(y, _mm512_loadu_ps(w.as_ptr().add(off)));
        }
        if let Some(bi) = bias {
            y = _mm512_add_ps(y, _mm512_loadu_ps(bi.as_ptr().add(off)));
        }
        _mm512_storeu_ps(output.as_mut_ptr().add(off), y);
    }
    for i in (chunks * 16)..input.len() {
        let mut y = ra_erf_scalar_elem(input[i] * alpha + shift);
        if let Some(w) = weight {
            y *= w[i];
        }
        if let Some(bi) = bias {
            y += bi[i];
        }
        output[i] = y;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dynamic_ra_erf_batch_f32(
    input: &[f32],
    output: &mut [f32],
    alpha: f32,
    shift: f32,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
) {
    let expected = rows.checked_mul(cols).expect("rows * cols overflow");
    assert_eq!(input.len(), expected);
    assert_eq!(output.len(), expected);
    if let Some(w) = weight {
        assert_eq!(w.len(), cols, "weight length must match cols");
    }
    if let Some(bi) = bias {
        assert_eq!(bi.len(), cols, "bias length must match cols");
    }
    if rows == 0 || cols == 0 {
        return;
    }
    let run_row = |i_r: &[f32], o_r: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dynamic_ra_erf_row_avx512(i_r, o_r, alpha, shift, weight, bias) };
        }
        for i in 0..i_r.len() {
            let mut y = ra_erf_scalar_elem(i_r[i] * alpha + shift);
            if let Some(w) = weight {
                y *= w[i];
            }
            if let Some(bi) = bias {
                y += bi[i];
            }
            o_r[i] = y;
        }
    };
    if rows >= 16 && expected >= PAR_ELEM_THRESHOLD {
        let rows_per_task = (16_384 / cols).clamp(1, 32);
        let task_elems = rows_per_task * cols;
        input
            .par_chunks(task_elems)
            .zip(output.par_chunks_mut(task_elems))
            .for_each(|(i_c, o_c)| {
                for (i, o) in i_c.chunks_exact(cols).zip(o_c.chunks_exact_mut(cols)) {
                    run_row(i, o);
                }
            });
    } else {
        for (i, o) in input.chunks_exact(cols).zip(output.chunks_exact_mut(cols)) {
            run_row(i, o);
        }
    }
}
