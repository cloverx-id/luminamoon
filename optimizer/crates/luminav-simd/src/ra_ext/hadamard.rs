use rayon::prelude::*;

const PAR_ELEM_THRESHOLD: usize = 32_768;
const PAR_CHUNK_ELEMS: usize = 16_384;

#[inline(always)]
fn h16_block_scalar(src: &[f32], dst: &mut [f32]) {
    let mut b = [0.0_f32; 16];
    b.copy_from_slice(src);
    for i in (0..16).step_by(2) {
        let (x, y) = (b[i], b[i + 1]);
        b[i] = x + y;
        b[i + 1] = x - y;
    }
    for i in (0..16).step_by(4) {
        for j in 0..2 {
            let (x, y) = (b[i + j], b[i + j + 2]);
            b[i + j] = x + y;
            b[i + j + 2] = x - y;
        }
    }
    for i in (0..16).step_by(8) {
        for j in 0..4 {
            let (x, y) = (b[i + j], b[i + j + 4]);
            b[i + j] = x + y;
            b[i + j + 4] = x - y;
        }
    }
    for j in 0..8 {
        let (x, y) = (b[j], b[j + 8]);
        b[j] = (x + y) * 0.25_f32;
        b[j + 8] = (x - y) * 0.25_f32;
    }
    dst.copy_from_slice(&b);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
unsafe fn h16_zmm_avx512(v: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let a = _mm512_moveldup_ps(v);
    let b = _mm512_movehdup_ps(v);
    let v = _mm512_mask_sub_ps(_mm512_add_ps(a, b), 0xAAAA, a, b);
    let shuf2 = _mm512_shuffle_ps::<0x4E>(v, v);
    let v = _mm512_mask_sub_ps(_mm512_add_ps(v, shuf2), 0xCCCC, shuf2, v);
    let shuf4 = _mm512_shuffle_f32x4::<0xB1>(v, v);
    let v = _mm512_mask_sub_ps(_mm512_add_ps(v, shuf4), 0xF0F0, shuf4, v);
    let shuf8 = _mm512_shuffle_f32x4::<0x4E>(v, v);
    let v = _mm512_mask_sub_ps(_mm512_add_ps(v, shuf8), 0xFF00, shuf8, v);
    _mm512_mul_ps(v, _mm512_set1_ps(0.25_f32))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn hadamard_h16_chunk_avx512(input: &[f32], output: &mut [f32]) {
    use std::arch::x86_64::*;
    let blocks = input.len() / 16;
    for blk in 0..blocks {
        let off = blk * 16;
        let v = _mm512_loadu_ps(input.as_ptr().add(off));
        _mm512_storeu_ps(output.as_mut_ptr().add(off), h16_zmm_avx512(v));
    }
}

pub fn hadamard_h16_batch_f32(input: &[f32], output: &mut [f32]) {
    assert_eq!(input.len(), output.len());
    assert!(
        input.len().is_multiple_of(16),
        "H16 requires length divisible by 16"
    );
    if input.is_empty() {
        return;
    }
    let run_chunk = |i_c: &[f32], o_c: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { hadamard_h16_chunk_avx512(i_c, o_c) };
        }
        for (src, dst) in i_c
            .as_chunks::<16>()
            .0
            .iter()
            .zip(o_c.as_chunks_mut::<16>().0.iter_mut())
        {
            h16_block_scalar(src, dst);
        }
    };
    if input.len() >= PAR_ELEM_THRESHOLD {
        input
            .par_chunks(PAR_CHUNK_ELEMS)
            .zip(output.par_chunks_mut(PAR_CHUNK_ELEMS))
            .for_each(|(i_c, o_c)| run_chunk(i_c, o_c));
    } else {
        run_chunk(input, output);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn hadamard_ranorm_h16_row_avx512(
    input: &[f32],
    output: &mut [f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
    inverse_transform: bool,
) {
    use std::arch::x86_64::*;
    let cols = input.len();
    let blocks = cols / 16;
    let in_ptr = input.as_ptr();
    let out_ptr = output.as_mut_ptr();

    let mut sum_v = _mm512_setzero_ps();
    for blk in 0..blocks {
        let off = blk * 16;
        let rot = h16_zmm_avx512(_mm512_loadu_ps(in_ptr.add(off)));
        sum_v = _mm512_add_ps(sum_v, _mm512_abs_ps(rot));
        _mm512_storeu_ps(out_ptr.add(off), rot);
    }
    let total_sum = _mm512_reduce_add_ps(sum_v);
    let l1_mean = if total_sum.is_finite() {
        total_sum / (cols as f32)
    } else {
        let sum_f64: f64 = output.iter().map(|&v| f64::from(v.abs())).sum();
        (sum_f64 / (cols as f64)) as f32
    };
    let inv_scale_v = _mm512_set1_ps(1.0_f32 / (l1_mean + eps));

    for blk in 0..blocks {
        let off = blk * 16;
        let rot = _mm512_loadu_ps(out_ptr.add(off));
        let mut y = _mm512_mul_ps(rot, inv_scale_v);
        if let Some(w) = weight {
            y = _mm512_mul_ps(y, _mm512_loadu_ps(w.as_ptr().add(off)));
        }
        if let Some(b) = bias {
            y = _mm512_add_ps(y, _mm512_loadu_ps(b.as_ptr().add(off)));
        }
        if inverse_transform {
            y = h16_zmm_avx512(y);
        }
        _mm512_storeu_ps(out_ptr.add(off), y);
    }
}

fn hadamard_ranorm_h16_row(
    input: &[f32],
    output: &mut [f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
    inverse_transform: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("fma")
    {
        return unsafe {
            hadamard_ranorm_h16_row_avx512(input, output, weight, bias, eps, inverse_transform)
        };
    }
    let cols = input.len();
    for (src, dst) in input
        .as_chunks::<16>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<16>().0.iter_mut())
    {
        h16_block_scalar(src, dst);
    }
    let mut sum = 0.0_f32;
    for &v in output.iter() {
        sum += v.abs();
    }
    let l1_mean = if sum.is_finite() {
        sum / (cols as f32)
    } else {
        let sum_f64: f64 = output.iter().map(|&v| f64::from(v.abs())).sum();
        (sum_f64 / (cols as f64)) as f32
    };
    let inv_scale = 1.0_f32 / (l1_mean + eps);
    for i in 0..cols {
        let mut y = output[i] * inv_scale;
        if let Some(w) = weight {
            y *= w[i];
        }
        if let Some(b) = bias {
            y += b[i];
        }
        output[i] = y;
    }
    if inverse_transform {
        let mut tmp = [0.0_f32; 16];
        for blk in output.as_chunks_mut::<16>().0 {
            tmp.copy_from_slice(blk);
            h16_block_scalar(&tmp, blk);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn hadamard_ranorm_h16_batch_f32(
    input: &[f32],
    output: &mut [f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
    eps: f32,
    inverse_transform: bool,
) {
    let expected = rows.checked_mul(cols).expect("rows * cols overflow");
    assert_eq!(input.len(), expected);
    assert_eq!(output.len(), expected);
    assert!(
        cols.is_multiple_of(16),
        "HadamardRaNorm H16 requires cols divisible by 16"
    );
    if let Some(w) = weight {
        assert_eq!(w.len(), cols, "weight length must match cols");
    }
    if let Some(bi) = bias {
        assert_eq!(bi.len(), cols, "bias length must match cols");
    }
    if rows == 0 || cols == 0 {
        return;
    }
    if rows >= 16 && expected >= 8192 {
        let rows_per_task = (PAR_CHUNK_ELEMS / cols).clamp(1, 32);
        let task_elems = rows_per_task * cols;
        input
            .par_chunks(task_elems)
            .zip(output.par_chunks_mut(task_elems))
            .for_each(|(i_c, o_c)| {
                for (i_r, o_r) in i_c.chunks_exact(cols).zip(o_c.chunks_exact_mut(cols)) {
                    hadamard_ranorm_h16_row(i_r, o_r, weight, bias, eps, inverse_transform);
                }
            });
    } else {
        for (i_r, o_r) in input.chunks_exact(cols).zip(output.chunks_exact_mut(cols)) {
            hadamard_ranorm_h16_row(i_r, o_r, weight, bias, eps, inverse_transform);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_h16_avx512_matches_scalar_and_involution() {
        let src: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.25).collect();
        let mut out = vec![0.0_f32; 64];
        let mut ref_out = vec![0.0_f32; 64];
        hadamard_h16_batch_f32(&src, &mut out);
        for (s, d) in src
            .as_chunks::<16>()
            .0
            .iter()
            .zip(ref_out.as_chunks_mut::<16>().0.iter_mut())
        {
            h16_block_scalar(s, d);
        }
        for (a, b) in out.iter().zip(ref_out.iter()) {
            assert!((a - b).abs() < 1e-5, "H16 mismatch: {a} vs {b}");
        }
        let mut back = vec![0.0_f32; 64];
        hadamard_h16_batch_f32(&out, &mut back);
        for (a, b) in src.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1e-5, "H16 involution mismatch: {a} vs {b}");
        }
    }
}
