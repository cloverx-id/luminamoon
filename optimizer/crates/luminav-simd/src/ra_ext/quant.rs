use rayon::prelude::*;

const PAR_ELEM_THRESHOLD: usize = 32_768;
const PAR_CHUNK_ELEMS: usize = 16_384;

#[inline(always)]
fn snap_fp4_mag_scalar(mag: f32) -> f32 {
    if mag < 0.25_f32 {
        0.0_f32
    } else if mag < 0.75_f32 {
        0.5_f32
    } else if mag < 1.25_f32 {
        1.0_f32
    } else if mag < 1.75_f32 {
        1.5_f32
    } else if mag < 2.5_f32 {
        2.0_f32
    } else if mag < 3.5_f32 {
        3.0_f32
    } else if mag < 5.0_f32 {
        4.0_f32
    } else {
        6.0_f32
    }
}

#[inline(always)]
fn e8m0_scale_pair(max_abs: f32, max_grid: f32, exp_max: f32) -> (f32, f32) {
    if max_abs <= 0.0_f32 {
        return (1.0_f32, 1.0_f32);
    }
    let ratio = max_abs.max(1.0e-38_f32) / max_grid;
    let bits = ratio.to_bits();
    let exp = ((bits >> 23) as i32) - 127;
    let ceil_exp = if (bits & 0x007F_FFFF) != 0 {
        exp + 1
    } else {
        exp
    };
    let clamped = ceil_exp.clamp(-126, exp_max as i32);
    let scale = f32::from_bits(((clamped + 127) as u32) << 23);
    let inv_scale = if clamped == 127 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits(((-clamped + 127) as u32) << 23)
    };
    (scale, inv_scale)
}

#[inline(always)]
fn f32_roundtrip_fp16_scalar(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let clamped = x.clamp(-65504.0_f32, 65504.0_f32);
    let bits = clamped.to_bits();
    let sign = bits & 0x8000_0000;
    let abs_bits = bits & 0x7FFF_FFFF;
    let exp = (abs_bits >> 23) as i32 - 127;
    if exp < -24 {
        return f32::from_bits(sign);
    }
    if exp < -14 {
        let step = f32::from_bits(0x3380_0000);
        let inv_step = f32::from_bits(0x4B80_0000);
        return (clamped * inv_step).round_ties_even() * step;
    }
    let lsb = (abs_bits >> 13) & 1;
    let rounded = abs_bits + 0x0000_0FFF + lsb;
    f32::from_bits(sign | (rounded & 0xFFFF_E000))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
unsafe fn quant_fp4_vec_avx512(
    v: std::arch::x86_64::__m512,
    inv_scale_v: std::arch::x86_64::__m512,
    scale_v: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_ps();
    let scaled = _mm512_mul_ps(v, inv_scale_v);
    let mag = _mm512_min_ps(_mm512_abs_ps(scaled), _mm512_set1_ps(6.0_f32));
    let mut q = zero;
    q = _mm512_mask_mov_ps(
        q,
        _mm512_cmp_ps_mask::<_CMP_GE_OQ>(mag, _mm512_set1_ps(0.25)),
        _mm512_set1_ps(0.5),
    );
    q = _mm512_mask_mov_ps(
        q,
        _mm512_cmp_ps_mask::<_CMP_GE_OQ>(mag, _mm512_set1_ps(0.75)),
        _mm512_set1_ps(1.0),
    );
    q = _mm512_mask_mov_ps(
        q,
        _mm512_cmp_ps_mask::<_CMP_GE_OQ>(mag, _mm512_set1_ps(1.25)),
        _mm512_set1_ps(1.5),
    );
    q = _mm512_mask_mov_ps(
        q,
        _mm512_cmp_ps_mask::<_CMP_GE_OQ>(mag, _mm512_set1_ps(1.75)),
        _mm512_set1_ps(2.0),
    );
    q = _mm512_mask_mov_ps(
        q,
        _mm512_cmp_ps_mask::<_CMP_GE_OQ>(mag, _mm512_set1_ps(2.5)),
        _mm512_set1_ps(3.0),
    );
    q = _mm512_mask_mov_ps(
        q,
        _mm512_cmp_ps_mask::<_CMP_GE_OQ>(mag, _mm512_set1_ps(3.5)),
        _mm512_set1_ps(4.0),
    );
    q = _mm512_mask_mov_ps(
        q,
        _mm512_cmp_ps_mask::<_CMP_GE_OQ>(mag, _mm512_set1_ps(5.0)),
        _mm512_set1_ps(6.0),
    );
    let signed_q = _mm512_mask_mov_ps(
        q,
        _mm512_cmp_ps_mask::<_CMP_LT_OQ>(scaled, zero),
        _mm512_sub_ps(zero, q),
    );
    let deq = _mm512_min_ps(
        _mm512_max_ps(_mm512_mul_ps(signed_q, scale_v), _mm512_set1_ps(-f32::MAX)),
        _mm512_set1_ps(f32::MAX),
    );
    _mm512_mask_mov_ps(deq, _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v), v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn quantize_e8m0_block32_avx512(src: &[f32], dst: &mut [f32], is_fp16: bool) {
    use std::arch::x86_64::*;
    let v0 = _mm512_loadu_ps(src.as_ptr());
    let v1 = _mm512_loadu_ps(src.as_ptr().add(16));
    let inf_v = _mm512_set1_ps(f32::INFINITY);
    let a0 = _mm512_abs_ps(v0);
    let a1 = _mm512_abs_ps(v1);
    let fa0 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask::<_CMP_LT_OQ>(a0, inf_v), a0);
    let fa1 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask::<_CMP_LT_OQ>(a1, inf_v), a1);
    let max_abs = _mm512_reduce_max_ps(_mm512_max_ps(fa0, fa1));

    if is_fp16 {
        let (scale, inv_scale) = e8m0_scale_pair(max_abs, 1.0_f32, 126.0_f32);
        let (inv_v, sc_v) = (_mm512_set1_ps(inv_scale), _mm512_set1_ps(scale));
        let (fp16_min, fp16_max) = (_mm512_set1_ps(-65504.0_f32), _mm512_set1_ps(65504.0_f32));
        let (f32_min, f32_max) = (_mm512_set1_ps(-f32::MAX), _mm512_set1_ps(f32::MAX));
        for (idx, v) in [(0usize, v0), (16usize, v1)] {
            let s = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v, inv_v), fp16_min), fp16_max);
            let q = _mm512_cvtph_ps(_mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(s));
            let deq = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(q, sc_v), f32_min), f32_max);
            _mm512_storeu_ps(
                dst.as_mut_ptr().add(idx),
                _mm512_mask_mov_ps(deq, _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v), v),
            );
        }
    } else {
        let (scale, inv_scale) = e8m0_scale_pair(max_abs, 6.0_f32, 127.0_f32);
        let (inv_v, sc_v) = (_mm512_set1_ps(inv_scale), _mm512_set1_ps(scale));
        _mm512_storeu_ps(dst.as_mut_ptr(), quant_fp4_vec_avx512(v0, inv_v, sc_v));
        _mm512_storeu_ps(
            dst.as_mut_ptr().add(16),
            quant_fp4_vec_avx512(v1, inv_v, sc_v),
        );
    }
}

fn quantize_e8m0_block_scalar(src: &[f32], dst: &mut [f32], is_fp16: bool) {
    let mut max_abs = 0.0_f32;
    for &x in src {
        if x.is_finite() {
            max_abs = max_abs.max(x.abs());
        }
    }
    if is_fp16 {
        let (scale, inv_scale) = e8m0_scale_pair(max_abs, 1.0_f32, 126.0_f32);
        for (o, &x) in dst.iter_mut().zip(src.iter()) {
            *o = if x.is_nan() {
                x
            } else {
                let q = f32_roundtrip_fp16_scalar((x * inv_scale).clamp(-65504.0_f32, 65504.0_f32));
                (q * scale).clamp(-f32::MAX, f32::MAX)
            };
        }
    } else {
        let (scale, inv_scale) = e8m0_scale_pair(max_abs, 6.0_f32, 127.0_f32);
        for (o, &x) in dst.iter_mut().zip(src.iter()) {
            *o = if x.is_nan() {
                x
            } else {
                let scaled = x * inv_scale;
                let sgn = if scaled < 0.0_f32 { -1.0_f32 } else { 1.0_f32 };
                (sgn * snap_fp4_mag_scalar(scaled.abs().min(6.0_f32)) * scale)
                    .clamp(-f32::MAX, f32::MAX)
            };
        }
    }
}

pub fn quantize_e8m0_f32(input: &[f32], output: &mut [f32], block_size: usize, is_fp16: bool) {
    assert_eq!(input.len(), output.len());
    assert!(block_size > 0);
    if input.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = block_size == 32
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("fma");

    let run_block = |src: &[f32], dst: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if use_avx512 && src.len() == 32 {
            return unsafe { quantize_e8m0_block32_avx512(src, dst, is_fp16) };
        }
        quantize_e8m0_block_scalar(src, dst, is_fp16);
    };

    if input.len() >= PAR_ELEM_THRESHOLD {
        let task_elems = (PAR_CHUNK_ELEMS / block_size).max(1) * block_size;
        input
            .par_chunks(task_elems)
            .zip(output.par_chunks_mut(task_elems))
            .for_each(|(i_c, o_c)| {
                for (src, dst) in i_c.chunks(block_size).zip(o_c.chunks_mut(block_size)) {
                    run_block(src, dst);
                }
            });
    } else {
        for (src, dst) in input.chunks(block_size).zip(output.chunks_mut(block_size)) {
            run_block(src, dst);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn quantize_fp4_2d_tile32_avx512(
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    cols: usize,
    r0: usize,
    c0: usize,
) {
    use std::arch::x86_64::*;
    let r_end = (r0 + 32).min(rows);
    let inf_v = _mm512_set1_ps(f32::INFINITY);
    let mut max_v = _mm512_setzero_ps();
    for r in r0..r_end {
        let rp = input.as_ptr().add(r * cols + c0);
        let a0 = _mm512_abs_ps(_mm512_loadu_ps(rp));
        let a1 = _mm512_abs_ps(_mm512_loadu_ps(rp.add(16)));
        let f0 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(a0, inf_v, _CMP_LT_OQ), a0);
        let f1 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(a1, inf_v, _CMP_LT_OQ), a1);
        max_v = _mm512_max_ps(max_v, _mm512_max_ps(f0, f1));
    }
    let (scale, inv_scale) = e8m0_scale_pair(_mm512_reduce_max_ps(max_v), 6.0_f32, 127.0_f32);
    let (inv_v, sc_v) = (_mm512_set1_ps(inv_scale), _mm512_set1_ps(scale));
    for r in r0..r_end {
        let in_p = input.as_ptr().add(r * cols + c0);
        let out_p = output.as_mut_ptr().add(r * cols + c0);
        _mm512_storeu_ps(
            out_p,
            quant_fp4_vec_avx512(_mm512_loadu_ps(in_p), inv_v, sc_v),
        );
        _mm512_storeu_ps(
            out_p.add(16),
            quant_fp4_vec_avx512(_mm512_loadu_ps(in_p.add(16)), inv_v, sc_v),
        );
    }
}

fn quantize_fp4_2d_tile_scalar(
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    cols: usize,
    r0: usize,
    c0: usize,
    block_size: usize,
) {
    let r_end = (r0 + block_size).min(rows);
    let c_end = (c0 + block_size).min(cols);
    let mut max_abs = 0.0_f32;
    for r in r0..r_end {
        let rb = r * cols;
        for c in c0..c_end {
            let v = input[rb + c];
            if v.is_finite() {
                max_abs = max_abs.max(v.abs());
            }
        }
    }
    let (scale, inv_scale) = e8m0_scale_pair(max_abs, 6.0_f32, 127.0_f32);
    for r in r0..r_end {
        let rb = r * cols;
        for c in c0..c_end {
            let x = input[rb + c];
            output[rb + c] = if x.is_nan() {
                x
            } else {
                let scaled = x * inv_scale;
                let sgn = if scaled < 0.0_f32 { -1.0_f32 } else { 1.0_f32 };
                (sgn * snap_fp4_mag_scalar(scaled.abs().min(6.0_f32)) * scale)
                    .clamp(-f32::MAX, f32::MAX)
            };
        }
    }
}

pub fn quantize_fp4_2d_f32(
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    cols: usize,
    block_size: usize,
) {
    let expected = rows.checked_mul(cols).expect("rows * cols overflow");
    assert_eq!(input.len(), expected);
    assert_eq!(output.len(), expected);
    assert!(block_size > 0);
    if expected == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = block_size == 32
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("fma");

    let strip_elems = block_size * cols;
    let process_strip = |tr: usize, out_strip: &mut [f32]| {
        let r0 = tr * block_size;
        let strip_rows = (rows - r0).min(block_size);
        let in_strip = &input[r0 * cols..(r0 + strip_rows) * cols];
        let mut c0 = 0usize;
        while c0 < cols {
            #[cfg(target_arch = "x86_64")]
            if use_avx512 && c0 + 32 <= cols {
                unsafe {
                    quantize_fp4_2d_tile32_avx512(in_strip, out_strip, strip_rows, cols, 0, c0);
                }
                c0 += 32;
                continue;
            }
            quantize_fp4_2d_tile_scalar(in_strip, out_strip, strip_rows, cols, 0, c0, block_size);
            c0 += block_size;
        }
    };

    if expected >= PAR_ELEM_THRESHOLD && rows > block_size {
        output
            .par_chunks_mut(strip_elems)
            .enumerate()
            .for_each(|(tr, s)| process_strip(tr, s));
    } else {
        for (tr, s) in output.chunks_mut(strip_elems).enumerate() {
            process_strip(tr, s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantize_fp4_2d_transposition_invariance() {
        let (rows, cols) = (37usize, 69usize);
        let (mut w, mut wt) = (vec![0.0_f32; rows * cols], vec![0.0_f32; cols * rows]);
        for r in 0..rows {
            for c in 0..cols {
                let v = ((r * 13 + c * 7) as f32 % 11.0 - 5.0) * 0.37;
                w[r * cols + c] = v;
                wt[c * rows + r] = v;
            }
        }
        let (mut qw, mut qwt) = (vec![0.0_f32; rows * cols], vec![0.0_f32; cols * rows]);
        quantize_fp4_2d_f32(&w, &mut qw, rows, cols, 32);
        quantize_fp4_2d_f32(&wt, &mut qwt, cols, rows, 32);
        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(qw[r * cols + c], qwt[c * rows + r]);
            }
        }
    }
}
