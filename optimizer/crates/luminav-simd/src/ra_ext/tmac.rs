use rayon::prelude::*;

const TMAC_LEVELS: [f32; 4] = [-1.5_f32, -0.5_f32, 0.5_f32, 1.5_f32];

#[inline]
fn build_activation_luts(x_row: &[f32], num_pairs: usize) -> Vec<[f32; 16]> {
    let mut luts = vec![[0.0_f32; 16]; num_pairs];
    for (p_idx, lut) in luts.iter_mut().enumerate() {
        let a0 = x_row.get(2 * p_idx).copied().unwrap_or(0.0_f32);
        let a1 = x_row.get(2 * p_idx + 1).copied().unwrap_or(0.0_f32);
        for (code, slot) in lut.iter_mut().enumerate() {
            *slot = a0 * TMAC_LEVELS[code & 0x03] + a1 * TMAC_LEVELS[(code >> 2) & 0x03];
        }
    }
    luts
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn tmac_row_block16_avx512(
    luts: &[[f32; 16]],
    packed_weights: &[u8],
    row_scales: &[f32],
    bias: Option<&[f32]>,
    out_block: &mut [f32],
    row_start: usize,
    packed_cols: usize,
) {
    use std::arch::x86_64::*;
    let mut acc = _mm512_setzero_ps();
    let base_ptr = packed_weights.as_ptr().add(row_start * packed_cols);

    // Each 16-entry f32 LUT fits in one ZMM register; _mm512_permutexvar_ps gathers 16 rows at once.
    for byte_idx in 0..packed_cols {
        let mut lo_idx = [0i32; 16];
        let mut hi_idx = [0i32; 16];
        for r in 0..16 {
            let b = *base_ptr.add(r * packed_cols + byte_idx);
            lo_idx[r] = (b & 0x0F) as i32;
            hi_idx[r] = ((b >> 4) & 0x0F) as i32;
        }
        let lut_lo = _mm512_loadu_ps(luts[2 * byte_idx].as_ptr());
        let lut_hi = _mm512_loadu_ps(luts[2 * byte_idx + 1].as_ptr());
        let v_lo = _mm512_permutexvar_ps(_mm512_loadu_si512(lo_idx.as_ptr().cast()), lut_lo);
        let v_hi = _mm512_permutexvar_ps(_mm512_loadu_si512(hi_idx.as_ptr().cast()), lut_hi);
        acc = _mm512_add_ps(acc, _mm512_add_ps(v_lo, v_hi));
    }

    let scales = _mm512_loadu_ps(row_scales.as_ptr().add(row_start));
    let mut y = _mm512_mul_ps(acc, scales);
    if let Some(bi) = bias {
        y = _mm512_add_ps(y, _mm512_loadu_ps(bi.as_ptr().add(row_start)));
    }
    _mm512_storeu_ps(out_block.as_mut_ptr(), y);
}

fn tmac_row_scalar(luts: &[[f32; 16]], row_bytes: &[u8], scale: f32, bias_val: f32) -> f32 {
    let mut acc = 0.0_f32;
    for (byte_idx, &byte) in row_bytes.iter().enumerate() {
        acc += luts[2 * byte_idx][(byte & 0x0F) as usize];
        acc += luts[2 * byte_idx + 1][((byte >> 4) & 0x0F) as usize];
    }
    acc * scale + bias_val
}

#[allow(clippy::too_many_arguments)]
pub fn tmac_2bit_gemv_batch_f32(
    x: &[f32],
    packed_weights: &[u8],
    row_scales: &[f32],
    bias: Option<&[f32]>,
    output: &mut [f32],
    batch: usize,
    in_features: usize,
    out_features: usize,
) {
    let packed_cols = in_features.div_ceil(4);
    assert_eq!(x.len(), batch * in_features);
    assert_eq!(packed_weights.len(), out_features * packed_cols);
    assert_eq!(row_scales.len(), out_features);
    assert_eq!(output.len(), batch * out_features);
    if let Some(bi) = bias {
        assert_eq!(bi.len(), out_features);
    }
    if batch == 0 || out_features == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = false;

    let num_pairs = packed_cols * 2;
    let par_rows = out_features >= 128 && (out_features * packed_cols) >= 16_384;

    for b in 0..batch {
        let x_row = &x[b * in_features..(b + 1) * in_features];
        let y_row = &mut output[b * out_features..(b + 1) * out_features];
        let luts = build_activation_luts(x_row, num_pairs);

        let run_strip = |r0: usize, strip: &mut [f32]| {
            let mut off = 0usize;
            while off + 16 <= strip.len() {
                #[cfg(target_arch = "x86_64")]
                if use_avx512 {
                    unsafe {
                        tmac_row_block16_avx512(
                            &luts,
                            packed_weights,
                            row_scales,
                            bias,
                            &mut strip[off..off + 16],
                            r0 + off,
                            packed_cols,
                        );
                    }
                    off += 16;
                    continue;
                }
                for k in 0..16 {
                    let r = r0 + off + k;
                    let rb = &packed_weights[r * packed_cols..(r + 1) * packed_cols];
                    let bv = bias.map_or(0.0_f32, |bi| bi[r]);
                    strip[off + k] = tmac_row_scalar(&luts, rb, row_scales[r], bv);
                }
                off += 16;
            }
            for (k, slot) in strip.iter_mut().enumerate().skip(off) {
                let r = r0 + k;
                let rb = &packed_weights[r * packed_cols..(r + 1) * packed_cols];
                let bv = bias.map_or(0.0_f32, |bi| bi[r]);
                *slot = tmac_row_scalar(&luts, rb, row_scales[r], bv);
            }
        };

        if par_rows {
            let rows_per_task = 64usize;
            y_row
                .par_chunks_mut(rows_per_task)
                .enumerate()
                .for_each(|(ti, strip)| run_strip(ti * rows_per_task, strip));
        } else {
            run_strip(0, y_row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tmac_2bit_gemv_batch_avx512_matches_scalar() {
        let (batch, in_f, out_f) = (2usize, 37usize, 35usize);
        let packed_cols = in_f.div_ceil(4);
        let x: Vec<f32> = (0..batch * in_f)
            .map(|i| ((i as f32) - 20.0) * 0.13)
            .collect();
        let scales: Vec<f32> = (0..out_f).map(|r| 0.5 + (r as f32) * 0.03).collect();
        let bias: Vec<f32> = (0..out_f).map(|r| -0.2 + (r as f32) * 0.01).collect();
        let packed: Vec<u8> = (0..out_f * packed_cols)
            .map(|i| ((i * 73 + 19) & 0xFF) as u8)
            .collect();
        let mut out = vec![0.0_f32; batch * out_f];
        tmac_2bit_gemv_batch_f32(
            &x,
            &packed,
            &scales,
            Some(&bias),
            &mut out,
            batch,
            in_f,
            out_f,
        );
        for b in 0..batch {
            let luts = build_activation_luts(&x[b * in_f..(b + 1) * in_f], packed_cols * 2);
            for r in 0..out_f {
                let ref_v = tmac_row_scalar(
                    &luts,
                    &packed[r * packed_cols..(r + 1) * packed_cols],
                    scales[r],
                    bias[r],
                );
                assert!((out[b * out_f + r] - ref_v).abs() < 1e-4);
            }
        }
    }
}
