//! Experimental neural-network primitives (zero-sqrt Walsh-Hadamard transforms and 2-bit LUT GEMV).

/// Orthonormal 16-element Walsh-Hadamard transform (H_16) in place.
///
/// Uses four butterfly stages and exact IEEE-754 power-of-two scaling (0.25 = 2^-2)
/// with no square root. Satisfies H_16(H_16(x)) == x and ||H_16(x)||_2 == ||x||_2 up to float32 rounding.
#[inline]
pub fn h16_inplace(block: &mut [f32; 16]) {
    for i in (0..16).step_by(2) {
        let (a, b) = (block[i], block[i + 1]);
        block[i] = a + b;
        block[i + 1] = a - b;
    }
    for i in (0..16).step_by(4) {
        for j in 0..2 {
            let (a, b) = (block[i + j], block[i + j + 2]);
            block[i + j] = a + b;
            block[i + j + 2] = a - b;
        }
    }
    for i in (0..16).step_by(8) {
        for j in 0..4 {
            let (a, b) = (block[i + j], block[i + j + 4]);
            block[i + j] = a + b;
            block[i + j + 4] = a - b;
        }
    }
    for j in 0..8 {
        let (a, b) = (block[j], block[j + 8]);
        block[j] = (a + b) * 0.25;
        block[j + 8] = (a - b) * 0.25;
    }
}

/// Apply `h16_inplace` across every contiguous 16-element block in `data`.
pub fn h16_blocks_inplace(data: &mut [f32]) -> Result<(), &'static str> {
    let (chunks, remainder) = data.as_chunks_mut::<16>();
    if !remainder.is_empty() {
        return Err("h16_blocks_inplace requires slice length divisible by 16");
    }
    for arr in chunks {
        h16_inplace(arr);
    }
    Ok(())
}

/// 2-bit symmetric codebook levels: 0 -> -1.5, 1 -> -0.5, 2 -> +0.5, 3 -> +1.5.
pub const TMAC_2BIT_LEVELS: [f32; 4] = [-1.5, -0.5, 0.5, 1.5];

/// T-MAC 0-MUL 2-bit LUT GEMV (`y = W_2bit * x`).
///
/// `packed_rows` stores `out_features * ((in_features + 3) / 4)` bytes (4 2-bit codes per byte).
/// Precomputes 16-entry LUTs per pair of input elements so the inner matrix contraction loop
/// performs zero floating-point multiplications.
pub fn tmac_2bit_gemv(
    x: &[f32],
    packed_rows: &[u8],
    row_scales: &[f32],
    out_features: usize,
) -> Result<Vec<f32>, &'static str> {
    let in_features = x.len();
    let packed_cols = in_features.div_ceil(4);
    if row_scales.len() != out_features {
        return Err("row_scales length must match out_features");
    }
    if packed_rows.len() != out_features.saturating_mul(packed_cols) {
        return Err("packed_rows length mismatch");
    }

    let num_pairs = packed_cols * 2;
    let mut luts = vec![[0.0_f32; 16]; num_pairs];
    for (p_idx, lut) in luts.iter_mut().enumerate() {
        let a0 = x.get(2 * p_idx).copied().unwrap_or(0.0);
        let a1 = x.get(2 * p_idx + 1).copied().unwrap_or(0.0);
        for code in 0..16usize {
            let l0 = TMAC_2BIT_LEVELS[code & 0x03];
            let l1 = TMAC_2BIT_LEVELS[(code >> 2) & 0x03];
            lut[code] = a0 * l0 + a1 * l1;
        }
    }

    let mut out = vec![0.0_f32; out_features];
    for row in 0..out_features {
        let row_bytes = &packed_rows[row * packed_cols..(row + 1) * packed_cols];
        let mut acc = 0.0_f32;
        for (byte_idx, &byte) in row_bytes.iter().enumerate() {
            // Pure LUT lookups + additions (0 multiplications in the inner contraction).
            acc += luts[2 * byte_idx][(byte & 0x0F) as usize];
            acc += luts[2 * byte_idx + 1][((byte >> 4) & 0x0F) as usize];
        }
        out[row] = acc * row_scales[row];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h16_is_involution_and_preserves_l2_norm() {
        let orig: [f32; 16] = [
            1.5, -2.25, 0.75, 4.0, -0.5, 3.25, -1.75, 2.0, 0.25, -3.5, 1.0, -0.125, 2.5, -1.0, 0.5,
            -2.75,
        ];
        let mut x = orig;
        let norm_orig: f32 = orig.iter().map(|v| v * v).sum();

        h16_inplace(&mut x);
        let norm_rot: f32 = x.iter().map(|v| v * v).sum();
        assert!(
            (norm_orig - norm_rot).abs() < 1e-4,
            "Parseval mismatch: {norm_orig} vs {norm_rot}"
        );

        h16_inplace(&mut x);
        for (a, b) in orig.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1e-5, "Involution mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn tmac_2bit_gemv_matches_dense_reference_across_prime_dims() {
        let in_features = 13usize;
        let out_features = 7usize;
        let packed_cols = in_features.div_ceil(4);
        let x: Vec<f32> = (0..in_features)
            .map(|i| ((i as f32) - 6.0) * 0.35)
            .collect();
        let row_scales: Vec<f32> = (0..out_features).map(|r| 0.25 + (r as f32) * 0.1).collect();

        let mut packed = vec![0u8; out_features * packed_cols];
        let mut dense_ref = vec![0.0_f32; out_features];
        for r in 0..out_features {
            let mut sum = 0.0_f32;
            for c in 0..in_features {
                let code = ((r * 5 + c * 3) & 3) as u8;
                packed[r * packed_cols + (c / 4)] |= code << ((c % 4) * 2);
                sum += x[c] * TMAC_2BIT_LEVELS[code as usize];
            }
            dense_ref[r] = sum * row_scales[r];
        }

        let got = tmac_2bit_gemv(&x, &packed, &row_scales, out_features).unwrap();
        for (a, b) in got.iter().zip(dense_ref.iter()) {
            assert!((a - b).abs() < 1e-5, "T-MAC mismatch: {a} vs {b}");
        }
    }
}
