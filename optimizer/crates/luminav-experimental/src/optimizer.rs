//! Experimental low-bit optimizer state codecs (FP4 E2M1, FP8 E4M3, and `fp8_packed16` with E8M0 scaling).

/// The 8 non-negative magnitudes of OCP FP4 E2M1.
pub const FP4_E2M1_POS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Decode a single 4-bit signed FP4 E2M1 code (bit 3 = sign, bits 0..2 = magnitude index).
#[inline]
pub fn fp4_e2m1_decode(code: u8) -> f32 {
    let mag = FP4_E2M1_POS[(code & 0x07) as usize];
    if (code & 0x08) != 0 { -mag } else { mag }
}

/// Encode a single 16-element block with shared E8M0 power-of-two exponent into 8 packed bytes.
pub fn quantize_fp4_e2m1_block16(block: &[f32; 16]) -> ([u8; 8], i8) {
    let mut max_abs = 0.0_f32;
    for &v in block {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return ([0u8; 8], 0i8);
    }

    let exp = (max_abs / 6.0_f32).log2().ceil().clamp(-126.0, 127.0) as i8;
    let scale = 2.0_f32.powi(exp as i32);
    let inv_scale = 1.0_f32 / scale;

    let mut packed = [0u8; 8];
    for i in 0..8 {
        let lo = encode_scalar_fp4(block[2 * i] * inv_scale);
        let hi = encode_scalar_fp4(block[2 * i + 1] * inv_scale);
        packed[i] = (lo & 0x0F) | ((hi & 0x0F) << 4);
    }
    (packed, exp)
}

/// Decode 8 packed FP4 E2M1 bytes + E8M0 exponent back to 16 `f32` values.
pub fn dequantize_fp4_e2m1_block16(packed: &[u8; 8], exp: i8) -> [f32; 16] {
    let scale = 2.0_f32.powi(exp as i32);
    let mut out = [0.0_f32; 16];
    for i in 0..8 {
        let byte = packed[i];
        out[2 * i] = fp4_e2m1_decode(byte & 0x0F) * scale;
        out[2 * i + 1] = fp4_e2m1_decode((byte >> 4) & 0x0F) * scale;
    }
    out
}

#[inline]
fn encode_scalar_fp4(val: f32) -> u8 {
    let sign_bit = if val < 0.0 { 0x08u8 } else { 0u8 };
    let mag = val.abs().min(6.0);
    let mut best_idx = 0u8;
    let mut best_err = f32::MAX;
    for (idx, &level) in FP4_E2M1_POS.iter().enumerate() {
        let err = (mag - level).abs();
        if err < best_err {
            best_err = err;
            best_idx = idx as u8;
        }
    }
    sign_bit | best_idx
}

/// Bit-exact OCP FP8 E4M3 (bias=7, no inf, 0x7f/0xff = NaN) -> f32 decoder without LUTs.
#[inline]
pub fn fp8_e4m3_to_f32(code: u8) -> f32 {
    let sign = ((code & 0x80) as u32) << 24;
    let exp = ((code >> 3) & 0x0F) as u32;
    let mant = (code & 0x07) as u32;
    if exp == 0 {
        // Exact signed zero or subnormal: (-1)^s * mant * 2^-9
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * (1.0_f32 / 512.0_f32);
        return if sign != 0 { -val } else { val };
    }
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    f32::from_bits(sign | ((exp + 120) << 23) | (mant << 20))
}

/// Encode finite `f32` into nearest OCP FP8 E4M3 byte (saturates at +/- 448.0).
#[inline]
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    if !val.is_finite() {
        return if val.is_nan() {
            0x7F
        } else if val.is_sign_negative() {
            0xFE
        } else {
            0x7E
        };
    }
    let sign_bit = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let mag = val.abs().min(448.0_f32);
    if mag < (1.0_f32 / 1024.0_f32) {
        return sign_bit;
    }
    // Subnormal range: [2^-9, 2^-6) = [1/512, 8/512)
    if mag < (1.0_f32 / 64.0_f32) {
        let q = (mag * 512.0_f32).round() as u32;
        if q >= 8 {
            return sign_bit | (1u8 << 3);
        }
        return sign_bit | (q as u8);
    }
    let bits = mag.to_bits();
    let f32_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mut e = f32_exp + 7;
    let rem = bits & 0x007F_FFFF;
    // Round-to-nearest on top 3 mantissa bits (bits 22..20)
    let mut m = (rem + (1 << 19)) >> 20;
    if m >= 8 {
        m = 0;
        e += 1;
    }
    if e >= 15 {
        // Max finite E4M3 is e=15, m=6 (448.0); m=7 is reserved for NaN.
        let m_clamped = if e > 15 { 6 } else { m.min(6) };
        return sign_bit | (15u8 << 3) | (m_clamped as u8);
    }
    sign_bit | ((e as u8) << 3) | (m as u8)
}

/// Slice-pack two 8-bit FP8 E4M3 lanes `(m_code, s_code)` into one 16-bit word (`2 x 8-bit`).
#[inline]
pub fn pack_2x_fp8_in_u16(m_code: u8, s_code: u8) -> u16 {
    (m_code as u16) | ((s_code as u16) << 8)
}

/// Unpack one 16-bit word into two 8-bit FP8 E4M3 lanes `(m_code, s_code)`.
#[inline]
pub fn unpack_2x_fp8_from_u16(word: u16) -> (u8, u8) {
    ((word & 0xFF) as u8, ((word >> 8) & 0xFF) as u8)
}

/// Quantize 16 `(m, s)` state pairs into a single `[u16; 16]` 16-bit slice-packed buffer + E8M0 scales.
pub fn quantize_fp8_packed16_block16(
    m_block: &[f32; 16],
    s_block: &[f32; 16],
) -> ([u16; 16], i8, i8) {
    let exp_m = compute_e8m0_exp(m_block, 448.0_f32);
    let exp_s = compute_e8m0_exp(s_block, 448.0_f32);
    let inv_m = 2.0_f32.powi(-(exp_m as i32));
    let inv_s = 2.0_f32.powi(-(exp_s as i32));

    let mut out = [0u16; 16];
    for i in 0..16 {
        let mc = f32_to_fp8_e4m3(m_block[i] * inv_m);
        let sc = f32_to_fp8_e4m3(s_block[i].max(0.0) * inv_s);
        out[i] = pack_2x_fp8_in_u16(mc, sc);
    }
    (out, exp_m, exp_s)
}

/// Decode a `[u16; 16]` 16-bit slice-packed buffer + E8M0 scales back to `([f32; 16], [f32; 16])`.
pub fn dequantize_fp8_packed16_block16(
    packed: &[u16; 16],
    exp_m: i8,
    exp_s: i8,
) -> ([f32; 16], [f32; 16]) {
    let scale_m = 2.0_f32.powi(exp_m as i32);
    let scale_s = 2.0_f32.powi(exp_s as i32);
    let mut m_out = [0.0_f32; 16];
    let mut s_out = [0.0_f32; 16];
    for i in 0..16 {
        let (mc, sc) = unpack_2x_fp8_from_u16(packed[i]);
        m_out[i] = fp8_e4m3_to_f32(mc) * scale_m;
        s_out[i] = (fp8_e4m3_to_f32(sc) * scale_s).max(0.0);
    }
    (m_out, s_out)
}

#[inline]
fn compute_e8m0_exp(block: &[f32; 16], max_grid: f32) -> i8 {
    let mut max_abs = 0.0_f32;
    for &v in block {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return 0;
    }
    (max_abs / max_grid).log2().ceil().clamp(-126.0, 127.0) as i8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp4_block16_roundtrip_preserves_exact_grid_values() {
        let exact: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0,
        ];
        let (packed, exp) = quantize_fp4_e2m1_block16(&exact);
        let decoded = dequantize_fp4_e2m1_block16(&packed, exp);
        assert_eq!(exp, 0);
        for (a, b) in exact.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 1e-6, "mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn fp8_e4m3_codec_is_exact_across_all_256_codes_and_u16_packing() {
        for code in 0u8..=255 {
            let val = fp8_e4m3_to_f32(code);
            if code == 0x7F || code == 0xFF {
                assert!(val.is_nan());
                continue;
            }
            let re = f32_to_fp8_e4m3(val);
            assert_eq!(
                fp8_e4m3_to_f32(re).to_bits(),
                val.to_bits(),
                "roundtrip failed for 0x{code:02x}"
            );
        }

        let m: [f32; 16] = [
            -1e-6, 2.5e-6, -4e-6, 0.0, 1.25e-5, -3.5e-5, 6e-5, -8e-5, 1e-4, -2e-4, 3e-4, -4e-4,
            5e-4, -6e-4, 7e-4, -8e-4,
        ];
        let s: [f32; 16] = [
            1e-5, 2e-5, 3e-5, 4e-5, 5e-5, 6e-5, 7e-5, 8e-5, 9e-5, 1e-4, 2e-4, 3e-4, 4e-4, 5e-4,
            6e-4, 7e-4,
        ];
        let (packed, em, es) = quantize_fp8_packed16_block16(&m, &s);
        let (mr, sr) = dequantize_fp8_packed16_block16(&packed, em, es);
        for i in 0..16 {
            let err_m = (m[i] - mr[i]).abs() / (m[i].abs().max(1e-7));
            let err_s = (s[i] - sr[i]).abs() / (s[i].abs().max(1e-7));
            assert!(err_m < 0.12, "m[{i}] rel err too high: {err_m}");
            assert!(err_s < 0.12, "s[{i}] rel err too high: {err_s}");
        }
    }
}
