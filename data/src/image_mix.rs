use rayon::prelude::*;

use crate::error::{DataLoaderError, Result};

#[inline(always)]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline(always)]
fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = bits & 0x7F80_0000;
    if exp == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x0000_7FFF + lsb) >> 16) as u16
}

/// Single-pass Rayon CPU MixUp (`out[b] = lam * src[b] + (1 - lam) * src[B - 1 - b]`).
/// `dtype_code`: `0 = float32`, `1 = bfloat16`.
pub fn fused_mixup_cpu(
    src: &[u8],
    dst: &mut [u8],
    batch: usize,
    sample_elems: usize,
    lam: f32,
    dtype_code: u8,
) -> Result<()> {
    let elem_bytes = match dtype_code {
        0 => 4usize,
        1 => 2usize,
        other => {
            return Err(DataLoaderError::InvalidConfig(format!(
                "Unsupported CPU MixUp dtype code {other} (expected 0=f32, 1=bf16)"
            )));
        }
    };
    let sample_bytes = sample_elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| DataLoaderError::InvalidConfig("MixUp sample stride overflow".to_owned()))?;
    let expected = batch
        .checked_mul(sample_bytes)
        .ok_or_else(|| DataLoaderError::InvalidConfig("MixUp total byte overflow".to_owned()))?;
    if src.len() != expected || dst.len() != expected {
        return Err(DataLoaderError::InvalidConfig(format!(
            "MixUp buffer size mismatch: src={}, dst={}, expected={expected}",
            src.len(),
            dst.len()
        )));
    }
    if batch == 0 || sample_elems == 0 {
        return Ok(());
    }
    let req_align = if dtype_code == 0 {
        std::mem::align_of::<f32>()
    } else {
        std::mem::align_of::<u16>()
    };
    if src.as_ptr().align_offset(req_align) != 0 || dst.as_ptr().align_offset(req_align) != 0 {
        return Err(DataLoaderError::InvalidConfig(format!(
            "MixUp buffers must be {req_align}-byte aligned"
        )));
    }

    let one_minus = 1.0f32 - lam;
    if dtype_code == 0 {
        let src_f32: &[f32] =
            unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<f32>(), batch * sample_elems) };
        let dst_f32: &mut [f32] = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<f32>(), batch * sample_elems)
        };
        dst_f32
            .par_chunks_exact_mut(sample_elems)
            .enumerate()
            .for_each(|(b, out_slot)| {
                let pb = batch - 1 - b;
                let a = &src_f32[b * sample_elems..(b + 1) * sample_elems];
                let bb = &src_f32[pb * sample_elems..(pb + 1) * sample_elems];
                for i in 0..sample_elems {
                    out_slot[i] = a[i] * lam + bb[i] * one_minus;
                }
            });
    } else {
        let src_u16: &[u16] =
            unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u16>(), batch * sample_elems) };
        let dst_u16: &mut [u16] = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u16>(), batch * sample_elems)
        };
        dst_u16
            .par_chunks_exact_mut(sample_elems)
            .enumerate()
            .for_each(|(b, out_slot)| {
                let pb = batch - 1 - b;
                let a = &src_u16[b * sample_elems..(b + 1) * sample_elems];
                let bb = &src_u16[pb * sample_elems..(pb + 1) * sample_elems];
                for i in 0..sample_elems {
                    let v = bf16_bits_to_f32(a[i]) * lam + bf16_bits_to_f32(bb[i]) * one_minus;
                    out_slot[i] = f32_to_bf16_bits(v);
                }
            });
    }
    Ok(())
}

/// Single-pass Rayon CPU CutMix via contiguous row-span `memcpy` (supports `NHWC`/`channels_last` and `NCHW`).
#[allow(clippy::too_many_arguments)]
pub fn fused_cutmix_cpu(
    src: &[u8],
    dst: &mut [u8],
    batch: usize,
    channels: usize,
    height: usize,
    width: usize,
    y1: usize,
    y2: usize,
    x1: usize,
    x2: usize,
    is_nhwc: bool,
    elem_bytes: usize,
) -> Result<()> {
    let sample_bytes = channels
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .and_then(|v| v.checked_mul(elem_bytes))
        .ok_or_else(|| {
            DataLoaderError::InvalidConfig("CutMix sample stride overflow".to_owned())
        })?;
    let expected = batch
        .checked_mul(sample_bytes)
        .ok_or_else(|| DataLoaderError::InvalidConfig("CutMix total byte overflow".to_owned()))?;
    if src.len() != expected || dst.len() != expected {
        return Err(DataLoaderError::InvalidConfig(format!(
            "CutMix buffer size mismatch: src={}, dst={}, expected={expected}",
            src.len(),
            dst.len()
        )));
    }
    if y1 > y2 || y2 > height || x1 > x2 || x2 > width {
        return Err(DataLoaderError::InvalidConfig(format!(
            "Invalid CutMix box y=[{y1}..{y2}], x=[{x1}..{x2}] for image {height}x{width}"
        )));
    }
    if batch == 0 || sample_bytes == 0 {
        return Ok(());
    }

    dst.par_chunks_exact_mut(sample_bytes)
        .enumerate()
        .for_each(|(b, out_slot)| {
            let pb = batch - 1 - b;
            let a = &src[b * sample_bytes..(b + 1) * sample_bytes];
            let bb = &src[pb * sample_bytes..(pb + 1) * sample_bytes];
            out_slot.copy_from_slice(a);

            if is_nhwc {
                let row_bytes = width * channels * elem_bytes;
                let span_start = x1 * channels * elem_bytes;
                let span_end = x2 * channels * elem_bytes;
                for y in y1..y2 {
                    let row_off = y * row_bytes;
                    out_slot[row_off + span_start..row_off + span_end]
                        .copy_from_slice(&bb[row_off + span_start..row_off + span_end]);
                }
            } else {
                let plane_bytes = height * width * elem_bytes;
                let row_bytes = width * elem_bytes;
                let span_start = x1 * elem_bytes;
                let span_end = x2 * elem_bytes;
                for c in 0..channels {
                    let c_off = c * plane_bytes;
                    for y in y1..y2 {
                        let off = c_off + y * row_bytes;
                        out_slot[off + span_start..off + span_end]
                            .copy_from_slice(&bb[off + span_start..off + span_end]);
                    }
                }
            }
        });
    Ok(())
}
