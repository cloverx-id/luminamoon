use rayon::prelude::*;

use crate::error::{DataLoaderError, Result};

/// Fast IEEE-754 round-to-nearest-even `f32` -> `bf16` bit conversion (zero NaN quiet-bit loss).
#[inline(always)]
fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = bits & 0x7F80_0000;
    if exp == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x0000_7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Single-pass Rayon CPU image preprocessing from contiguous NHWC `uint8` `[B, H, W, 3]`:
/// - `out_mode`: `0` = NHWC / PyTorch `channels_last`, `1` = NCHW, `2` = patchify `[B, N, P*P*3]`
/// - `out_dtype`: `0` = `float32` (`4` B/elem), `1` = `bfloat16` (`2` B/elem)
#[allow(clippy::too_many_arguments)]
pub fn fused_image_preprocess_u8_cpu(
    src: &[u8],
    dst: &mut [u8],
    flip_mask: Option<&[u8]>,
    batch: usize,
    height: usize,
    width: usize,
    scales: [f32; 3],
    biases: [f32; 3],
    out_mode: u8,
    patch_size: usize,
    out_dtype: u8,
) -> Result<()> {
    let hw = height
        .checked_mul(width)
        .ok_or_else(|| DataLoaderError::InvalidConfig("Image H*W overflow".to_owned()))?;
    let sample_elems = hw
        .checked_mul(3)
        .ok_or_else(|| DataLoaderError::InvalidConfig("Image H*W*3 overflow".to_owned()))?;
    let total_elems = batch
        .checked_mul(sample_elems)
        .ok_or_else(|| DataLoaderError::InvalidConfig("Batch element overflow".to_owned()))?;
    if src.len() != total_elems {
        return Err(DataLoaderError::InvalidConfig(format!(
            "src length mismatch: got {}, expected {total_elems}",
            src.len()
        )));
    }
    let elem_bytes = match out_dtype {
        0 => 4usize,
        1 => 2usize,
        other => {
            return Err(DataLoaderError::InvalidConfig(format!(
                "Unsupported CPU preprocess out_dtype code {other} (expected 0=f32, 1=bf16)"
            )));
        }
    };
    let expected_dst = total_elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| DataLoaderError::InvalidConfig("dst byte overflow".to_owned()))?;
    if dst.len() != expected_dst {
        return Err(DataLoaderError::InvalidConfig(format!(
            "dst byte length mismatch: got {}, expected {expected_dst}",
            dst.len()
        )));
    }
    if let Some(fm) = flip_mask
        && fm.len() != batch
    {
        return Err(DataLoaderError::InvalidConfig(format!(
            "flip_mask length mismatch: got {}, expected {batch}",
            fm.len()
        )));
    }
    if out_mode > 2 {
        return Err(DataLoaderError::InvalidConfig(format!(
            "Unsupported out_mode {out_mode} (expected 0=nhwc, 1=nchw, 2=patch)"
        )));
    }
    if out_mode == 2
        && (patch_size == 0
            || !height.is_multiple_of(patch_size)
            || !width.is_multiple_of(patch_size))
    {
        return Err(DataLoaderError::InvalidConfig(format!(
            "patch_size={patch_size} must divide H={height} and W={width}"
        )));
    }
    if batch == 0 || hw == 0 {
        return Ok(());
    }
    let req_align = if out_dtype == 0 {
        std::mem::align_of::<f32>()
    } else {
        std::mem::align_of::<u16>()
    };
    if dst.as_ptr().align_offset(req_align) != 0 {
        return Err(DataLoaderError::InvalidConfig(format!(
            "Preprocess destination buffer must be {req_align}-byte aligned"
        )));
    }

    // Build 256-entry per-channel LUT so every pixel becomes 3 table lookups (no float math in inner loop).
    let mut lut_f32 = [[0.0f32; 256]; 3];
    let mut lut_bf16 = [[0u16; 256]; 3];
    for c in 0..3 {
        for v in 0..256 {
            let f = (v as f32) * scales[c] + biases[c];
            lut_f32[c][v] = f;
            lut_bf16[c][v] = f32_to_bf16_bits(f);
        }
    }

    let sample_dst_bytes = sample_elems * elem_bytes;
    dst.par_chunks_exact_mut(sample_dst_bytes)
        .enumerate()
        .for_each(|(b, out_slot)| {
            let src_img = &src[b * sample_elems..(b + 1) * sample_elems];
            let do_flip = flip_mask.is_some_and(|fm| fm[b] != 0);

            if out_dtype == 0 {
                match out_mode {
                    0 => write_nhwc_f32(src_img, out_slot, height, width, do_flip, &lut_f32),
                    1 => write_nchw_f32(src_img, out_slot, height, width, do_flip, &lut_f32),
                    _ => write_patch_f32(
                        src_img, out_slot, height, width, patch_size, do_flip, &lut_f32,
                    ),
                }
            } else {
                match out_mode {
                    0 => write_nhwc_bf16(src_img, out_slot, height, width, do_flip, &lut_bf16),
                    1 => write_nchw_bf16(src_img, out_slot, height, width, do_flip, &lut_bf16),
                    _ => write_patch_bf16(
                        src_img, out_slot, height, width, patch_size, do_flip, &lut_bf16,
                    ),
                }
            }
        });

    Ok(())
}

#[inline]
fn write_nhwc_f32(
    src: &[u8],
    dst: &mut [u8],
    h: usize,
    w: usize,
    flip: bool,
    lut: &[[f32; 256]; 3],
) {
    let dst_f32: &mut [f32] =
        unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<f32>(), h * w * 3) };
    let l0 = &lut[0];
    let l1 = &lut[1];
    let l2 = &lut[2];
    let row_elems = w * 3;
    for y in 0..h {
        let srow = &src[y * row_elems..(y + 1) * row_elems];
        let drow = &mut dst_f32[y * row_elems..(y + 1) * row_elems];
        if !flip {
            for x in 0..w {
                let i = x * 3;
                drow[i] = l0[srow[i] as usize];
                drow[i + 1] = l1[srow[i + 1] as usize];
                drow[i + 2] = l2[srow[i + 2] as usize];
            }
        } else {
            for x in 0..w {
                let sx = (w - 1 - x) * 3;
                let dx = x * 3;
                drow[dx] = l0[srow[sx] as usize];
                drow[dx + 1] = l1[srow[sx + 1] as usize];
                drow[dx + 2] = l2[srow[sx + 2] as usize];
            }
        }
    }
}

#[inline]
fn write_nchw_f32(
    src: &[u8],
    dst: &mut [u8],
    h: usize,
    w: usize,
    flip: bool,
    lut: &[[f32; 256]; 3],
) {
    let hw_bytes = h * w * 4;
    let (ch0, rest) = dst.split_at_mut(hw_bytes);
    let (ch1, ch2) = rest.split_at_mut(hw_bytes);
    let row_src = w * 3;
    for y in 0..h {
        let srow = &src[y * row_src..(y + 1) * row_src];
        let base_pix = y * w;
        for x in 0..w {
            let sx = if flip { w - 1 - x } else { x } * 3;
            let dx = (base_pix + x) * 4;
            ch0[dx..dx + 4].copy_from_slice(&lut[0][srow[sx] as usize].to_ne_bytes());
            ch1[dx..dx + 4].copy_from_slice(&lut[1][srow[sx + 1] as usize].to_ne_bytes());
            ch2[dx..dx + 4].copy_from_slice(&lut[2][srow[sx + 2] as usize].to_ne_bytes());
        }
    }
}

#[inline]
fn write_patch_f32(
    src: &[u8],
    dst: &mut [u8],
    h: usize,
    w: usize,
    p: usize,
    flip: bool,
    lut: &[[f32; 256]; 3],
) {
    let gw = w / p;
    let patch_bytes = p * p * 12;
    let row_src = w * 3;
    for y in 0..h {
        let srow = &src[y * row_src..(y + 1) * row_src];
        let py = y / p;
        let ly = y - py * p;
        for x in 0..w {
            let sx = if flip { w - 1 - x } else { x } * 3;
            let px = x / p;
            let lx = x - px * p;
            let dx = (py * gw + px) * patch_bytes + (ly * p + lx) * 12;
            dst[dx..dx + 4].copy_from_slice(&lut[0][srow[sx] as usize].to_ne_bytes());
            dst[dx + 4..dx + 8].copy_from_slice(&lut[1][srow[sx + 1] as usize].to_ne_bytes());
            dst[dx + 8..dx + 12].copy_from_slice(&lut[2][srow[sx + 2] as usize].to_ne_bytes());
        }
    }
}

#[inline]
fn write_nhwc_bf16(
    src: &[u8],
    dst: &mut [u8],
    h: usize,
    w: usize,
    flip: bool,
    lut: &[[u16; 256]; 3],
) {
    let dst_u16: &mut [u16] =
        unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u16>(), h * w * 3) };
    let l0 = &lut[0];
    let l1 = &lut[1];
    let l2 = &lut[2];
    let row_elems = w * 3;
    for y in 0..h {
        let srow = &src[y * row_elems..(y + 1) * row_elems];
        let drow = &mut dst_u16[y * row_elems..(y + 1) * row_elems];
        if !flip {
            for x in 0..w {
                let i = x * 3;
                drow[i] = l0[srow[i] as usize];
                drow[i + 1] = l1[srow[i + 1] as usize];
                drow[i + 2] = l2[srow[i + 2] as usize];
            }
        } else {
            for x in 0..w {
                let sx = (w - 1 - x) * 3;
                let dx = x * 3;
                drow[dx] = l0[srow[sx] as usize];
                drow[dx + 1] = l1[srow[sx + 1] as usize];
                drow[dx + 2] = l2[srow[sx + 2] as usize];
            }
        }
    }
}

#[inline]
fn write_nchw_bf16(
    src: &[u8],
    dst: &mut [u8],
    h: usize,
    w: usize,
    flip: bool,
    lut: &[[u16; 256]; 3],
) {
    let hw_bytes = h * w * 2;
    let (ch0, rest) = dst.split_at_mut(hw_bytes);
    let (ch1, ch2) = rest.split_at_mut(hw_bytes);
    let row_src = w * 3;
    for y in 0..h {
        let srow = &src[y * row_src..(y + 1) * row_src];
        let base_pix = y * w;
        for x in 0..w {
            let sx = if flip { w - 1 - x } else { x } * 3;
            let dx = (base_pix + x) * 2;
            ch0[dx..dx + 2].copy_from_slice(&lut[0][srow[sx] as usize].to_ne_bytes());
            ch1[dx..dx + 2].copy_from_slice(&lut[1][srow[sx + 1] as usize].to_ne_bytes());
            ch2[dx..dx + 2].copy_from_slice(&lut[2][srow[sx + 2] as usize].to_ne_bytes());
        }
    }
}

#[inline]
fn write_patch_bf16(
    src: &[u8],
    dst: &mut [u8],
    h: usize,
    w: usize,
    p: usize,
    flip: bool,
    lut: &[[u16; 256]; 3],
) {
    let gw = w / p;
    let patch_bytes = p * p * 6;
    let row_src = w * 3;
    for y in 0..h {
        let srow = &src[y * row_src..(y + 1) * row_src];
        let py = y / p;
        let ly = y - py * p;
        for x in 0..w {
            let sx = if flip { w - 1 - x } else { x } * 3;
            let px = x / p;
            let lx = x - px * p;
            let dx = (py * gw + px) * patch_bytes + (ly * p + lx) * 6;
            dst[dx..dx + 2].copy_from_slice(&lut[0][srow[sx] as usize].to_ne_bytes());
            dst[dx + 2..dx + 4].copy_from_slice(&lut[1][srow[sx + 1] as usize].to_ne_bytes());
            dst[dx + 4..dx + 6].copy_from_slice(&lut[2][srow[sx + 2] as usize].to_ne_bytes());
        }
    }
}
