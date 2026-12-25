use std::cell::RefCell;

use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use rayon::prelude::*;

use crate::error::{DataLoaderError, Result};
use crate::image_codec::{choose_jpeg_scale, inspect_header, with_decoded_rgb};

/// Resize / crop policy executed in a single fused SIMD pass inside Rayon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ResizeMode {
    Resize,
    CenterCrop {
        resize_shorter: u32,
    },
    RandomResizedCrop {
        scale_min: f64,
        scale_max: f64,
        ratio_min: f64,
        ratio_max: f64,
        seed: u64,
    },
    Letterbox {
        pad_value: u8,
    },
}

/// Interpolation filter backed by `fast_image_resize` SIMD kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFilter {
    Nearest,
    Box,
    Bilinear,
    Bicubic,
    Lanczos3,
}

impl ImageFilter {
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "nearest" => Ok(Self::Nearest),
            "box" => Ok(Self::Box),
            "bilinear" | "linear" => Ok(Self::Bilinear),
            "bicubic" | "cubic" => Ok(Self::Bicubic),
            "lanczos" | "lanczos3" => Ok(Self::Lanczos3),
            other => Err(DataLoaderError::InvalidConfig(format!(
                "Unsupported interpolation filter '{other}'. Expected one of: nearest, box, bilinear, bicubic, lanczos3"
            ))),
        }
    }

    #[inline]
    fn to_resize_alg(self) -> ResizeAlg {
        match self {
            Self::Nearest => ResizeAlg::Nearest,
            Self::Box => ResizeAlg::Convolution(FilterType::Box),
            Self::Bilinear => ResizeAlg::Convolution(FilterType::Bilinear),
            Self::Bicubic => ResizeAlg::Convolution(FilterType::CatmullRom),
            Self::Lanczos3 => ResizeAlg::Convolution(FilterType::Lanczos3),
        }
    }
}

thread_local! {
    static TLS_RESIZER: RefCell<Resizer> = RefCell::new(Resizer::new());
}

#[derive(Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    fn new(seed: u64, index: u64) -> Self {
        let mut s = Self {
            state: seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15),
        };
        let _ = s.next_u64();
        s
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn uniform_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    #[inline]
    fn uniform_u32(&mut self, upper_inclusive: u32) -> u32 {
        if upper_inclusive == 0 {
            return 0;
        }
        (self.next_u64() % ((upper_inclusive as u64) + 1)) as u32
    }
}

pub fn compute_crop_box(
    src_w: u32,
    src_h: u32,
    out_w: u32,
    out_h: u32,
    mode: ResizeMode,
    sample_idx: usize,
) -> Option<(f64, f64, f64, f64)> {
    match mode {
        ResizeMode::Resize | ResizeMode::Letterbox { .. } => None,
        ResizeMode::CenterCrop { resize_shorter } => {
            if resize_shorter > 0 {
                let scale = (resize_shorter as f64) / (src_w.min(src_h) as f64);
                let crop_w = ((out_w as f64) / scale).min(src_w as f64).max(1.0);
                let crop_h = ((out_h as f64) / scale).min(src_h as f64).max(1.0);
                Some((
                    ((src_w as f64) - crop_w) * 0.5,
                    ((src_h as f64) - crop_h) * 0.5,
                    crop_w,
                    crop_h,
                ))
            } else {
                let target_aspect = (out_w as f64) / (out_h as f64);
                let src_aspect = (src_w as f64) / (src_h as f64);
                if src_aspect > target_aspect {
                    let crop_h = src_h as f64;
                    let crop_w = (crop_h * target_aspect).min(src_w as f64).max(1.0);
                    Some((((src_w as f64) - crop_w) * 0.5, 0.0, crop_w, crop_h))
                } else {
                    let crop_w = src_w as f64;
                    let crop_h = (crop_w / target_aspect).min(src_h as f64).max(1.0);
                    Some((0.0, ((src_h as f64) - crop_h) * 0.5, crop_w, crop_h))
                }
            }
        }
        ResizeMode::RandomResizedCrop {
            scale_min,
            scale_max,
            ratio_min,
            ratio_max,
            seed,
        } => {
            let mut rng = SplitMix64::new(seed, sample_idx as u64);
            let area = (src_w as f64) * (src_h as f64);
            let log_r_min = ratio_min.ln();
            let log_r_max = ratio_max.ln();
            for _ in 0..10 {
                let target_area = area * rng.uniform_f64(scale_min, scale_max);
                let aspect = rng.uniform_f64(log_r_min, log_r_max).exp();
                let w = (target_area * aspect).sqrt().round() as u32;
                let h = (target_area / aspect).sqrt().round() as u32;
                if w > 0 && h > 0 && w <= src_w && h <= src_h {
                    let left = rng.uniform_u32(src_w - w) as f64;
                    let top = rng.uniform_u32(src_h - h) as f64;
                    return Some((left, top, w as f64, h as f64));
                }
            }
            let in_ratio = (src_w as f64) / (src_h as f64);
            let (cw, ch) = if in_ratio < ratio_min {
                let ch = ((src_w as f64) / ratio_min).round().max(1.0) as u32;
                (src_w, ch.min(src_h))
            } else if in_ratio > ratio_max {
                let cw = ((src_h as f64) * ratio_max).round().max(1.0) as u32;
                (cw.min(src_w), src_h)
            } else {
                (src_w, src_h)
            };
            Some((
                ((src_w - cw) / 2) as f64,
                ((src_h - ch) / 2) as f64,
                cw as f64,
                ch as f64,
            ))
        }
    }
}

/// Resizes one RGB image into `dst_slice` (`out_h * out_w * 3` bytes) using thread-local SIMD `Resizer`.
#[allow(clippy::too_many_arguments)]
pub fn resize_rgb_with_crop_into(
    src_rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_slice: &mut [u8],
    out_w: u32,
    out_h: u32,
    mode: ResizeMode,
    crop: Option<(f64, f64, f64, f64)>,
    filter: ImageFilter,
) -> Result<()> {
    let expected_dst = (out_w as usize) * (out_h as usize) * 3;
    if dst_slice.len() != expected_dst {
        return Err(DataLoaderError::InvalidConfig(format!(
            "Destination slice size mismatch: got {}, expected {expected_dst}",
            dst_slice.len()
        )));
    }

    if let ResizeMode::Letterbox { pad_value } = mode {
        dst_slice.fill(pad_value);
        let scale = ((out_w as f64) / (src_w as f64)).min((out_h as f64) / (src_h as f64));
        let new_w = ((src_w as f64) * scale).round().clamp(1.0, out_w as f64) as u32;
        let new_h = ((src_h as f64) * scale).round().clamp(1.0, out_h as f64) as u32;

        let mut resized_buf = vec![0u8; (new_w as usize) * (new_h as usize) * 3];
        if new_w == src_w && new_h == src_h {
            resized_buf.copy_from_slice(src_rgb);
        } else {
            let src_img = ImageRef::new(src_w, src_h, src_rgb, PixelType::U8x3).map_err(|e| {
                DataLoaderError::InvalidConfig(format!("fast_image_resize src error: {e}"))
            })?;
            let mut dst_img = Image::from_slice_u8(new_w, new_h, &mut resized_buf, PixelType::U8x3)
                .map_err(|e| {
                    DataLoaderError::InvalidConfig(format!("fast_image_resize dst error: {e}"))
                })?;
            let opts = ResizeOptions::new().resize_alg(filter.to_resize_alg());
            TLS_RESIZER.with(|cell| {
                cell.borrow_mut()
                    .resize(&src_img, &mut dst_img, Some(&opts))
                    .map_err(|e| {
                        DataLoaderError::InvalidConfig(format!("fast_image_resize failed: {e}"))
                    })
            })?;
        }

        let pad_x = ((out_w - new_w) / 2) as usize;
        let pad_y = ((out_h - new_h) / 2) as usize;
        let dst_row = (out_w as usize) * 3;
        let src_row = (new_w as usize) * 3;
        for row in 0..(new_h as usize) {
            let dst_off = (pad_y + row) * dst_row + pad_x * 3;
            let src_off = row * src_row;
            dst_slice[dst_off..dst_off + src_row]
                .copy_from_slice(&resized_buf[src_off..src_off + src_row]);
        }
        return Ok(());
    }

    if crop.is_none() && src_w == out_w && src_h == out_h {
        dst_slice.copy_from_slice(src_rgb);
        return Ok(());
    }

    let src_img = ImageRef::new(src_w, src_h, src_rgb, PixelType::U8x3)
        .map_err(|e| DataLoaderError::InvalidConfig(format!("fast_image_resize src error: {e}")))?;
    let mut dst_img = Image::from_slice_u8(out_w, out_h, dst_slice, PixelType::U8x3)
        .map_err(|e| DataLoaderError::InvalidConfig(format!("fast_image_resize dst error: {e}")))?;
    let mut opts = ResizeOptions::new().resize_alg(filter.to_resize_alg());
    if let Some((left, top, cw, ch)) = crop {
        opts = opts.crop(left, top, cw, ch);
    }

    TLS_RESIZER.with(|cell| {
        cell.borrow_mut()
            .resize(&src_img, &mut dst_img, Some(&opts))
            .map_err(|e| DataLoaderError::InvalidConfig(format!("fast_image_resize failed: {e}")))
    })
}

#[allow(clippy::too_many_arguments)]
pub fn resize_rgb_into(
    src_rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_slice: &mut [u8],
    out_w: u32,
    out_h: u32,
    mode: ResizeMode,
    filter: ImageFilter,
    sample_idx: usize,
) -> Result<()> {
    let crop = compute_crop_box(src_w, src_h, out_w, out_h, mode, sample_idx);
    resize_rgb_with_crop_into(
        src_rgb, src_w, src_h, dst_slice, out_w, out_h, mode, crop, filter,
    )
}

/// Fused decode (with zero-alloc TLS buffer + single header parse + automatic JPEG IDCT downscale) + crop/resize.
#[allow(clippy::too_many_arguments)]
pub fn decode_and_resize_one(
    blob: &[u8],
    dst_slot: &mut [u8],
    out_w: u32,
    out_h: u32,
    mode: ResizeMode,
    filter: ImageFilter,
    max_pixels: usize,
    sample_idx: usize,
) -> Result<()> {
    let scale_fn = |ow: u32, oh: u32| {
        let crop = compute_crop_box(ow, oh, out_w, out_h, mode, sample_idx);
        let (cw, ch) = crop.map_or((ow as f64, oh as f64), |c| (c.2, c.3));
        choose_jpeg_scale(cw, ch, out_w, out_h)
    };

    with_decoded_rgb(
        blob,
        max_pixels,
        scale_fn,
        |orig_w, orig_h, dec_w, dec_h, rgb| {
            let orig_crop = compute_crop_box(orig_w, orig_h, out_w, out_h, mode, sample_idx);
            let crop = if let Some((l, t, cw, ch)) = orig_crop {
                if dec_w == orig_w && dec_h == orig_h {
                    Some((l, t, cw, ch))
                } else {
                    let sx = (dec_w as f64) / (orig_w as f64);
                    let sy = (dec_h as f64) / (orig_h as f64);
                    let sl = (l * sx).clamp(0.0, (dec_w.saturating_sub(1)) as f64);
                    let st = (t * sy).clamp(0.0, (dec_h.saturating_sub(1)) as f64);
                    let scw = (cw * sx).clamp(1.0, (dec_w as f64) - sl);
                    let sch = (ch * sy).clamp(1.0, (dec_h as f64) - st);
                    Some((sl, st, scw, sch))
                }
            } else {
                None
            };
            resize_rgb_with_crop_into(
                rgb, dec_w, dec_h, dst_slot, out_w, out_h, mode, crop, filter,
            )
        },
    )
}

/// Computes a 64-bit perceptual difference hash (`dHash`) from an RGB `u8` buffer.
pub fn compute_dhash_rgb(rgb: &[u8], w: u32, h: u32) -> Result<u64> {
    let mut small = [0u8; 9 * 8 * 3];
    let src_img = ImageRef::new(w, h, rgb, PixelType::U8x3)
        .map_err(|e| DataLoaderError::InvalidConfig(format!("dhash src error: {e}")))?;
    let mut dst_img = Image::from_slice_u8(9, 8, &mut small, PixelType::U8x3)
        .map_err(|e| DataLoaderError::InvalidConfig(format!("dhash dst error: {e}")))?;
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
    TLS_RESIZER.with(|cell| {
        cell.borrow_mut()
            .resize(&src_img, &mut dst_img, Some(&opts))
            .map_err(|e| DataLoaderError::InvalidConfig(format!("dhash resize failed: {e}")))
    })?;

    let mut luma = [0u32; 9 * 8];
    for (i, px) in small.as_chunks::<3>().0.iter().enumerate() {
        luma[i] = 77 * (px[0] as u32) + 150 * (px[1] as u32) + 29 * (px[2] as u32);
    }
    let mut hash: u64 = 0;
    let mut bit = 0u32;
    for row in 0..8 {
        let base = row * 9;
        for col in 0..8 {
            if luma[base + col] < luma[base + col + 1] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    Ok(hash)
}

#[inline]
pub fn dhash_hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Header-only quality filter over raw image blobs in parallel (zero pixel decoding).
pub fn filter_image_headers_batch(
    blobs: &[&[u8]],
    min_width: u32,
    min_height: u32,
    max_width: u32,
    max_height: u32,
    min_aspect: f64,
    max_aspect: f64,
) -> Vec<bool> {
    blobs
        .par_iter()
        .map(|b| {
            let info = inspect_header(b);
            if !info.valid || info.width < min_width || info.height < min_height {
                return false;
            }
            if (max_width > 0 && info.width > max_width)
                || (max_height > 0 && info.height > max_height)
            {
                return false;
            }
            let aspect = (info.width as f64) / (info.height as f64);
            if (min_aspect > 0.0 && aspect < min_aspect)
                || (max_aspect > 0.0 && aspect > max_aspect)
            {
                return false;
            }
            true
        })
        .collect()
}

/// Parallel `dHash` computation directly from raw JPEG/PNG blobs using 1/8 IDCT scaling when eligible.
pub fn dhash_blobs_batch(blobs: &[&[u8]], max_pixels: usize) -> Result<Vec<u64>> {
    blobs
        .par_iter()
        .map(|b| {
            with_decoded_rgb(
                b,
                max_pixels,
                |ow, oh| choose_jpeg_scale(ow as f64, oh as f64, 9, 8),
                |_ow, _oh, dw, dh, rgb| compute_dhash_rgb(rgb, dw, dh),
            )
        })
        .collect()
}
