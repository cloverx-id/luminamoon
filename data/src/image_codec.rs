use std::cell::RefCell;
use std::io::Cursor;

use image_webp::WebPDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::{JpegDecoder, JpegScale};
use zune_png::PngDecoder;

use crate::error::{DataLoaderError, Result};
pub use crate::image_header::{
    DEFAULT_MAX_IMAGE_DIM, DEFAULT_MAX_IMAGE_PIXELS, ImageFormat, ImageHeaderInfo, inspect_header,
};
use crate::image_header::{parse_bmp_header, validate_dims};

thread_local! {
    static TLS_DECODE_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static TLS_AUX_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Selects the coarsest JPEG IDCT downscale factor whose decoded region
/// still covers at least `min_w x min_h` pixels (e.g. `1/8` for dHash or `1/2..1/4` for large images).
#[inline]
pub fn choose_jpeg_scale(crop_w: f64, crop_h: f64, min_w: u32, min_h: u32) -> Option<JpegScale> {
    if min_w == 0 || min_h == 0 {
        return None;
    }
    let ratio = (crop_w / (min_w as f64)).min(crop_h / (min_h as f64));
    if ratio >= 8.0 {
        Some(JpegScale::Eighth)
    } else if ratio >= 4.0 {
        Some(JpegScale::Quarter)
    } else if ratio >= 2.0 {
        Some(JpegScale::Half)
    } else {
        None
    }
}

/// Decodes JPEG, PNG, WebP, or BMP bytes into a thread-local RGB buffer (zero per-image heap allocation)
/// with a single header parse and invokes `f(orig_w, orig_h, dec_w, dec_h, rgb_slice)`.
pub fn with_decoded_rgb<R>(
    bytes: &[u8],
    max_pixels: usize,
    scale_fn: impl FnOnce(u32, u32) -> Option<JpegScale>,
    f: impl FnOnce(u32, u32, u32, u32, &[u8]) -> Result<R>,
) -> Result<R> {
    match ImageFormat::detect(bytes) {
        ImageFormat::Jpeg => TLS_DECODE_BUF.with(|cell| {
            let mut buf = cell.borrow_mut();
            let (ow, oh, dw, dh, len) =
                decode_jpeg_into_buf(bytes, max_pixels, scale_fn, &mut buf)?;
            f(ow, oh, dw, dh, &buf[..len])
        }),
        ImageFormat::Png => TLS_DECODE_BUF.with(|cell| {
            let mut buf = cell.borrow_mut();
            let (w, h, len) = decode_png_into_buf(bytes, max_pixels, &mut buf)?;
            f(w, h, w, h, &buf[..len])
        }),
        ImageFormat::Webp => TLS_DECODE_BUF.with(|cell| {
            let mut buf = cell.borrow_mut();
            let (w, h, len) = decode_webp_into_buf(bytes, max_pixels, &mut buf)?;
            f(w, h, w, h, &buf[..len])
        }),
        ImageFormat::Bmp => TLS_DECODE_BUF.with(|cell| {
            let mut buf = cell.borrow_mut();
            let (w, h, len) = decode_bmp_into_buf(bytes, max_pixels, &mut buf)?;
            f(w, h, w, h, &buf[..len])
        }),
        ImageFormat::Unknown => Err(DataLoaderError::InvalidConfig(
            "Unsupported or corrupted image format (expected JPEG, PNG, WebP, or 24/32-bit BMP)"
                .to_owned(),
        )),
    }
}

/// Decodes JPEG, PNG, WebP, or BMP bytes into an owned contiguous 3-channel RGB `u8` buffer.
pub fn decode_rgb(bytes: &[u8], max_pixels: usize) -> Result<(u32, u32, Vec<u8>)> {
    with_decoded_rgb(
        bytes,
        max_pixels,
        |_, _| None,
        |_ow, _oh, w, h, slice| Ok((w, h, slice.to_vec())),
    )
}

fn decode_jpeg_into_buf(
    bytes: &[u8],
    max_pixels: usize,
    scale_fn: impl FnOnce(u32, u32) -> Option<JpegScale>,
    buf: &mut Vec<u8>,
) -> Result<(u32, u32, u32, u32, usize)> {
    let opts = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_max_width(DEFAULT_MAX_IMAGE_DIM as usize)
        .set_max_height(DEFAULT_MAX_IMAGE_DIM as usize);
    let mut dec = JpegDecoder::new_with_options(ZCursor::new(bytes), opts);
    dec.decode_headers()
        .map_err(|e| DataLoaderError::InvalidConfig(format!("JPEG header decode failed: {e}")))?;
    let (ow_u, oh_u) = dec.dimensions().ok_or_else(|| {
        DataLoaderError::InvalidConfig("JPEG decoder returned no dimensions".to_owned())
    })?;
    let (orig_w, orig_h) = validate_dims(ow_u, oh_u, max_pixels)?;

    if let Some(sc) = scale_fn(orig_w, orig_h)
        && let Some((sw_u, sh_u)) = dec.scaled_dimensions(sc)
        && let Some(need) = dec.scaled_output_buffer_size(sc)
        && sw_u > 0
        && sh_u > 0
    {
        if buf.len() < need {
            buf.resize(need, 0);
        }
        if dec.decode_scaled_into(sc, &mut buf[..need]).is_ok() {
            return Ok((orig_w, orig_h, sw_u as u32, sh_u as u32, need));
        }
        dec = JpegDecoder::new_with_options(ZCursor::new(bytes), opts);
        dec.decode_headers().map_err(|e| {
            DataLoaderError::InvalidConfig(format!("JPEG header decode failed: {e}"))
        })?;
    }

    let expected = (orig_w as usize)
        .checked_mul(orig_h as usize)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| DataLoaderError::InvalidConfig("JPEG RGB buffer overflow".to_owned()))?;
    if buf.len() < expected {
        buf.resize(expected, 0);
    }
    dec.decode_into(&mut buf[..expected])
        .map_err(|e| DataLoaderError::InvalidConfig(format!("JPEG decode failed: {e}")))?;
    Ok((orig_w, orig_h, orig_w, orig_h, expected))
}

fn decode_png_into_buf(
    bytes: &[u8],
    max_pixels: usize,
    buf: &mut Vec<u8>,
) -> Result<(u32, u32, usize)> {
    let opts = DecoderOptions::default()
        .png_set_strip_to_8bit(true)
        .png_set_add_alpha_channel(false)
        .set_max_width(DEFAULT_MAX_IMAGE_DIM as usize)
        .set_max_height(DEFAULT_MAX_IMAGE_DIM as usize);
    let mut dec = PngDecoder::new_with_options(ZCursor::new(bytes), opts);
    dec.decode_headers()
        .map_err(|e| DataLoaderError::InvalidConfig(format!("PNG header decode failed: {e}")))?;
    let (w_usize, h_usize) = dec.dimensions().ok_or_else(|| {
        DataLoaderError::InvalidConfig("PNG decoder returned no dimensions".to_owned())
    })?;
    let (w, h) = validate_dims(w_usize, h_usize, max_pixels)?;
    let n_pix = (w as usize) * (h as usize);
    let out_len = n_pix * 3;
    let raw_len = dec.output_buffer_size().ok_or_else(|| {
        DataLoaderError::InvalidConfig("PNG output buffer size unavailable".to_owned())
    })?;
    let cs = dec.colorspace().unwrap_or(ColorSpace::RGB);

    if cs == ColorSpace::RGB {
        if buf.len() < out_len {
            buf.resize(out_len, 0);
        }
        dec.decode_into(&mut buf[..out_len])
            .map_err(|e| DataLoaderError::InvalidConfig(format!("PNG decode failed: {e}")))?;
        return Ok((w, h, out_len));
    }

    TLS_AUX_BUF.with(|raw_cell| {
        let mut raw = raw_cell.borrow_mut();
        if raw.len() < raw_len {
            raw.resize(raw_len, 0);
        }
        dec.decode_into(&mut raw[..raw_len])
            .map_err(|e| DataLoaderError::InvalidConfig(format!("PNG decode failed: {e}")))?;
        if buf.len() < out_len {
            buf.resize(out_len, 0);
        }
        match cs {
            ColorSpace::RGBA => {
                for (dst, src) in buf[..out_len]
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(raw[..n_pix * 4].as_chunks::<4>().0)
                {
                    dst.copy_from_slice(&src[..3]);
                }
            }
            ColorSpace::Luma => {
                for (dst, &g) in buf[..out_len]
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(&raw[..n_pix])
                {
                    dst[0] = g;
                    dst[1] = g;
                    dst[2] = g;
                }
            }
            ColorSpace::LumaA => {
                for (dst, src) in buf[..out_len]
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(raw[..n_pix * 2].as_chunks::<2>().0)
                {
                    let g = src[0];
                    dst[0] = g;
                    dst[1] = g;
                    dst[2] = g;
                }
            }
            other => {
                return Err(DataLoaderError::InvalidConfig(format!(
                    "Unsupported PNG colorspace: {other:?}"
                )));
            }
        }
        Ok((w, h, out_len))
    })
}

fn decode_webp_into_buf(
    bytes: &[u8],
    max_pixels: usize,
    buf: &mut Vec<u8>,
) -> Result<(u32, u32, usize)> {
    let mut dec = WebPDecoder::new(Cursor::new(bytes))
        .map_err(|e| DataLoaderError::InvalidConfig(format!("WebP header decode failed: {e}")))?;
    let (w_u, h_u) = dec.dimensions();
    let (w, h) = validate_dims(w_u as usize, h_u as usize, max_pixels)?;
    let n_pix = (w as usize) * (h as usize);
    let out_len = n_pix * 3;
    let raw_len = dec.output_buffer_size().ok_or_else(|| {
        DataLoaderError::InvalidConfig("WebP output buffer size overflow".to_owned())
    })?;
    if !dec.has_alpha() {
        if buf.len() < out_len {
            buf.resize(out_len, 0);
        }
        dec.read_image(&mut buf[..out_len])
            .map_err(|e| DataLoaderError::InvalidConfig(format!("WebP decode failed: {e}")))?;
        return Ok((w, h, out_len));
    }

    TLS_AUX_BUF.with(|raw_cell| {
        let mut raw = raw_cell.borrow_mut();
        if raw.len() < raw_len {
            raw.resize(raw_len, 0);
        }
        dec.read_image(&mut raw[..raw_len])
            .map_err(|e| DataLoaderError::InvalidConfig(format!("WebP RGBA decode failed: {e}")))?;
        if buf.len() < out_len {
            buf.resize(out_len, 0);
        }
        for (dst, src) in buf[..out_len]
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(raw[..n_pix * 4].as_chunks::<4>().0)
        {
            dst.copy_from_slice(&src[..3]);
        }
        Ok((w, h, out_len))
    })
}

fn decode_bmp_into_buf(
    bytes: &[u8],
    max_pixels: usize,
    buf: &mut Vec<u8>,
) -> Result<(u32, u32, usize)> {
    let (w, h, top_down, bpp, pixel_offset) = parse_bmp_header(bytes).ok_or_else(|| {
        DataLoaderError::InvalidConfig(
            "Unsupported or corrupted BMP header (expected uncompressed 24/32-bit BMP)".to_owned(),
        )
    })?;
    let (w, h) = validate_dims(w as usize, h as usize, max_pixels)?;
    let bytes_per_px = (bpp / 8) as usize;
    let src_row_stride = ((w as usize) * bytes_per_px).div_ceil(4) * 4;
    let needed = pixel_offset
        .checked_add(
            src_row_stride.checked_mul(h as usize).ok_or_else(|| {
                DataLoaderError::InvalidConfig("BMP row size overflow".to_owned())
            })?,
        )
        .ok_or_else(|| DataLoaderError::InvalidConfig("BMP payload offset overflow".to_owned()))?;
    if bytes.len() < needed {
        return Err(DataLoaderError::InvalidConfig(
            "Truncated BMP pixel payload".to_owned(),
        ));
    }
    let out_len = (w as usize) * (h as usize) * 3;
    if buf.len() < out_len {
        buf.resize(out_len, 0);
    }
    let dst_row_stride = (w as usize) * 3;
    for y in 0..(h as usize) {
        let src_y = if top_down { y } else { (h as usize) - 1 - y };
        let srow = &bytes
            [pixel_offset + src_y * src_row_stride..pixel_offset + (src_y + 1) * src_row_stride];
        let drow = &mut buf[y * dst_row_stride..(y + 1) * dst_row_stride];
        for x in 0..(w as usize) {
            let si = x * bytes_per_px;
            let di = x * 3;
            drow[di] = srow[si + 2];
            drow[di + 1] = srow[si + 1];
            drow[di + 2] = srow[si];
        }
    }
    Ok((w, h, out_len))
}
