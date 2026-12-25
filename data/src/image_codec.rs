use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_png::PngDecoder;

use crate::error::{DataLoaderError, Result};

/// Default decompression-bomb limits (16,384 px per side, 64 MP total).
pub const DEFAULT_MAX_IMAGE_DIM: u32 = 16_384;
pub const DEFAULT_MAX_IMAGE_PIXELS: usize = 67_108_864;

/// Format tag detected from image header magic bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ImageFormat {
    Unknown = 0,
    Jpeg = 1,
    Png = 2,
}

impl ImageFormat {
    #[inline]
    pub fn detect(bytes: &[u8]) -> Self {
        if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
            Self::Jpeg
        } else if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
            Self::Png
        } else {
            Self::Unknown
        }
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Jpeg => "jpeg",
            Self::Png => "png",
            Self::Unknown => "unknown",
        }
    }
}

/// Header-only metadata parsed without decoding pixel data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageHeaderInfo {
    pub valid: bool,
    pub width: u32,
    pub height: u32,
    pub format: ImageFormat,
}

#[inline]
fn validate_dims(width: usize, height: usize, max_pixels: usize) -> Result<(u32, u32)> {
    if width == 0 || height == 0 {
        return Err(DataLoaderError::InvalidConfig(
            "Image dimensions must be positive".to_owned(),
        ));
    }
    if width > DEFAULT_MAX_IMAGE_DIM as usize || height > DEFAULT_MAX_IMAGE_DIM as usize {
        return Err(DataLoaderError::InvalidConfig(format!(
            "Image dimension {width}x{height} exceeds safety limit {DEFAULT_MAX_IMAGE_DIM}"
        )));
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| DataLoaderError::InvalidConfig("Image pixel count overflow".to_owned()))?;
    if pixels > max_pixels {
        return Err(DataLoaderError::InvalidConfig(format!(
            "Image pixel count {pixels} exceeds max_pixels limit {max_pixels}"
        )));
    }
    Ok((width as u32, height as u32))
}

/// Parses image header dimensions and format without decoding pixels.
pub fn inspect_header(bytes: &[u8]) -> ImageHeaderInfo {
    let fmt = ImageFormat::detect(bytes);
    match fmt {
        ImageFormat::Jpeg => {
            let mut dec = JpegDecoder::new(ZCursor::new(bytes));
            if dec.decode_headers().is_ok()
                && let Some((w, h)) = dec.dimensions()
                && w > 0
                && h > 0
                && w <= u32::MAX as usize
                && h <= u32::MAX as usize
            {
                return ImageHeaderInfo {
                    valid: true,
                    width: w as u32,
                    height: h as u32,
                    format: fmt,
                };
            }
        }
        ImageFormat::Png => {
            let mut dec = PngDecoder::new(ZCursor::new(bytes));
            if dec.decode_headers().is_ok()
                && let Some((w, h)) = dec.dimensions()
                && w > 0
                && h > 0
                && w <= u32::MAX as usize
                && h <= u32::MAX as usize
            {
                return ImageHeaderInfo {
                    valid: true,
                    width: w as u32,
                    height: h as u32,
                    format: fmt,
                };
            }
        }
        ImageFormat::Unknown => {}
    }
    ImageHeaderInfo {
        valid: false,
        width: 0,
        height: 0,
        format: fmt,
    }
}

/// Decodes JPEG or PNG bytes into a contiguous 3-channel RGB `u8` buffer.
pub fn decode_rgb(bytes: &[u8], max_pixels: usize) -> Result<(u32, u32, Vec<u8>)> {
    match ImageFormat::detect(bytes) {
        ImageFormat::Jpeg => decode_jpeg_rgb(bytes, max_pixels),
        ImageFormat::Png => decode_png_rgb(bytes, max_pixels),
        ImageFormat::Unknown => Err(DataLoaderError::InvalidConfig(
            "Unsupported or corrupted image format (expected JPEG or PNG)".to_owned(),
        )),
    }
}

fn decode_jpeg_rgb(bytes: &[u8], max_pixels: usize) -> Result<(u32, u32, Vec<u8>)> {
    let opts = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_max_width(DEFAULT_MAX_IMAGE_DIM as usize)
        .set_max_height(DEFAULT_MAX_IMAGE_DIM as usize);
    let mut dec = JpegDecoder::new_with_options(ZCursor::new(bytes), opts);
    dec.decode_headers()
        .map_err(|e| DataLoaderError::InvalidConfig(format!("JPEG header decode failed: {e}")))?;
    let (w_usize, h_usize) = dec.dimensions().ok_or_else(|| {
        DataLoaderError::InvalidConfig("JPEG decoder returned no dimensions".to_owned())
    })?;
    let (w, h) = validate_dims(w_usize, h_usize, max_pixels)?;
    let pixels = dec
        .decode()
        .map_err(|e| DataLoaderError::InvalidConfig(format!("JPEG decode failed: {e}")))?;
    let expected = (w as usize)
        .checked_mul(h as usize)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| DataLoaderError::InvalidConfig("JPEG RGB buffer overflow".to_owned()))?;
    if pixels.len() != expected {
        return Err(DataLoaderError::InvalidConfig(format!(
            "JPEG RGB length mismatch: got {}, expected {expected}",
            pixels.len()
        )));
    }
    Ok((w, h, pixels))
}

fn decode_png_rgb(bytes: &[u8], max_pixels: usize) -> Result<(u32, u32, Vec<u8>)> {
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
    let raw = dec
        .decode_raw()
        .map_err(|e| DataLoaderError::InvalidConfig(format!("PNG decode failed: {e}")))?;
    let cs = dec.colorspace().unwrap_or(ColorSpace::RGB);
    let n_pix = (w as usize) * (h as usize);
    let rgb = match cs {
        ColorSpace::RGB => {
            if raw.len() != n_pix * 3 {
                return Err(DataLoaderError::InvalidConfig(format!(
                    "PNG RGB length mismatch: got {}, expected {}",
                    raw.len(),
                    n_pix * 3
                )));
            }
            raw
        }
        ColorSpace::RGBA => {
            if raw.len() != n_pix * 4 {
                return Err(DataLoaderError::InvalidConfig(format!(
                    "PNG RGBA length mismatch: got {}, expected {}",
                    raw.len(),
                    n_pix * 4
                )));
            }
            let mut out = Vec::with_capacity(n_pix * 3);
            for chunk in raw.chunks_exact(4) {
                out.extend_from_slice(&chunk[..3]);
            }
            out
        }
        ColorSpace::Luma => {
            if raw.len() != n_pix {
                return Err(DataLoaderError::InvalidConfig(format!(
                    "PNG Luma length mismatch: got {}, expected {}",
                    raw.len(),
                    n_pix
                )));
            }
            let mut out = Vec::with_capacity(n_pix * 3);
            for &g in &raw {
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        ColorSpace::LumaA => {
            if raw.len() != n_pix * 2 {
                return Err(DataLoaderError::InvalidConfig(format!(
                    "PNG LumaA length mismatch: got {}, expected {}",
                    raw.len(),
                    n_pix * 2
                )));
            }
            let mut out = Vec::with_capacity(n_pix * 3);
            for chunk in raw.chunks_exact(2) {
                let g = chunk[0];
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        other => {
            return Err(DataLoaderError::InvalidConfig(format!(
                "Unsupported PNG colorspace: {other:?}"
            )));
        }
    };
    Ok((w, h, rgb))
}
