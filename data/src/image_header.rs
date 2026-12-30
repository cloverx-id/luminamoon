//! Image header inspection, format detection, and safety dimension validation.

use std::io::Cursor;

use image_webp::WebPDecoder;
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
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
    Webp = 3,
    Bmp = 4,
}

impl ImageFormat {
    #[inline]
    pub fn detect(bytes: &[u8]) -> Self {
        if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
            Self::Jpeg
        } else if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
            Self::Png
        } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            Self::Webp
        } else if bytes.len() >= 26 && &bytes[0..2] == b"BM" {
            Self::Bmp
        } else {
            Self::Unknown
        }
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Jpeg => "jpeg",
            Self::Png => "png",
            Self::Webp => "webp",
            Self::Bmp => "bmp",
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
pub(crate) fn validate_dims(width: usize, height: usize, max_pixels: usize) -> Result<(u32, u32)> {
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

pub(crate) fn parse_bmp_header(bytes: &[u8]) -> Option<(u32, u32, bool, u16, usize)> {
    if bytes.len() < 54 || &bytes[0..2] != b"BM" {
        return None;
    }
    let pixel_offset = u32::from_le_bytes(bytes[10..14].try_into().ok()?) as usize;
    let dib_size = u32::from_le_bytes(bytes[14..18].try_into().ok()?);
    if dib_size < 40 {
        return None;
    }
    let raw_w = i32::from_le_bytes(bytes[18..22].try_into().ok()?);
    let raw_h = i32::from_le_bytes(bytes[22..26].try_into().ok()?);
    let planes = u16::from_le_bytes(bytes[26..28].try_into().ok()?);
    let bpp = u16::from_le_bytes(bytes[28..30].try_into().ok()?);
    let compression = u32::from_le_bytes(bytes[30..34].try_into().ok()?);
    if raw_w <= 0 || raw_h == 0 || planes != 1 || compression != 0 || (bpp != 24 && bpp != 32) {
        return None;
    }
    let top_down = raw_h < 0;
    let h = raw_h.unsigned_abs();
    Some((raw_w as u32, h, top_down, bpp, pixel_offset))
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
        ImageFormat::Webp => {
            if let Ok(dec) = WebPDecoder::new(Cursor::new(bytes)) {
                let (w, h) = dec.dimensions();
                if w > 0 && h > 0 {
                    return ImageHeaderInfo {
                        valid: true,
                        width: w,
                        height: h,
                        format: fmt,
                    };
                }
            }
        }
        ImageFormat::Bmp => {
            if let Some((w, h, _, _, _)) = parse_bmp_header(bytes) {
                return ImageHeaderInfo {
                    valid: true,
                    width: w,
                    height: h,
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
