//! Lossless block codecs (`None`, standard pure-Rust LZ4 block, and `zstd`)
//! plus pre-compressed image magic detection for Lune containers.

use crate::error::{DataLoaderError, Result};

/// Hard safety cap against malformed/zip-bomb uncompressed block claims (128 MiB).
pub const MAX_BLOCK_RAW_BYTES: usize = 128 * 1024 * 1024;

/// Supported per-block lossless compression codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LuneCodec {
    None = 0,
    Lz4 = 1,
    Zstd = 2,
}

impl LuneCodec {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::Lz4),
            2 => Ok(Self::Zstd),
            _ => Err(DataLoaderError::InvalidConfig(format!(
                "Unsupported Lune codec id: {v}"
            ))),
        }
    }

    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "none" | "raw" => Ok(Self::None),
            "lz4" => Ok(Self::Lz4),
            "zstd" => Ok(Self::Zstd),
            other => Err(DataLoaderError::InvalidConfig(format!(
                "Unknown Lune codec '{other}' (expected 'none', 'lz4', or 'zstd')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Lz4 => "lz4",
            Self::Zstd => "zstd",
        }
    }
}

/// Supported payload modalities inside a Lune container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LuneModality {
    Text = 1,
    Image = 2,
    Tokens = 3,
    Multimodal = 4,
    RawRgbImage = 5,
}

impl LuneModality {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            1 => Ok(Self::Text),
            2 => Ok(Self::Image),
            3 => Ok(Self::Tokens),
            4 => Ok(Self::Multimodal),
            5 => Ok(Self::RawRgbImage),
            _ => Err(DataLoaderError::InvalidConfig(format!(
                "Unsupported Lune modality id: {v}"
            ))),
        }
    }

    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "text" | "string" | "lunestring" | "stringtensor" => Ok(Self::Text),
            "image" | "images" | "luneimage" => Ok(Self::Image),
            "tokens" | "token" => Ok(Self::Tokens),
            "multimodal" | "mixed" => Ok(Self::Multimodal),
            "raw_rgb" | "raw_image" | "rgb_image" | "rawrgb" => Ok(Self::RawRgbImage),
            other => Err(DataLoaderError::InvalidConfig(format!(
                "Unknown Lune modality '{other}' (expected 'text', 'image', 'tokens', 'multimodal', or 'raw_rgb')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Tokens => "tokens",
            Self::Multimodal => "multimodal",
            Self::RawRgbImage => "raw_rgb",
        }
    }
}

/// Detects already-compressed image formats (JPEG, PNG, WebP, GIF, AVIF/HEIC) via magic bytes.
#[inline]
pub fn is_precompressed_image(data: &[u8]) -> bool {
    if data.len() >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF {
        return true; // JPEG
    }
    if data.len() >= 8 && &data[..8] == b"\x89PNG\r\n\x1a\n" {
        return true; // PNG
    }
    if data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        return true; // WebP
    }
    if data.len() >= 6 && (&data[..6] == b"GIF87a" || &data[..6] == b"GIF89a") {
        return true; // GIF
    }
    if data.len() >= 12 && &data[4..8] == b"ftyp" {
        return true; // AVIF / HEIC / ISOBMFF
    }
    false
}

/// Compresses `raw` with `codec`. Automatically falls back to `LuneCodec::None` if
/// compression does not shrink the block so incompressible data pays zero expansion.
pub fn compress_block(raw: &[u8], codec: LuneCodec) -> Result<(Vec<u8>, LuneCodec)> {
    match codec {
        LuneCodec::None => Ok((raw.to_vec(), LuneCodec::None)),
        LuneCodec::Lz4 => {
            let comp = lz4_compress_block(raw);
            if comp.len() < raw.len() {
                Ok((comp, LuneCodec::Lz4))
            } else {
                Ok((raw.to_vec(), LuneCodec::None))
            }
        }
        LuneCodec::Zstd => {
            let comp = zstd::bulk::compress(raw, 3).map_err(|e| {
                DataLoaderError::InvalidConfig(format!("Zstd compression failed: {e}"))
            })?;
            if comp.len() < raw.len() {
                Ok((comp, LuneCodec::Zstd))
            } else {
                Ok((raw.to_vec(), LuneCodec::None))
            }
        }
    }
}

/// Decompresses `stored` into `raw_len` bytes, enforcing `MAX_BLOCK_RAW_BYTES`.
pub fn decompress_block(stored: &[u8], raw_len: usize, codec: LuneCodec) -> Result<Vec<u8>> {
    if raw_len > MAX_BLOCK_RAW_BYTES {
        return Err(DataLoaderError::InvalidConfig(format!(
            "Lune block raw_len ({raw_len}) exceeds safety cap ({MAX_BLOCK_RAW_BYTES})"
        )));
    }
    match codec {
        LuneCodec::None => {
            if stored.len() != raw_len {
                return Err(DataLoaderError::InvalidConfig(format!(
                    "Lune raw block length mismatch: {} != {raw_len}",
                    stored.len()
                )));
            }
            Ok(stored.to_vec())
        }
        LuneCodec::Lz4 => lz4_decompress_block(stored, raw_len),
        LuneCodec::Zstd => {
            let dec = zstd::bulk::decompress(stored, raw_len).map_err(|e| {
                DataLoaderError::InvalidConfig(format!("Zstd decompression failed: {e}"))
            })?;
            if dec.len() != raw_len {
                return Err(DataLoaderError::InvalidConfig(format!(
                    "Lune zstd output length mismatch: {} != {raw_len}",
                    dec.len()
                )));
            }
            Ok(dec)
        }
    }
}

fn emit_lz4_len(out: &mut Vec<u8>, mut val: usize) {
    while val >= 255 {
        out.push(255);
        val -= 255;
    }
    out.push(val as u8);
}

/// Standard LZ4 block compressor in pure safe Rust.
pub fn lz4_compress_block(src: &[u8]) -> Vec<u8> {
    let n = src.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n + (n / 255) + 16);
    let mut htab = [-1i32; 4096];
    let mut anchor = 0usize;
    let mut i = 0usize;
    let mflimit = n.saturating_sub(12);
    let matchlimit = n.saturating_sub(5);

    while i <= mflimit && n >= 13 {
        let v = u32::from_le_bytes([src[i], src[i + 1], src[i + 2], src[i + 3]]);
        let h = (v.wrapping_mul(2_654_435_761) >> 20) as usize;
        let ref_pos = htab[h];
        htab[h] = i as i32;
        if ref_pos >= 0 {
            let r = ref_pos as usize;
            let off = i - r;
            if off > 0 && off <= 65_535 && src[r..r + 4] == src[i..i + 4] {
                let lit_len = i - anchor;
                let mut mlen = 4usize;
                // 8-byte u64 XOR match extension for 4x faster LZ4 compression.
                while i + mlen + 8 <= matchlimit {
                    let a = u64::from_le_bytes(src[r + mlen..r + mlen + 8].try_into().unwrap());
                    let b = u64::from_le_bytes(src[i + mlen..i + mlen + 8].try_into().unwrap());
                    let diff = a ^ b;
                    if diff != 0 {
                        mlen += (diff.trailing_zeros() >> 3) as usize;
                        break;
                    }
                    mlen += 8;
                }
                while i + mlen < matchlimit && src[r + mlen] == src[i + mlen] {
                    mlen += 1;
                }
                let tok_lit = lit_len.min(15) as u8;
                let tok_mat = (mlen - 4).min(15) as u8;
                out.push((tok_lit << 4) | tok_mat);
                if lit_len >= 15 {
                    emit_lz4_len(&mut out, lit_len - 15);
                }
                out.extend_from_slice(&src[anchor..i]);
                out.extend_from_slice(&(off as u16).to_le_bytes());
                if mlen - 4 >= 15 {
                    emit_lz4_len(&mut out, mlen - 4 - 15);
                }
                i += mlen;
                anchor = i;
                continue;
            }
        }
        i += 1;
    }

    let lit_len = n - anchor;
    let tok_lit = lit_len.min(15) as u8;
    out.push(tok_lit << 4);
    if lit_len >= 15 {
        emit_lz4_len(&mut out, lit_len - 15);
    }
    out.extend_from_slice(&src[anchor..n]);
    out
}

/// Standard LZ4 block decompressor with strict bounds and overlapping RLE support.
pub fn lz4_decompress_block(src: &[u8], raw_len: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(raw_len);
    let mut i = 0usize;
    let n = src.len();

    while i < n {
        let token = src[i];
        i += 1;
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                let b = *src.get(i).ok_or_else(|| {
                    DataLoaderError::InvalidConfig("Truncated LZ4 lit len".into())
                })?;
                i += 1;
                lit_len = lit_len.saturating_add(b as usize);
                if b != 255 {
                    break;
                }
            }
        }
        let lit_end = i
            .checked_add(lit_len)
            .ok_or_else(|| DataLoaderError::InvalidConfig("LZ4 lit offset overflow".into()))?;
        if lit_end > n || out.len().saturating_add(lit_len) > raw_len {
            return Err(DataLoaderError::InvalidConfig(
                "LZ4 literal out of bounds".into(),
            ));
        }
        out.extend_from_slice(&src[i..lit_end]);
        i = lit_end;
        if i >= n {
            break;
        }
        if i + 2 > n {
            return Err(DataLoaderError::InvalidConfig(
                "Truncated LZ4 match offset".into(),
            ));
        }
        let off = u16::from_le_bytes([src[i], src[i + 1]]) as usize;
        i += 2;
        if off == 0 || off > out.len() {
            return Err(DataLoaderError::InvalidConfig(
                "Invalid LZ4 match offset".into(),
            ));
        }
        let mut mlen = ((token & 0x0F) as usize) + 4;
        if (token & 0x0F) == 15 {
            loop {
                let b = *src.get(i).ok_or_else(|| {
                    DataLoaderError::InvalidConfig("Truncated LZ4 match len".into())
                })?;
                i += 1;
                mlen = mlen.saturating_add(b as usize);
                if b != 255 {
                    break;
                }
            }
        }
        if out.len().saturating_add(mlen) > raw_len {
            return Err(DataLoaderError::InvalidConfig(
                "LZ4 match exceeds raw_len".into(),
            ));
        }
        let start = out.len() - off;
        if off >= mlen {
            out.extend_from_within(start..start + mlen);
        } else if off == 1 {
            let b = out[start];
            out.resize(out.len() + mlen, b);
        } else {
            // Exponential doubling copy for overlapping RLE matches.
            out.extend_from_within(start..start + off);
            let mut copied = off;
            while copied < mlen {
                let step = copied.min(mlen - copied);
                out.extend_from_within(start..start + step);
                copied += step;
            }
        }
    }

    if out.len() != raw_len {
        return Err(DataLoaderError::InvalidConfig(format!(
            "LZ4 decoded size mismatch: {} != {raw_len}",
            out.len()
        )));
    }
    Ok(out)
}
