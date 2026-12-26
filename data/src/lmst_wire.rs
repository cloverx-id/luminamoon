//! Binary header, CRC32, and stream pack/unpack helpers for LMST v1 containers.

use crc32fast::Hasher as Crc32;

use crate::error::{DataLoaderError, Result};
use crate::lmst_codec::{LmstCodec, LmstModality};
use crate::string_tensor::StringTensor;

pub const LMST_MAGIC: [u8; 8] = *b"LMST\x01\x00\x00\x00";
pub const LMST_HEADER_BYTES: usize = 64;
pub const LMST_INDEX_ENTRY_BYTES: usize = 36;
/// Block index flag bit indicating token IDs in this block are stored as little-endian `u16`.
pub const LMST_BLOCK_FLAG_TOKENS_U16: u16 = 1 << 0;

/// Integer storage width for LMST token ID streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LmstTokenDtype {
    U16,
    U32,
}

impl LmstTokenDtype {
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "uint16" | "u16" => Ok(Self::U16),
            "uint32" | "u32" => Ok(Self::U32),
            other => Err(DataLoaderError::InvalidConfig(format!(
                "Unknown LMST token dtype '{other}' (expected 'uint16' or 'uint32')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::U16 => "uint16",
            Self::U32 => "uint32",
        }
    }
}

/// Decoded 64-byte LMST file header.
#[derive(Clone, Debug)]
pub struct LmstHeader {
    pub default_codec: LmstCodec,
    pub modality: LmstModality,
    pub flags: u16,
    pub num_blocks: u32,
    pub total_rows: u64,
    pub index_offset: u64,
    pub metadata_offset: u64,
    pub metadata_len: u32,
}

/// 36-byte seekable block index entry stored in the footer.
#[derive(Clone, Copy, Debug)]
pub struct LmstBlockIndex {
    pub block_offset: u64,
    pub stored_len: u32,
    pub raw_len: u32,
    pub row_start: u64,
    pub row_count: u32,
    pub crc32: u32,
    pub codec: LmstCodec,
    pub modality: LmstModality,
    pub flags: u16,
}

/// Decoded multimodal block containing optional text, image bytes, and token IDs.
#[derive(Clone, Debug)]
pub struct LmstMultimodalBlock {
    pub texts: StringTensor,
    pub images: Vec<Vec<u8>>,
    pub token_ids: Vec<u32>,
    pub token_offsets: Vec<u32>,
    pub token_dtype: LmstTokenDtype,
}

pub(crate) fn crc32_of(data: &[u8]) -> u32 {
    let mut h = Crc32::new();
    h.update(data);
    h.finalize()
}

pub(crate) fn encode_header(h: &LmstHeader) -> [u8; LMST_HEADER_BYTES] {
    let mut buf = [0u8; LMST_HEADER_BYTES];
    buf[0..8].copy_from_slice(&LMST_MAGIC);
    buf[8] = h.default_codec as u8;
    buf[9] = h.modality as u8;
    buf[10..12].copy_from_slice(&h.flags.to_le_bytes());
    buf[12..16].copy_from_slice(&h.num_blocks.to_le_bytes());
    buf[16..24].copy_from_slice(&h.total_rows.to_le_bytes());
    buf[24..32].copy_from_slice(&h.index_offset.to_le_bytes());
    buf[32..40].copy_from_slice(&h.metadata_offset.to_le_bytes());
    buf[40..44].copy_from_slice(&h.metadata_len.to_le_bytes());
    let crc = crc32_of(&buf[0..60]);
    buf[60..64].copy_from_slice(&crc.to_le_bytes());
    buf
}

pub(crate) fn decode_header(buf: &[u8; LMST_HEADER_BYTES]) -> Result<LmstHeader> {
    if buf[0..8] != LMST_MAGIC {
        return Err(DataLoaderError::InvalidConfig(
            "Invalid LMST magic header (expected LMST v1)".into(),
        ));
    }
    let want_crc = u32::from_le_bytes(buf[60..64].try_into().unwrap());
    if crc32_of(&buf[0..60]) != want_crc {
        return Err(DataLoaderError::InvalidConfig(
            "LMST header CRC32 mismatch".into(),
        ));
    }
    Ok(LmstHeader {
        default_codec: LmstCodec::from_u8(buf[8])?,
        modality: LmstModality::from_u8(buf[9])?,
        flags: u16::from_le_bytes(buf[10..12].try_into().unwrap()),
        num_blocks: u32::from_le_bytes(buf[12..16].try_into().unwrap()),
        total_rows: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
        index_offset: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
        metadata_offset: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
        metadata_len: u32::from_le_bytes(buf[40..44].try_into().unwrap()),
    })
}

pub(crate) fn validate_token_offsets(offsets: &[u32], n_ids: usize) -> Result<u32> {
    if offsets.is_empty() {
        return Err(DataLoaderError::InvalidConfig(
            "Token block offsets must have length n_rows + 1".into(),
        ));
    }
    let mut prev = 0u32;
    for (idx, &off) in offsets.iter().enumerate() {
        if idx > 0 && off < prev {
            return Err(DataLoaderError::InvalidConfig(
                "Token block offsets must be non-decreasing".into(),
            ));
        }
        prev = off;
    }
    if prev as usize > n_ids {
        return Err(DataLoaderError::InvalidConfig(
            "Token block final offset exceeds token count".into(),
        ));
    }
    u32::try_from(offsets.len() - 1)
        .map_err(|_| DataLoaderError::InvalidConfig("Token block row count exceeds u32".into()))
}

pub(crate) fn validate_token_offsets_bytes(offsets_le: &[u8], n_ids: usize) -> Result<u32> {
    if offsets_le.len() < 4 || !offsets_le.len().is_multiple_of(4) {
        return Err(DataLoaderError::InvalidConfig(
            "Token block offset byte buffer must have length 4 * (n_rows + 1)".into(),
        ));
    }
    let mut prev = 0u32;
    for (idx, &chunk) in offsets_le.as_chunks::<4>().0.iter().enumerate() {
        let off = u32::from_le_bytes(chunk);
        if idx > 0 && off < prev {
            return Err(DataLoaderError::InvalidConfig(
                "Token block offsets must be non-decreasing".into(),
            ));
        }
        prev = off;
    }
    if prev as usize > n_ids {
        return Err(DataLoaderError::InvalidConfig(
            "Token block final offset exceeds token count".into(),
        ));
    }
    u32::try_from(offsets_le.len() / 4 - 1)
        .map_err(|_| DataLoaderError::InvalidConfig("Token block row count exceeds u32".into()))
}

pub(crate) fn pack_bytes_stream(offsets: &[u32], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + offsets.len() * 4 + payload.len());
    out.extend_from_slice(&(offsets.len() as u32).to_le_bytes());
    for &o in offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(payload);
    out
}

pub(crate) fn pack_u32_stream(offsets: &[u32], ids: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + (offsets.len() + ids.len()) * 4);
    out.extend_from_slice(&(offsets.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    for &o in offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    for &id in ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out
}

pub(crate) fn pack_u16_stream(offsets: &[u32], ids: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + offsets.len() * 4 + ids.len() * 2);
    out.extend_from_slice(&(offsets.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    for &o in offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    for &id in ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out
}

pub(crate) fn pack_token_bytes_stream(
    offsets_le: &[u8],
    ids_le: &[u8],
    n_ids: usize,
) -> Result<Vec<u8>> {
    let n_off = u32::try_from(offsets_le.len() / 4).map_err(|_| {
        DataLoaderError::InvalidConfig("Token block offsets length exceeds u32".into())
    })?;
    let n_ids_u32 = u32::try_from(n_ids).map_err(|_| {
        DataLoaderError::InvalidConfig("Token block token count exceeds u32".into())
    })?;
    let mut out = Vec::with_capacity(8 + offsets_le.len() + ids_le.len());
    out.extend_from_slice(&n_off.to_le_bytes());
    out.extend_from_slice(&n_ids_u32.to_le_bytes());
    out.extend_from_slice(offsets_le);
    out.extend_from_slice(ids_le);
    Ok(out)
}

pub(crate) fn unpack_bytes_stream(raw: &[u8]) -> Result<(Vec<u32>, &[u8])> {
    if raw.len() < 4 {
        return Err(DataLoaderError::InvalidConfig(
            "Truncated LMST stream".into(),
        ));
    }
    let n_off = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
    let off_end = 4usize
        .checked_add(
            n_off
                .checked_mul(4)
                .ok_or_else(|| DataLoaderError::InvalidConfig("LMST offsets overflow".into()))?,
        )
        .ok_or_else(|| DataLoaderError::InvalidConfig("LMST offsets overflow".into()))?;
    if off_end > raw.len() {
        return Err(DataLoaderError::InvalidConfig(
            "Truncated LMST offsets".into(),
        ));
    }
    let offsets: Vec<u32> = raw[4..off_end]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    let payload = &raw[off_end..];
    if let Some(&last) = offsets.last()
        && last as usize > payload.len()
    {
        return Err(DataLoaderError::InvalidConfig(
            "LMST offset exceeds payload length".into(),
        ));
    }
    Ok((offsets, payload))
}

pub(crate) fn unpack_token_stream_raw(
    raw: &[u8],
    flags: u16,
) -> Result<(&[u8], &[u8], LmstTokenDtype)> {
    if raw.len() < 8 {
        return Err(DataLoaderError::InvalidConfig(
            "Truncated LMST token stream".into(),
        ));
    }
    let n_off = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
    let n_ids = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
    let off_bytes = n_off
        .checked_mul(4)
        .ok_or_else(|| DataLoaderError::InvalidConfig("LMST token offsets overflow".into()))?;
    let off_end = 8usize
        .checked_add(off_bytes)
        .ok_or_else(|| DataLoaderError::InvalidConfig("LMST token offsets overflow".into()))?;
    if off_end > raw.len() {
        return Err(DataLoaderError::InvalidConfig(
            "Truncated LMST token offsets".into(),
        ));
    }
    let payload_len = raw.len() - off_end;
    let u16_bytes = n_ids
        .checked_mul(2)
        .ok_or_else(|| DataLoaderError::InvalidConfig("LMST token payload overflow".into()))?;
    let u32_bytes = n_ids
        .checked_mul(4)
        .ok_or_else(|| DataLoaderError::InvalidConfig("LMST token payload overflow".into()))?;
    let dtype = if n_ids == 0 {
        if payload_len != 0 {
            return Err(DataLoaderError::InvalidConfig(
                "LMST token stream size mismatch".into(),
            ));
        }
        if (flags & LMST_BLOCK_FLAG_TOKENS_U16) != 0 {
            LmstTokenDtype::U16
        } else {
            LmstTokenDtype::U32
        }
    } else if payload_len == u16_bytes {
        LmstTokenDtype::U16
    } else if payload_len == u32_bytes {
        LmstTokenDtype::U32
    } else {
        return Err(DataLoaderError::InvalidConfig(
            "LMST token stream size mismatch".into(),
        ));
    };
    Ok((&raw[off_end..], &raw[8..off_end], dtype))
}

pub(crate) fn unpack_token_stream_u32(
    raw: &[u8],
    flags: u16,
) -> Result<(Vec<u32>, Vec<u32>, LmstTokenDtype)> {
    let (ids_le, offsets_le, dtype) = unpack_token_stream_raw(raw, flags)?;
    let offsets = offsets_le
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    let ids = match dtype {
        LmstTokenDtype::U16 => ids_le
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c) as u32)
            .collect(),
        LmstTokenDtype::U32 => ids_le
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect(),
    };
    Ok((ids, offsets, dtype))
}
