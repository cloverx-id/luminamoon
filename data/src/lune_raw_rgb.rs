//! Wire packing/unpacking for pre-decoded `RawRgbImage` blocks inside `.lune` containers.

use crate::error::{DataLoaderError, Result};

/// 24-byte directory entry for a pre-decoded RGB image stored inside a `RawRgbImage` block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LuneRawRgbEntry {
    pub offset: u64,
    pub width: u32,
    pub height: u32,
    pub label: i64,
}

/// Decoded `RawRgbImage` block containing image metadata entries and contiguous RGB bytes.
#[derive(Clone, Debug)]
pub struct LuneRawRgbBlock {
    pub entries: Vec<LuneRawRgbEntry>,
    pub payload: Vec<u8>,
}

pub const LUNE_RAW_RGB_ENTRY_BYTES: usize = 24;

pub(crate) fn pack_raw_rgb_stream(
    widths: &[u32],
    heights: &[u32],
    labels: &[i64],
    rgb_slices: &[&[u8]],
) -> Result<Vec<u8>> {
    let n = rgb_slices.len();
    if widths.len() != n || heights.len() != n || labels.len() != n {
        return Err(DataLoaderError::InvalidConfig(
            "RawRgbImage widths, heights, labels, and pixel slices must have equal length".into(),
        ));
    }
    let mut total_payload: usize = 0;
    for i in 0..n {
        let expected = (widths[i] as usize)
            .checked_mul(heights[i] as usize)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| {
                DataLoaderError::InvalidConfig("RawRgbImage dimensions overflow".into())
            })?;
        if rgb_slices[i].len() != expected {
            return Err(DataLoaderError::InvalidConfig(format!(
                "RawRgbImage item {i} has {} bytes, expected {} ({}x{}x3)",
                rgb_slices[i].len(),
                expected,
                widths[i],
                heights[i]
            )));
        }
        total_payload = total_payload
            .checked_add(expected)
            .ok_or_else(|| DataLoaderError::InvalidConfig("RawRgbImage payload overflow".into()))?;
    }
    let header_bytes =
        4usize
            .checked_add(n.checked_mul(LUNE_RAW_RGB_ENTRY_BYTES).ok_or_else(|| {
                DataLoaderError::InvalidConfig("RawRgbImage index overflow".into())
            })?)
            .ok_or_else(|| DataLoaderError::InvalidConfig("RawRgbImage index overflow".into()))?;
    let total_bytes = header_bytes
        .checked_add(total_payload)
        .ok_or_else(|| DataLoaderError::InvalidConfig("RawRgbImage block overflow".into()))?;
    let mut raw = Vec::with_capacity(total_bytes);
    raw.extend_from_slice(&(n as u32).to_le_bytes());
    let mut cur_off: u64 = 0;
    for i in 0..n {
        raw.extend_from_slice(&cur_off.to_le_bytes());
        raw.extend_from_slice(&widths[i].to_le_bytes());
        raw.extend_from_slice(&heights[i].to_le_bytes());
        raw.extend_from_slice(&labels[i].to_le_bytes());
        cur_off += rgb_slices[i].len() as u64;
    }
    for &slice in rgb_slices {
        raw.extend_from_slice(slice);
    }
    Ok(raw)
}

pub(crate) fn unpack_raw_rgb_stream(raw: &[u8]) -> Result<LuneRawRgbBlock> {
    if raw.len() < 4 {
        return Err(DataLoaderError::InvalidConfig(
            "Truncated RawRgbImage Lune block".into(),
        ));
    }
    let n = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
    let table_bytes = n
        .checked_mul(LUNE_RAW_RGB_ENTRY_BYTES)
        .ok_or_else(|| DataLoaderError::InvalidConfig("RawRgbImage table overflow".into()))?;
    let payload_start = 4usize
        .checked_add(table_bytes)
        .ok_or_else(|| DataLoaderError::InvalidConfig("RawRgbImage table overflow".into()))?;
    if payload_start > raw.len() {
        return Err(DataLoaderError::InvalidConfig(
            "Truncated RawRgbImage entry table".into(),
        ));
    }
    let payload_len = raw.len() - payload_start;
    let mut entries = Vec::with_capacity(n);
    for i in 0..n {
        let base = 4 + i * LUNE_RAW_RGB_ENTRY_BYTES;
        let offset = u64::from_le_bytes(raw[base..base + 8].try_into().unwrap());
        let width = u32::from_le_bytes(raw[base + 8..base + 12].try_into().unwrap());
        let height = u32::from_le_bytes(raw[base + 12..base + 16].try_into().unwrap());
        let label = i64::from_le_bytes(raw[base + 16..base + 24].try_into().unwrap());
        let byte_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| {
                DataLoaderError::InvalidConfig("RawRgbImage entry dimensions overflow".into())
            })?;
        let off_usize = usize::try_from(offset).map_err(|_| {
            DataLoaderError::InvalidConfig("RawRgbImage entry offset overflow".into())
        })?;
        let end = off_usize.checked_add(byte_len).ok_or_else(|| {
            DataLoaderError::InvalidConfig("RawRgbImage entry bounds overflow".into())
        })?;
        if end > payload_len {
            return Err(DataLoaderError::InvalidConfig(format!(
                "RawRgbImage entry {i} slice [{off_usize}..{end}] exceeds payload ({payload_len})"
            )));
        }
        entries.push(LuneRawRgbEntry {
            offset,
            width,
            height,
            label,
        });
    }
    Ok(LuneRawRgbBlock {
        entries,
        payload: raw[payload_start..].to_vec(),
    })
}
