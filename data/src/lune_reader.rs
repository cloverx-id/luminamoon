//! Lock-free positional random-access reader for `.lune` Lune containers.

use std::fs::File;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::error::{DataLoaderError, Result};
use crate::lune_codec::{LuneCodec, LuneModality, MAX_BLOCK_RAW_BYTES, decompress_block};

/// Maximum allowed JSON metadata size in a `.lune` header (16 MiB).
pub const MAX_METADATA_BYTES: usize = 16 * 1024 * 1024;
use crate::lune_raw_rgb::{LuneRawRgbBlock, unpack_raw_rgb_stream};
use crate::lune_wire::{
    LUNE_HEADER_BYTES, LUNE_INDEX_ENTRY_BYTES, LuneBlockIndex, LuneHeader, LuneMultimodalBlock,
    LuneTokenDtype, crc32_of, decode_header, unpack_bytes_stream, unpack_token_stream_raw,
    unpack_token_stream_u32,
};
use crate::string_tensor::StringTensor;

/// Returns `true` if `path` starts with the valid 64-byte Lune magic header and CRC32.
pub fn is_lune_file<P: AsRef<Path>>(path: P) -> bool {
    let Ok(file) = File::open(path) else {
        return false;
    };
    let mut hdr = [0u8; LUNE_HEADER_BYTES];
    read_exact_at(&file, 0, &mut hdr).is_ok() && decode_header(&hdr).is_ok()
}

/// Block-indexed random-access reader for `.lune` files.
pub struct LuneReader {
    path: PathBuf,
    file: File,
    file_len: u64,
    header: LuneHeader,
    index: Vec<LuneBlockIndex>,
    metadata: Option<String>,
}

impl LuneReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf).map_err(DataLoaderError::Io)?;
        let file_len = file.metadata().map_err(DataLoaderError::Io)?.len();
        if file_len < LUNE_HEADER_BYTES as u64 {
            return Err(DataLoaderError::InvalidConfig(
                "File too small to be a valid Lune container".into(),
            ));
        }
        let mut hdr_buf = [0u8; LUNE_HEADER_BYTES];
        read_exact_at(&file, 0, &mut hdr_buf)?;
        let header = decode_header(&hdr_buf)?;

        let idx_bytes_len = (header.num_blocks as usize)
            .checked_mul(LUNE_INDEX_ENTRY_BYTES)
            .and_then(|v| v.checked_add(4))
            .ok_or_else(|| DataLoaderError::InvalidConfig("Lune index size overflow".into()))?;
        if header
            .index_offset
            .checked_add(idx_bytes_len as u64)
            .is_none_or(|end| end > file_len)
        {
            return Err(DataLoaderError::InvalidConfig(
                "Lune index footer truncated or out of bounds".into(),
            ));
        }
        let mut idx_buf = vec![0u8; idx_bytes_len];
        read_exact_at(&file, header.index_offset, &mut idx_buf)?;
        let body = &idx_buf[..idx_bytes_len - 4];
        let want_crc = u32::from_le_bytes(idx_buf[idx_bytes_len - 4..].try_into().unwrap());
        if crc32_of(body) != want_crc {
            return Err(DataLoaderError::InvalidConfig(
                "Lune index footer CRC32 mismatch".into(),
            ));
        }

        let mut index = Vec::with_capacity(header.num_blocks as usize);
        for chunk in body.as_chunks::<LUNE_INDEX_ENTRY_BYTES>().0 {
            index.push(LuneBlockIndex {
                block_offset: u64::from_le_bytes(chunk[0..8].try_into().unwrap()),
                stored_len: u32::from_le_bytes(chunk[8..12].try_into().unwrap()),
                raw_len: u32::from_le_bytes(chunk[12..16].try_into().unwrap()),
                row_start: u64::from_le_bytes(chunk[16..24].try_into().unwrap()),
                row_count: u32::from_le_bytes(chunk[24..28].try_into().unwrap()),
                crc32: u32::from_le_bytes(chunk[28..32].try_into().unwrap()),
                codec: LuneCodec::from_u8(chunk[32])?,
                modality: LuneModality::from_u8(chunk[33])?,
                flags: u16::from_le_bytes(chunk[34..36].try_into().unwrap()),
            });
        }

        let metadata = if header.metadata_len > 0 {
            let meta_len = header.metadata_len as usize;
            if meta_len > MAX_METADATA_BYTES {
                return Err(DataLoaderError::InvalidConfig(format!(
                    "Lune metadata size ({meta_len} bytes) exceeds limit ({MAX_METADATA_BYTES} bytes)"
                )));
            }
            if header
                .metadata_offset
                .checked_add(header.metadata_len as u64)
                .is_none_or(|end| end > file_len)
            {
                return Err(DataLoaderError::InvalidConfig(
                    "Lune metadata section truncated or out of bounds".into(),
                ));
            }
            let mut mbuf = vec![0u8; meta_len];
            read_exact_at(&file, header.metadata_offset, &mut mbuf)?;
            Some(
                String::from_utf8(mbuf)
                    .map_err(|_| DataLoaderError::InvalidConfig("Non-UTF8 Lune metadata".into()))?,
            )
        } else {
            None
        };

        Ok(Self {
            path: path_buf,
            file,
            file_len,
            header,
            index,
            metadata,
        })
    }

    pub fn header(&self) -> &LuneHeader {
        &self.header
    }
    pub fn num_blocks(&self) -> usize {
        self.index.len()
    }
    pub fn total_rows(&self) -> u64 {
        self.header.total_rows
    }
    pub fn metadata(&self) -> Option<&str> {
        self.metadata.as_deref()
    }
    pub fn block_info(&self, idx: usize) -> Option<LuneBlockIndex> {
        self.index.get(idx).copied()
    }

    fn read_raw_block_from(
        &self,
        file: &File,
        block_idx: usize,
    ) -> Result<(Vec<u8>, LuneBlockIndex)> {
        let entry = *self.index.get(block_idx).ok_or_else(|| {
            DataLoaderError::InvalidConfig(format!("Lune block index {block_idx} out of range"))
        })?;
        let stored_len = entry.stored_len as usize;
        if stored_len > MAX_BLOCK_RAW_BYTES {
            return Err(DataLoaderError::InvalidConfig(format!(
                "Lune block {block_idx} stored size ({stored_len} bytes) exceeds limit ({MAX_BLOCK_RAW_BYTES} bytes)"
            )));
        }
        if entry
            .block_offset
            .checked_add(entry.stored_len as u64)
            .is_none_or(|end| end > self.file_len)
        {
            return Err(DataLoaderError::InvalidConfig(format!(
                "Lune block {block_idx} range exceeds file size"
            )));
        }
        let mut stored = vec![0u8; stored_len];
        read_exact_at(file, entry.block_offset, &mut stored)?;
        if crc32_of(&stored) != entry.crc32 {
            return Err(DataLoaderError::InvalidConfig(format!(
                "Lune block {block_idx} CRC32 checksum mismatch"
            )));
        }
        let raw = decompress_block(&stored, entry.raw_len as usize, entry.codec)?;
        Ok((raw, entry))
    }

    fn read_raw_block(&self, block_idx: usize) -> Result<(Vec<u8>, LuneBlockIndex)> {
        self.read_raw_block_from(&self.file, block_idx)
    }

    pub fn read_text_block(&self, block_idx: usize) -> Result<StringTensor> {
        let (raw, _) = self.read_raw_block(block_idx)?;
        let (offsets, payload) = unpack_bytes_stream(&raw)?;
        StringTensor::try_from_gpu_buffers(&offsets, payload)
    }

    /// Reads, verifies CRC32, and decompresses multiple text blocks in parallel across Rayon
    /// threads using per-thread file handles (`map_init`) to avoid OS handle contention.
    pub fn read_text_blocks_parallel(&self, block_indices: &[usize]) -> Result<Vec<StringTensor>> {
        block_indices
            .par_iter()
            .map_init(
                || File::open(&self.path).ok(),
                |thread_file, &bi| {
                    let f = thread_file.as_ref().unwrap_or(&self.file);
                    let (raw, _) = self.read_raw_block_from(f, bi)?;
                    let (offsets, payload) = unpack_bytes_stream(&raw)?;
                    StringTensor::try_from_gpu_buffers(&offsets, payload)
                },
            )
            .collect()
    }

    /// Parallel zero-view GPU-buffer read returning raw `(offsets, payload)` per block
    /// without constructing CPU `StringView16` structs.
    pub fn read_text_buffers_parallel(
        &self,
        block_indices: &[usize],
    ) -> Result<Vec<(Vec<u32>, Vec<u8>)>> {
        block_indices
            .par_iter()
            .map_init(
                || File::open(&self.path).ok(),
                |thread_file, &bi| {
                    let f = thread_file.as_ref().unwrap_or(&self.file);
                    let (raw, _) = self.read_raw_block_from(f, bi)?;
                    let (offsets, payload) = unpack_bytes_stream(&raw)?;
                    Ok((offsets, payload.to_vec()))
                },
            )
            .collect()
    }

    /// O(log B) indexed cross-block random-access slice returning `count` text rows as a `StringTensor`.
    pub fn read_text_slice(&self, row_start: u64, count: usize) -> Result<StringTensor> {
        if count == 0 || row_start >= self.header.total_rows {
            return StringTensor::try_from_strings(Vec::<String>::new());
        }
        let end_row = row_start
            .saturating_add(count as u64)
            .min(self.header.total_rows);
        let mut bi = self
            .index
            .partition_point(|e| e.row_start.saturating_add(e.row_count as u64) <= row_start);
        let mut out = Vec::with_capacity((end_row - row_start) as usize);
        while bi < self.index.len() && self.index[bi].row_start < end_row {
            let entry = self.index[bi];
            let st = self.read_text_block(bi)?;
            let lo = row_start.saturating_sub(entry.row_start) as usize;
            let hi = (end_row - entry.row_start).min(entry.row_count as u64) as usize;
            for i in lo..hi {
                out.push(st.get(i).unwrap_or("").to_owned());
            }
            bi += 1;
        }
        StringTensor::try_from_strings(out)
    }

    pub fn read_image_block(&self, block_idx: usize) -> Result<Vec<Vec<u8>>> {
        let (raw, _) = self.read_raw_block(block_idx)?;
        let (offsets, payload) = unpack_bytes_stream(&raw)?;
        let n = offsets.len().saturating_sub(1);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let (s, e) = (offsets[i] as usize, offsets[i + 1] as usize);
            out.push(payload[s..e].to_vec());
        }
        Ok(out)
    }

    pub fn read_token_block(&self, block_idx: usize) -> Result<(Vec<u32>, Vec<u32>)> {
        let (raw, entry) = self.read_raw_block(block_idx)?;
        let (ids, offsets, _) = unpack_token_stream_u32(&raw, entry.flags)?;
        Ok((ids, offsets))
    }

    pub fn read_token_block_u16(&self, block_idx: usize) -> Result<(Vec<u16>, Vec<u32>)> {
        let (raw, entry) = self.read_raw_block(block_idx)?;
        let (ids_le, offsets_le, dtype) = unpack_token_stream_raw(&raw, entry.flags)?;
        let offsets = offsets_le
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let ids = match dtype {
            LuneTokenDtype::U16 => ids_le
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect(),
            LuneTokenDtype::U32 => ids_le
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| {
                    let v = u32::from_le_bytes(c);
                    u16::try_from(v).map_err(|_| {
                        DataLoaderError::InvalidConfig(format!(
                            "Token ID {v} exceeds uint16 maximum (65535)"
                        ))
                    })
                })
                .collect::<Result<Vec<u16>>>()?,
        };
        Ok((ids, offsets))
    }

    /// Reads a token block as raw contiguous little-endian `(ids_bytes, offsets_bytes, dtype)`.
    pub fn read_token_block_buffers(
        &self,
        block_idx: usize,
    ) -> Result<(Vec<u8>, Vec<u8>, LuneTokenDtype)> {
        let (raw, entry) = self.read_raw_block(block_idx)?;
        let (ids_le, offsets_le, dtype) = unpack_token_stream_raw(&raw, entry.flags)?;
        Ok((ids_le.to_vec(), offsets_le.to_vec(), dtype))
    }

    pub fn read_raw_rgb_block(&self, block_idx: usize) -> Result<LuneRawRgbBlock> {
        let (raw, _) = self.read_raw_block(block_idx)?;
        unpack_raw_rgb_stream(&raw)
    }

    pub fn read_multimodal_block(&self, block_idx: usize) -> Result<LuneMultimodalBlock> {
        let (raw, entry) = self.read_raw_block(block_idx)?;
        if raw.len() < 16 {
            return Err(DataLoaderError::InvalidConfig(
                "Truncated multimodal Lune block".into(),
            ));
        }
        let t_len = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
        let i_len = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let k_len = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        if 16 + t_len + i_len + k_len != raw.len() {
            return Err(DataLoaderError::InvalidConfig(
                "Corrupt multimodal Lune block lengths".into(),
            ));
        }
        let (t_off, t_pay) = unpack_bytes_stream(&raw[16..16 + t_len])?;
        let texts = StringTensor::try_from_gpu_buffers(&t_off, t_pay)?;
        let (i_off, i_pay) = unpack_bytes_stream(&raw[16 + t_len..16 + t_len + i_len])?;
        let mut images = Vec::with_capacity(i_off.len().saturating_sub(1));
        for j in 0..i_off.len().saturating_sub(1) {
            images.push(i_pay[i_off[j] as usize..i_off[j + 1] as usize].to_vec());
        }
        let (token_ids, token_offsets, token_dtype) =
            unpack_token_stream_u32(&raw[16 + t_len + i_len..], entry.flags)?;
        Ok(LuneMultimodalBlock {
            texts,
            images,
            token_ids,
            token_offsets,
            token_dtype,
        })
    }
}

#[cfg(windows)]
pub(crate) fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset).map_err(DataLoaderError::Io)?;
        if n == 0 {
            return Err(DataLoaderError::InvalidConfig(
                "Unexpected EOF in Lune".into(),
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(unix)]
pub(crate) fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.read_at(buf, offset).map_err(DataLoaderError::Io)?;
        if n == 0 {
            return Err(DataLoaderError::InvalidConfig(
                "Unexpected EOF in Lune".into(),
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}
