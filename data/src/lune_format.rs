//! Seekable binary container (`Lune` v1: `.lune`, magic `LUNE\x01\x00\x00\x00`).
//! Supports `Text`, `Image`, `RawRgbImage`, `Tokens` (`u16`/`u32`), and `Multimodal` blocks.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::error::{DataLoaderError, Result};
use crate::lune_codec::{
    LuneCodec, LuneModality, MAX_BLOCK_RAW_BYTES, compress_block, is_precompressed_image,
};
use crate::lune_raw_rgb::pack_raw_rgb_stream;
pub use crate::lune_raw_rgb::{LUNE_RAW_RGB_ENTRY_BYTES, LuneRawRgbBlock, LuneRawRgbEntry};
pub use crate::lune_wire::{
    LUNE_BLOCK_FLAG_TOKENS_U16, LUNE_HEADER_BYTES, LUNE_INDEX_ENTRY_BYTES, LUNE_MAGIC,
    LuneBlockIndex, LuneHeader, LuneMultimodalBlock, LuneTokenDtype,
};
use crate::lune_wire::{
    crc32_of, encode_header, pack_bytes_stream, pack_token_bytes_stream, pack_u16_stream,
    pack_u32_stream, validate_token_offsets, validate_token_offsets_bytes,
};
use crate::string_tensor::StringTensor;

/// Temp-file-staged writer for `.lune` Lune files (flushes, syncs, and renames on finish).
pub struct LuneWriter {
    target_path: PathBuf,
    tmp_path: PathBuf,
    writer: Option<BufWriter<File>>,
    default_codec: LuneCodec,
    modality: LuneModality,
    metadata: Vec<u8>,
    index: Vec<LuneBlockIndex>,
    cur_offset: u64,
    total_rows: u64,
}

impl LuneWriter {
    pub fn create<P: AsRef<Path>>(
        path: P,
        modality: LuneModality,
        codec: LuneCodec,
        metadata_json: Option<&str>,
    ) -> Result<Self> {
        let target_path = path.as_ref().to_path_buf();
        if let Some(parent) = target_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(DataLoaderError::Io)?;
        }
        let pid = std::process::id();
        let tmp_name = format!(
            "{}.tmp.{pid}",
            target_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("lune")
        );
        let tmp_path = target_path.with_file_name(tmp_name);
        let file = File::create(&tmp_path).map_err(DataLoaderError::Io)?;
        let mut writer = BufWriter::with_capacity(256 * 1024, file);
        // Reserve 64-byte header placeholder; overwritten atomically on finish().
        writer
            .write_all(&[0u8; LUNE_HEADER_BYTES])
            .map_err(DataLoaderError::Io)?;
        Ok(Self {
            target_path,
            tmp_path,
            writer: Some(writer),
            default_codec: codec,
            modality,
            metadata: metadata_json
                .map(|s| s.as_bytes().to_vec())
                .unwrap_or_default(),
            index: Vec::new(),
            cur_offset: LUNE_HEADER_BYTES as u64,
            total_rows: 0,
        })
    }

    pub fn write_text_block(&mut self, st: &StringTensor) -> Result<()> {
        let (offsets, payload) = st.try_to_gpu_buffers()?;
        let n_rows = st.len() as u32;
        let raw = pack_bytes_stream(&offsets, &payload);
        self.write_encoded_block(&raw, n_rows, LuneModality::Text, self.default_codec, 0)
    }

    pub fn write_text_slice(&mut self, texts: &[&str]) -> Result<()> {
        let st = StringTensor::try_from_str_slice(texts)?;
        self.write_text_block(&st)
    }

    /// Compresses and CRC32-hashes multiple `StringTensor` blocks in parallel across Rayon
    /// threads, then writes them sequentially into the container.
    pub fn write_text_blocks_parallel(&mut self, blocks: &[&StringTensor]) -> Result<()> {
        let codec = self.default_codec;
        type PreparedBlock = (Vec<u8>, u32, u32, u32, LuneCodec);
        let prepared: Result<Vec<PreparedBlock>> = blocks
            .par_iter()
            .map(|st| {
                let (offsets, payload) = st.try_to_gpu_buffers()?;
                let raw = pack_bytes_stream(&offsets, &payload);
                let raw_len = u32::try_from(raw.len()).map_err(|_| {
                    DataLoaderError::InvalidConfig("Lune raw block exceeds 4 GiB".into())
                })?;
                let (stored, actual_codec) = compress_block(&raw, codec)?;
                let crc = crc32_of(&stored);
                Ok((stored, raw_len, st.len() as u32, crc, actual_codec))
            })
            .collect();
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| DataLoaderError::InvalidConfig("LuneWriter already finished".into()))?;
        for (stored, raw_len, row_count, crc, actual_codec) in prepared? {
            let stored_len = u32::try_from(stored.len())
                .map_err(|_| DataLoaderError::InvalidConfig("Lune block exceeds 4 GiB".into()))?;
            writer.write_all(&stored).map_err(DataLoaderError::Io)?;
            self.index.push(LuneBlockIndex {
                block_offset: self.cur_offset,
                stored_len,
                raw_len,
                row_start: self.total_rows,
                row_count,
                crc32: crc,
                codec: actual_codec,
                modality: LuneModality::Text,
                flags: 0,
            });
            self.cur_offset += stored.len() as u64;
            self.total_rows += row_count as u64;
        }
        Ok(())
    }

    pub fn write_image_block(&mut self, images: &[&[u8]]) -> Result<()> {
        let mut offsets = Vec::with_capacity(images.len() + 1);
        let total_bytes: usize = images.iter().map(|b| b.len()).sum();
        let mut payload = Vec::with_capacity(total_bytes);
        offsets.push(0u32);
        let mut all_precompressed = !images.is_empty();
        for &img in images {
            if !is_precompressed_image(img) {
                all_precompressed = false;
            }
            payload.extend_from_slice(img);
            let off = u32::try_from(payload.len())
                .map_err(|_| DataLoaderError::InvalidConfig("Image block exceeds 4 GiB".into()))?;
            offsets.push(off);
        }
        let raw = pack_bytes_stream(&offsets, &payload);
        // Skip compression when images are already JPEG/PNG/WebP/GIF/AVIF.
        let eff_codec = if all_precompressed {
            LuneCodec::None
        } else {
            self.default_codec
        };
        self.write_encoded_block(&raw, images.len() as u32, LuneModality::Image, eff_codec, 0)
    }

    pub fn write_token_block(&mut self, flat_ids: &[u32], offsets: &[u32]) -> Result<()> {
        let n_rows = validate_token_offsets(offsets, flat_ids.len())?;
        let raw = pack_u32_stream(offsets, flat_ids);
        self.write_encoded_block(&raw, n_rows, LuneModality::Tokens, self.default_codec, 0)
    }

    pub fn write_token_block_u16(&mut self, flat_ids: &[u16], offsets: &[u32]) -> Result<()> {
        let n_rows = validate_token_offsets(offsets, flat_ids.len())?;
        let raw = pack_u16_stream(offsets, flat_ids);
        self.write_encoded_block(
            &raw,
            n_rows,
            LuneModality::Tokens,
            self.default_codec,
            LUNE_BLOCK_FLAG_TOKENS_U16,
        )
    }

    /// Writes a `uint16` token block directly from contiguous little-endian byte buffers.
    pub fn write_token_block_u16_bytes(
        &mut self,
        ids_le_bytes: &[u8],
        offsets_le_bytes: &[u8],
    ) -> Result<()> {
        if !ids_le_bytes.len().is_multiple_of(2) {
            return Err(DataLoaderError::InvalidConfig(
                "uint16 token byte buffer length must be a multiple of 2".into(),
            ));
        }
        let n_ids = ids_le_bytes.len() / 2;
        let n_rows = validate_token_offsets_bytes(offsets_le_bytes, n_ids)?;
        let raw = pack_token_bytes_stream(offsets_le_bytes, ids_le_bytes, n_ids)?;
        self.write_encoded_block(
            &raw,
            n_rows,
            LuneModality::Tokens,
            self.default_codec,
            LUNE_BLOCK_FLAG_TOKENS_U16,
        )
    }

    /// Writes a `uint32` token block directly from contiguous little-endian byte buffers.
    pub fn write_token_block_u32_bytes(
        &mut self,
        ids_le_bytes: &[u8],
        offsets_le_bytes: &[u8],
    ) -> Result<()> {
        if !ids_le_bytes.len().is_multiple_of(4) {
            return Err(DataLoaderError::InvalidConfig(
                "uint32 token byte buffer length must be a multiple of 4".into(),
            ));
        }
        let n_ids = ids_le_bytes.len() / 4;
        let n_rows = validate_token_offsets_bytes(offsets_le_bytes, n_ids)?;
        let raw = pack_token_bytes_stream(offsets_le_bytes, ids_le_bytes, n_ids)?;
        self.write_encoded_block(&raw, n_rows, LuneModality::Tokens, self.default_codec, 0)
    }

    pub fn write_multimodal_block(
        &mut self,
        texts: &StringTensor,
        images: &[&[u8]],
        token_ids: &[u32],
        token_offsets: &[u32],
    ) -> Result<()> {
        let tok_buf = if token_offsets.is_empty() {
            pack_u32_stream(&[0], &[])
        } else {
            validate_token_offsets(token_offsets, token_ids.len())?;
            pack_u32_stream(token_offsets, token_ids)
        };
        self.write_multimodal_block_with_tokens(texts, images, &tok_buf, token_offsets.len(), 0)
    }

    pub fn write_multimodal_block_u16(
        &mut self,
        texts: &StringTensor,
        images: &[&[u8]],
        token_ids: &[u16],
        token_offsets: &[u32],
    ) -> Result<()> {
        let tok_buf = if token_offsets.is_empty() {
            pack_u16_stream(&[0], &[])
        } else {
            validate_token_offsets(token_offsets, token_ids.len())?;
            pack_u16_stream(token_offsets, token_ids)
        };
        self.write_multimodal_block_with_tokens(
            texts,
            images,
            &tok_buf,
            token_offsets.len(),
            LUNE_BLOCK_FLAG_TOKENS_U16,
        )
    }

    fn write_multimodal_block_with_tokens(
        &mut self,
        texts: &StringTensor,
        images: &[&[u8]],
        tok_buf: &[u8],
        token_offsets_len: usize,
        flags: u16,
    ) -> Result<()> {
        let n_rows = texts.len();
        if (!images.is_empty() && images.len() != n_rows)
            || (token_offsets_len != 0 && token_offsets_len != n_rows + 1)
        {
            return Err(DataLoaderError::InvalidConfig(
                "Multimodal columns must share the same row count (or be empty)".into(),
            ));
        }
        let (t_off, t_pay) = texts.try_to_gpu_buffers()?;
        let text_buf = pack_bytes_stream(&t_off, &t_pay);

        let mut img_off = Vec::with_capacity(images.len() + 1);
        let mut img_pay = Vec::new();
        img_off.push(0u32);
        for &img in images {
            img_pay.extend_from_slice(img);
            img_off.push(img_pay.len() as u32);
        }
        let img_buf = pack_bytes_stream(&img_off, &img_pay);

        let mut raw = Vec::with_capacity(16 + text_buf.len() + img_buf.len() + tok_buf.len());
        raw.extend_from_slice(&(n_rows as u32).to_le_bytes());
        raw.extend_from_slice(&(text_buf.len() as u32).to_le_bytes());
        raw.extend_from_slice(&(img_buf.len() as u32).to_le_bytes());
        raw.extend_from_slice(&(tok_buf.len() as u32).to_le_bytes());
        raw.extend_from_slice(&text_buf);
        raw.extend_from_slice(&img_buf);
        raw.extend_from_slice(tok_buf);
        self.write_encoded_block(
            &raw,
            n_rows as u32,
            LuneModality::Multimodal,
            self.default_codec,
            flags,
        )
    }

    /// Writes uncompressed pre-decoded RGB images with `(width, height, label)` metadata.
    pub fn write_raw_rgb_block(
        &mut self,
        widths: &[u32],
        heights: &[u32],
        labels: &[i64],
        rgb_slices: &[&[u8]],
    ) -> Result<()> {
        let raw = pack_raw_rgb_stream(widths, heights, labels, rgb_slices)?;
        self.write_encoded_block(
            &raw,
            rgb_slices.len() as u32,
            LuneModality::RawRgbImage,
            LuneCodec::None,
            0,
        )
    }

    fn write_encoded_block(
        &mut self,
        raw: &[u8],
        row_count: u32,
        modality: LuneModality,
        codec: LuneCodec,
        flags: u16,
    ) -> Result<()> {
        if raw.len() > MAX_BLOCK_RAW_BYTES {
            return Err(DataLoaderError::InvalidConfig(format!(
                "Lune raw block ({} bytes) exceeds safety cap ({MAX_BLOCK_RAW_BYTES} bytes); split into smaller blocks",
                raw.len()
            )));
        }
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| DataLoaderError::InvalidConfig("LuneWriter already finished".into()))?;
        let (stored, actual_codec) = compress_block(raw, codec)?;
        let stored_len = u32::try_from(stored.len())
            .map_err(|_| DataLoaderError::InvalidConfig("Lune block exceeds 4 GiB".into()))?;
        let raw_len = u32::try_from(raw.len())
            .map_err(|_| DataLoaderError::InvalidConfig("Lune raw block exceeds 4 GiB".into()))?;
        let crc = crc32_of(&stored);
        writer.write_all(&stored).map_err(DataLoaderError::Io)?;
        self.index.push(LuneBlockIndex {
            block_offset: self.cur_offset,
            stored_len,
            raw_len,
            row_start: self.total_rows,
            row_count,
            crc32: crc,
            codec: actual_codec,
            modality,
            flags,
        });
        self.cur_offset += stored.len() as u64;
        self.total_rows += row_count as u64;
        Ok(())
    }

    /// Writes metadata, block index footer, and 64-byte CRC header, then atomically renames.
    pub fn finish(mut self) -> Result<u64> {
        let mut writer = self
            .writer
            .take()
            .ok_or_else(|| DataLoaderError::InvalidConfig("LuneWriter already finished".into()))?;

        let (meta_offset, meta_len) = if self.metadata.is_empty() {
            (0u64, 0u32)
        } else {
            let off = self.cur_offset;
            let len = u32::try_from(self.metadata.len())
                .map_err(|_| DataLoaderError::InvalidConfig("Metadata exceeds 4 GiB".into()))?;
            writer
                .write_all(&self.metadata)
                .map_err(DataLoaderError::Io)?;
            self.cur_offset += self.metadata.len() as u64;
            (off, len)
        };

        let index_offset = self.cur_offset;
        let mut idx_buf = Vec::with_capacity(self.index.len() * LUNE_INDEX_ENTRY_BYTES + 4);
        for entry in &self.index {
            idx_buf.extend_from_slice(&entry.block_offset.to_le_bytes());
            idx_buf.extend_from_slice(&entry.stored_len.to_le_bytes());
            idx_buf.extend_from_slice(&entry.raw_len.to_le_bytes());
            idx_buf.extend_from_slice(&entry.row_start.to_le_bytes());
            idx_buf.extend_from_slice(&entry.row_count.to_le_bytes());
            idx_buf.extend_from_slice(&entry.crc32.to_le_bytes());
            idx_buf.push(entry.codec as u8);
            idx_buf.push(entry.modality as u8);
            idx_buf.extend_from_slice(&entry.flags.to_le_bytes());
        }
        let footer_crc = crc32_of(&idx_buf);
        idx_buf.extend_from_slice(&footer_crc.to_le_bytes());
        writer.write_all(&idx_buf).map_err(DataLoaderError::Io)?;
        writer.flush().map_err(DataLoaderError::Io)?;

        let file = writer
            .into_inner()
            .map_err(|e| DataLoaderError::Io(e.into_error()))?;
        let hdr = encode_header(&LuneHeader {
            default_codec: self.default_codec,
            modality: self.modality,
            flags: 1,
            num_blocks: self.index.len() as u32,
            total_rows: self.total_rows,
            index_offset,
            metadata_offset: meta_offset,
            metadata_len: meta_len,
        });
        write_exact_at(&file, 0, &hdr)?;
        file.sync_all().map_err(DataLoaderError::Io)?;
        drop(file);

        if self.target_path.exists() {
            let _ = fs::remove_file(&self.target_path);
        }
        fs::rename(&self.tmp_path, &self.target_path).map_err(DataLoaderError::Io)?;
        Ok(self.total_rows)
    }
}

#[cfg(windows)]
fn write_exact_at(file: &File, mut offset: u64, mut buf: &[u8]) -> Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_write(buf, offset).map_err(DataLoaderError::Io)?;
        offset += n as u64;
        buf = &buf[n..];
    }
    Ok(())
}

#[cfg(unix)]
fn write_exact_at(file: &File, mut offset: u64, mut buf: &[u8]) -> Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.write_at(buf, offset).map_err(DataLoaderError::Io)?;
        offset += n as u64;
        buf = &buf[n..];
    }
    Ok(())
}

#[cfg(test)]
#[path = "lune_tests.rs"]
mod tests;
