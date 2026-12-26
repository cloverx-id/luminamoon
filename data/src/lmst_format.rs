//! Seekable block-compressed multimodal binary container (`LMST` v1).
//!
//! Files carry an 8-byte magic header (`LMST\x01\x00\x00\x00`) with CRC32 integrity
//! checks so `.st`, `.stringtensor`, or renamed files are identified by header bytes
//! rather than filename extension. Supports `Text` (`StringTensor`), `Image` (auto-skipping
//! compression on pre-compressed JPEG/PNG/WebP), `Tokens`, and `Multimodal` blocks with
//! O(1) lock-free positional random-access reads.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crc32fast::Hasher as Crc32;
use rayon::prelude::*;

use crate::error::{DataLoaderError, Result};
use crate::lmst_codec::{LmstCodec, LmstModality, compress_block, is_precompressed_image};
use crate::string_tensor::StringTensor;

pub const LMST_MAGIC: [u8; 8] = *b"LMST\x01\x00\x00\x00";
pub const LMST_HEADER_BYTES: usize = 64;
pub const LMST_INDEX_ENTRY_BYTES: usize = 36;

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
}

/// Decoded multimodal block containing optional text, image bytes, and token IDs.
#[derive(Clone, Debug)]
pub struct LmstMultimodalBlock {
    pub texts: StringTensor,
    pub images: Vec<Vec<u8>>,
    pub token_ids: Vec<u32>,
    pub token_offsets: Vec<u32>,
}

/// Atomic crash-safe writer for `.st` / `.stringtensor` LMST files.
pub struct LmstWriter {
    target_path: PathBuf,
    tmp_path: PathBuf,
    writer: Option<BufWriter<File>>,
    default_codec: LmstCodec,
    modality: LmstModality,
    metadata: Vec<u8>,
    index: Vec<LmstBlockIndex>,
    cur_offset: u64,
    total_rows: u64,
}

impl LmstWriter {
    pub fn create<P: AsRef<Path>>(
        path: P,
        modality: LmstModality,
        codec: LmstCodec,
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
                .unwrap_or("lmst")
        );
        let tmp_path = target_path.with_file_name(tmp_name);
        let file = File::create(&tmp_path).map_err(DataLoaderError::Io)?;
        let mut writer = BufWriter::with_capacity(256 * 1024, file);
        // Reserve 64-byte header placeholder; overwritten atomically on finish().
        writer
            .write_all(&[0u8; LMST_HEADER_BYTES])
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
            cur_offset: LMST_HEADER_BYTES as u64,
            total_rows: 0,
        })
    }

    pub fn write_text_block(&mut self, st: &StringTensor) -> Result<()> {
        let (offsets, payload) = st.try_to_gpu_buffers()?;
        let n_rows = st.len() as u32;
        let raw = pack_bytes_stream(&offsets, &payload);
        self.write_encoded_block(&raw, n_rows, LmstModality::Text, self.default_codec)
    }

    pub fn write_text_slice(&mut self, texts: &[&str]) -> Result<()> {
        let st = StringTensor::try_from_str_slice(texts)?;
        self.write_text_block(&st)
    }

    /// Compresses and CRC32-hashes multiple `StringTensor` blocks in parallel across Rayon
    /// threads, then writes them sequentially into the container.
    pub fn write_text_blocks_parallel(&mut self, blocks: &[&StringTensor]) -> Result<()> {
        let codec = self.default_codec;
        type PreparedBlock = (Vec<u8>, u32, u32, u32, LmstCodec);
        let prepared: Result<Vec<PreparedBlock>> = blocks
            .par_iter()
            .map(|st| {
                let (offsets, payload) = st.try_to_gpu_buffers()?;
                let raw = pack_bytes_stream(&offsets, &payload);
                let raw_len = u32::try_from(raw.len()).map_err(|_| {
                    DataLoaderError::InvalidConfig("LMST raw block exceeds 4 GiB".into())
                })?;
                let (stored, actual_codec) = compress_block(&raw, codec)?;
                let crc = crc32_of(&stored);
                Ok((stored, raw_len, st.len() as u32, crc, actual_codec))
            })
            .collect();
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| DataLoaderError::InvalidConfig("LMSTWriter already closed".into()))?;
        for (stored, raw_len, row_count, crc, actual_codec) in prepared? {
            let stored_len = u32::try_from(stored.len())
                .map_err(|_| DataLoaderError::InvalidConfig("LMST block exceeds 4 GiB".into()))?;
            writer.write_all(&stored).map_err(DataLoaderError::Io)?;
            self.index.push(LmstBlockIndex {
                block_offset: self.cur_offset,
                stored_len,
                raw_len,
                row_start: self.total_rows,
                row_count,
                crc32: crc,
                codec: actual_codec,
                modality: LmstModality::Text,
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
        // Skip pointless CPU compression when images are already JPEG/PNG/WebP/GIF/AVIF.
        let eff_codec = if all_precompressed {
            LmstCodec::None
        } else {
            self.default_codec
        };
        self.write_encoded_block(&raw, images.len() as u32, LmstModality::Image, eff_codec)
    }

    pub fn write_token_block(&mut self, flat_ids: &[u32], offsets: &[u32]) -> Result<()> {
        if offsets.is_empty() {
            return Err(DataLoaderError::InvalidConfig(
                "Token block offsets must have length n_rows + 1".into(),
            ));
        }
        let n_rows = (offsets.len() - 1) as u32;
        let raw = pack_u32_stream(offsets, flat_ids);
        self.write_encoded_block(&raw, n_rows, LmstModality::Tokens, self.default_codec)
    }

    pub fn write_multimodal_block(
        &mut self,
        texts: &StringTensor,
        images: &[&[u8]],
        token_ids: &[u32],
        token_offsets: &[u32],
    ) -> Result<()> {
        let n_rows = texts.len();
        if (!images.is_empty() && images.len() != n_rows)
            || (!token_offsets.is_empty() && token_offsets.len() != n_rows + 1)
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
        let tok_buf = if token_offsets.is_empty() {
            pack_u32_stream(&[0], &[])
        } else {
            pack_u32_stream(token_offsets, token_ids)
        };

        let mut raw = Vec::with_capacity(16 + text_buf.len() + img_buf.len() + tok_buf.len());
        raw.extend_from_slice(&(n_rows as u32).to_le_bytes());
        raw.extend_from_slice(&(text_buf.len() as u32).to_le_bytes());
        raw.extend_from_slice(&(img_buf.len() as u32).to_le_bytes());
        raw.extend_from_slice(&(tok_buf.len() as u32).to_le_bytes());
        raw.extend_from_slice(&text_buf);
        raw.extend_from_slice(&img_buf);
        raw.extend_from_slice(&tok_buf);
        self.write_encoded_block(
            &raw,
            n_rows as u32,
            LmstModality::Multimodal,
            self.default_codec,
        )
    }

    fn write_encoded_block(
        &mut self,
        raw: &[u8],
        row_count: u32,
        modality: LmstModality,
        codec: LmstCodec,
    ) -> Result<()> {
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| DataLoaderError::InvalidConfig("LMSTWriter already closed".into()))?;
        let (stored, actual_codec) = compress_block(raw, codec)?;
        let stored_len = u32::try_from(stored.len())
            .map_err(|_| DataLoaderError::InvalidConfig("LMST block exceeds 4 GiB".into()))?;
        let raw_len = u32::try_from(raw.len())
            .map_err(|_| DataLoaderError::InvalidConfig("LMST raw block exceeds 4 GiB".into()))?;
        let crc = crc32_of(&stored);
        writer.write_all(&stored).map_err(DataLoaderError::Io)?;
        self.index.push(LmstBlockIndex {
            block_offset: self.cur_offset,
            stored_len,
            raw_len,
            row_start: self.total_rows,
            row_count,
            crc32: crc,
            codec: actual_codec,
            modality,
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
            .ok_or_else(|| DataLoaderError::InvalidConfig("LMSTWriter already finished".into()))?;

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
        let mut idx_buf = Vec::with_capacity(self.index.len() * LMST_INDEX_ENTRY_BYTES + 4);
        for entry in &self.index {
            idx_buf.extend_from_slice(&entry.block_offset.to_le_bytes());
            idx_buf.extend_from_slice(&entry.stored_len.to_le_bytes());
            idx_buf.extend_from_slice(&entry.raw_len.to_le_bytes());
            idx_buf.extend_from_slice(&entry.row_start.to_le_bytes());
            idx_buf.extend_from_slice(&entry.row_count.to_le_bytes());
            idx_buf.extend_from_slice(&entry.crc32.to_le_bytes());
            idx_buf.push(entry.codec as u8);
            idx_buf.push(entry.modality as u8);
            idx_buf.extend_from_slice(&0u16.to_le_bytes());
        }
        let footer_crc = crc32_of(&idx_buf);
        idx_buf.extend_from_slice(&footer_crc.to_le_bytes());
        writer.write_all(&idx_buf).map_err(DataLoaderError::Io)?;
        writer.flush().map_err(DataLoaderError::Io)?;

        let file = writer
            .into_inner()
            .map_err(|e| DataLoaderError::Io(e.into_error()))?;
        let hdr = encode_header(&LmstHeader {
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

pub(crate) fn crc32_of(data: &[u8]) -> u32 {
    let mut h = Crc32::new();
    h.update(data);
    h.finalize()
}

fn encode_header(h: &LmstHeader) -> [u8; LMST_HEADER_BYTES] {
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

fn pack_bytes_stream(offsets: &[u32], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + offsets.len() * 4 + payload.len());
    out.extend_from_slice(&(offsets.len() as u32).to_le_bytes());
    for &o in offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(payload);
    out
}

fn pack_u32_stream(offsets: &[u32], ids: &[u32]) -> Vec<u8> {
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
#[path = "lmst_tests.rs"]
mod tests;
