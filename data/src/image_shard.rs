use std::fs::File;

use rayon::prelude::*;

use crate::error::{DataLoaderError, Result};
use crate::image_codec::{DEFAULT_MAX_IMAGE_PIXELS, choose_jpeg_scale, with_decoded_rgb};
use crate::image_ops::{ImageFilter, ResizeMode, resize_rgb_into};
use crate::lune_codec::{LuneCodec, LuneModality};
use crate::lune_format::{LUNE_RAW_RGB_ENTRY_BYTES, LuneWriter};
use crate::lune_reader::{LuneReader, read_exact_at};

/// Target uncompressed pixel chunk size per `RawRgbImage` block inside `.lune` (64 MiB).
const TARGET_RAW_RGB_BLOCK_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
struct ShardEntry {
    offset: u64,
    width: u32,
    height: u32,
    label: i64,
}

/// Packs JPEG/PNG/WebP/BMP blobs once into a `.lune` (`raw_rgb`) binary vision shard
/// (pre-resized to `max_shorter` if `> 0`) so multi-epoch training skips image decoding.
pub fn pack_image_shard(
    path: &str,
    blobs: &[&[u8]],
    labels: &[i64],
    max_shorter: u32,
    filter: ImageFilter,
    max_pixels: usize,
) -> Result<usize> {
    if blobs.len() != labels.len() {
        return Err(DataLoaderError::InvalidConfig(format!(
            "blobs length ({}) must match labels length ({})",
            blobs.len(),
            labels.len()
        )));
    }

    // Parallel decode + optional shorter-edge downscale once at pack time.
    let prepared: Vec<(u32, u32, Vec<u8>)> = blobs
        .par_iter()
        .enumerate()
        .map(|(idx, blob)| {
            with_decoded_rgb(
                blob,
                max_pixels,
                |ow, oh| {
                    if max_shorter > 0 {
                        let min_s = ow.min(oh);
                        if min_s > max_shorter {
                            let scale = (max_shorter as f64) / (min_s as f64);
                            let tw = ((ow as f64) * scale).round().max(1.0) as u32;
                            let th = ((oh as f64) * scale).round().max(1.0) as u32;
                            return choose_jpeg_scale(ow as f64, oh as f64, tw, th);
                        }
                    }
                    None
                },
                |_ow, _oh, dw, dh, rgb| {
                    if max_shorter > 0 && dw.min(dh) > max_shorter {
                        let scale = (max_shorter as f64) / (dw.min(dh) as f64);
                        let tw = ((dw as f64) * scale).round().max(1.0) as u32;
                        let th = ((dh as f64) * scale).round().max(1.0) as u32;
                        let mut dst = vec![0u8; (tw as usize) * (th as usize) * 3];
                        resize_rgb_into(
                            rgb,
                            dw,
                            dh,
                            &mut dst,
                            tw,
                            th,
                            ResizeMode::Resize,
                            filter,
                            idx,
                        )?;
                        Ok((tw, th, dst))
                    } else {
                        Ok((dw, dh, rgb.to_vec()))
                    }
                },
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let count = prepared.len();
    let mut writer = LuneWriter::create(path, LuneModality::RawRgbImage, LuneCodec::None, None)?;

    let mut chunk_w: Vec<u32> = Vec::new();
    let mut chunk_h: Vec<u32> = Vec::new();
    let mut chunk_l: Vec<i64> = Vec::new();
    let mut chunk_slices: Vec<&[u8]> = Vec::new();
    let mut chunk_bytes: usize = 4;

    for (i, (w, h, buf)) in prepared.iter().enumerate() {
        let item_bytes = buf.len().saturating_add(LUNE_RAW_RGB_ENTRY_BYTES);
        if !chunk_slices.is_empty()
            && chunk_bytes.saturating_add(item_bytes) > TARGET_RAW_RGB_BLOCK_BYTES
        {
            writer.write_raw_rgb_block(&chunk_w, &chunk_h, &chunk_l, &chunk_slices)?;
            chunk_w.clear();
            chunk_h.clear();
            chunk_l.clear();
            chunk_slices.clear();
            chunk_bytes = 4;
        }
        chunk_w.push(*w);
        chunk_h.push(*h);
        chunk_l.push(labels[i]);
        chunk_slices.push(buf.as_slice());
        chunk_bytes = chunk_bytes.saturating_add(item_bytes);
    }
    if !chunk_slices.is_empty() {
        writer.write_raw_rgb_block(&chunk_w, &chunk_h, &chunk_l, &chunk_slices)?;
    }
    writer.finish()?;
    Ok(count)
}

/// Zero-JPEG-decode reader for `.lune` (`raw_rgb`) vision shards.
pub struct ImageShardReader {
    path: String,
    entries: Vec<ShardEntry>,
    in_memory: Option<Vec<u8>>,
}

impl ImageShardReader {
    pub fn open(path: &str, preload_ram: bool) -> Result<Self> {
        let reader = LuneReader::open(path)?;
        if reader.header().modality != LuneModality::RawRgbImage {
            return Err(DataLoaderError::InvalidConfig(format!(
                "Expected a .lune file with 'raw_rgb' modality, got '{}'",
                reader.header().modality.as_str()
            )));
        }

        let total_rows = usize::try_from(reader.total_rows())
            .map_err(|_| DataLoaderError::InvalidConfig("Shard row count overflow".to_owned()))?;
        let mut entries = Vec::with_capacity(total_rows);

        let in_memory = if preload_ram {
            let mut full = Vec::new();
            for bi in 0..reader.num_blocks() {
                let blk = reader.read_raw_rgb_block(bi)?;
                let base_off = full.len() as u64;
                for e in blk.entries {
                    let offset = base_off.checked_add(e.offset).ok_or_else(|| {
                        DataLoaderError::InvalidConfig("Shard RAM offset overflow".to_owned())
                    })?;
                    entries.push(ShardEntry {
                        offset,
                        width: e.width,
                        height: e.height,
                        label: e.label,
                    });
                }
                full.extend_from_slice(&blk.payload);
            }
            Some(full)
        } else {
            let file = File::open(path).map_err(DataLoaderError::Io)?;
            for bi in 0..reader.num_blocks() {
                let info = reader.block_info(bi).ok_or_else(|| {
                    DataLoaderError::InvalidConfig("Missing Lune block index entry".to_owned())
                })?;
                if info.codec != LuneCodec::None || info.modality != LuneModality::RawRgbImage {
                    return Err(DataLoaderError::InvalidConfig(
                        "Disk-backed ImageShardReader requires uncompressed raw_rgb Lune blocks"
                            .to_owned(),
                    ));
                }
                if info.stored_len < 4 {
                    return Err(DataLoaderError::InvalidConfig(
                        "Truncated raw_rgb Lune block".to_owned(),
                    ));
                }
                let mut count_buf = [0u8; 4];
                read_exact_at(&file, info.block_offset, &mut count_buf)?;
                let n = u32::from_le_bytes(count_buf) as usize;
                let table_bytes = n
                    .checked_mul(LUNE_RAW_RGB_ENTRY_BYTES)
                    .ok_or_else(|| DataLoaderError::InvalidConfig("Shard table overflow".into()))?;
                let payload_rel = 4usize
                    .checked_add(table_bytes)
                    .ok_or_else(|| DataLoaderError::InvalidConfig("Shard table overflow".into()))?;
                if payload_rel > info.stored_len as usize {
                    return Err(DataLoaderError::InvalidConfig(
                        "Truncated raw_rgb Lune block table".to_owned(),
                    ));
                }
                let payload_len = (info.stored_len as usize) - payload_rel;
                let mut table_buf = vec![0u8; table_bytes];
                read_exact_at(&file, info.block_offset + 4, &mut table_buf)?;
                let payload_file_off = info
                    .block_offset
                    .checked_add(payload_rel as u64)
                    .ok_or_else(|| {
                        DataLoaderError::InvalidConfig("Shard offset overflow".into())
                    })?;
                for chunk in table_buf.as_chunks::<LUNE_RAW_RGB_ENTRY_BYTES>().0 {
                    let rel_off = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
                    let width = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
                    let height = u32::from_le_bytes(chunk[12..16].try_into().unwrap());
                    let label = i64::from_le_bytes(chunk[16..24].try_into().unwrap());
                    let nbytes = (width as usize)
                        .checked_mul(height as usize)
                        .and_then(|v| v.checked_mul(3))
                        .ok_or_else(|| {
                            DataLoaderError::InvalidConfig("Shard image dimensions overflow".into())
                        })?;
                    let rel_usize = usize::try_from(rel_off).map_err(|_| {
                        DataLoaderError::InvalidConfig("Shard entry offset overflow".into())
                    })?;
                    if rel_usize
                        .checked_add(nbytes)
                        .is_none_or(|end| end > payload_len)
                    {
                        return Err(DataLoaderError::InvalidConfig(
                            "Shard image slice out of block bounds".to_owned(),
                        ));
                    }
                    let file_off = payload_file_off.checked_add(rel_off).ok_or_else(|| {
                        DataLoaderError::InvalidConfig("Shard file offset overflow".into())
                    })?;
                    entries.push(ShardEntry {
                        offset: file_off,
                        width,
                        height,
                        label,
                    });
                }
            }
            None
        };

        Ok(Self {
            path: path.to_owned(),
            entries,
            in_memory,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn labels(&self) -> Vec<i64> {
        self.entries.iter().map(|e| e.label).collect()
    }

    /// Reads and crops/resizes selected indices directly into a caller-allocated `[B, out_h, out_w, 3]`
    /// `uint8` buffer with zero JPEG decoding, returning the matching batch labels.
    pub fn read_resize_into_slice(
        &self,
        indices: &[usize],
        dst: &mut [u8],
        out_h: u32,
        out_w: u32,
        mode: ResizeMode,
        filter: ImageFilter,
    ) -> Result<Vec<i64>> {
        if out_h == 0 || out_w == 0 {
            return Err(DataLoaderError::InvalidConfig(
                "Output height and width must be positive".to_owned(),
            ));
        }
        let stride = (out_h as usize)
            .checked_mul(out_w as usize)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| DataLoaderError::InvalidConfig("Output dimensions overflow".into()))?;
        let expected = indices
            .len()
            .checked_mul(stride)
            .ok_or_else(|| DataLoaderError::InvalidConfig("Batch buffer size overflow".into()))?;
        if dst.len() != expected {
            return Err(DataLoaderError::InvalidConfig(format!(
                "Shard destination length mismatch: got {}, expected {expected}",
                dst.len()
            )));
        }
        let mut out_labels = Vec::with_capacity(indices.len());
        for &idx in indices {
            let e = self.entries.get(idx).ok_or_else(|| {
                DataLoaderError::InvalidConfig(format!(
                    "Shard index {idx} out of range (len={})",
                    self.entries.len()
                ))
            })?;
            out_labels.push(e.label);
        }
        if indices.is_empty() {
            return Ok(out_labels);
        }

        if let Some(mem) = &self.in_memory {
            dst.par_chunks_exact_mut(stride)
                .enumerate()
                .try_for_each(|(slot_idx, slot)| {
                    let e = self.entries[indices[slot_idx]];
                    let nbytes = (e.width as usize) * (e.height as usize) * 3;
                    let start = e.offset as usize;
                    let src = mem.get(start..start + nbytes).ok_or_else(|| {
                        DataLoaderError::InvalidConfig("Shard payload out of bounds".to_owned())
                    })?;
                    resize_rgb_into(
                        src, e.width, e.height, slot, out_w, out_h, mode, filter, slot_idx,
                    )
                })?;
        } else {
            let path = &self.path;
            dst.par_chunks_exact_mut(stride)
                .enumerate()
                .try_for_each(|(slot_idx, slot)| {
                    let e = self.entries[indices[slot_idx]];
                    let nbytes = (e.width as usize) * (e.height as usize) * 3;
                    let f = File::open(path).map_err(|err| {
                        DataLoaderError::InvalidConfig(format!("Shard open failed: {err}"))
                    })?;
                    let mut raw = vec![0u8; nbytes];
                    read_exact_at(&f, e.offset, &mut raw)?;
                    resize_rgb_into(
                        &raw, e.width, e.height, slot, out_w, out_h, mode, filter, slot_idx,
                    )
                })?;
        }
        let _ = DEFAULT_MAX_IMAGE_PIXELS;
        Ok(out_labels)
    }
}
