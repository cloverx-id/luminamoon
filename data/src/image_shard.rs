use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use rayon::prelude::*;

use crate::error::{DataLoaderError, Result};
use crate::image_codec::{DEFAULT_MAX_IMAGE_PIXELS, choose_jpeg_scale, with_decoded_rgb};
use crate::image_ops::{ImageFilter, ResizeMode, resize_rgb_into};

const SHARD_MAGIC: &[u8; 8] = b"LMIS\x01\x00\x00\x00";
const ENTRY_BYTES: usize = 24;

#[derive(Clone, Copy, Debug)]
struct ShardEntry {
    offset: u64,
    width: u32,
    height: u32,
    label: i64,
}

/// Packs JPEG/PNG blobs once into a flat `LMIS` v1 binary vision shard (pre-resized to
/// `max_shorter` if `> 0`) so multi-epoch training skips JPEG Huffman decoding completely.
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
    let header_bytes = 16 + count * ENTRY_BYTES;
    let mut cur_off = header_bytes as u64;
    let mut entries = Vec::with_capacity(count);
    for (i, (w, h, buf)) in prepared.iter().enumerate() {
        entries.push(ShardEntry {
            offset: cur_off,
            width: *w,
            height: *h,
            label: labels[i],
        });
        cur_off = cur_off.checked_add(buf.len() as u64).ok_or_else(|| {
            DataLoaderError::InvalidConfig("Image shard offset overflow".to_owned())
        })?;
    }

    let target = Path::new(path);
    let tmp_path = format!("{path}.tmp");
    let write_res: Result<()> = (|| {
        let file = File::create(&tmp_path).map_err(|e| {
            DataLoaderError::InvalidConfig(format!("Failed to create shard '{tmp_path}': {e}"))
        })?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        w.write_all(SHARD_MAGIC)
            .and_then(|_| w.write_all(&(count as u64).to_le_bytes()))
            .map_err(|e| {
                DataLoaderError::InvalidConfig(format!("Shard header write failed: {e}"))
            })?;
        for e in &entries {
            let mut rec = [0u8; ENTRY_BYTES];
            rec[0..8].copy_from_slice(&e.offset.to_le_bytes());
            rec[8..12].copy_from_slice(&e.width.to_le_bytes());
            rec[12..16].copy_from_slice(&e.height.to_le_bytes());
            rec[16..24].copy_from_slice(&e.label.to_le_bytes());
            w.write_all(&rec).map_err(|err| {
                DataLoaderError::InvalidConfig(format!("Shard index write failed: {err}"))
            })?;
        }
        for (_, _, buf) in &prepared {
            w.write_all(buf).map_err(|err| {
                DataLoaderError::InvalidConfig(format!("Shard payload write failed: {err}"))
            })?;
        }
        w.flush()
            .and_then(|_| w.get_ref().sync_all())
            .map_err(|err| DataLoaderError::InvalidConfig(format!("Shard sync failed: {err}")))?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if target.exists() {
        let _ = fs::remove_file(target);
    }
    fs::rename(&tmp_path, target).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        DataLoaderError::InvalidConfig(format!("Failed to finalize shard '{path}': {e}"))
    })?;
    Ok(count)
}

/// Zero-JPEG-decode reader for packed `LMIS` v1 binary vision shards.
pub struct ImageShardReader {
    path: String,
    entries: Vec<ShardEntry>,
    in_memory: Option<Vec<u8>>,
}

impl ImageShardReader {
    pub fn open(path: &str, preload_ram: bool) -> Result<Self> {
        let mut file = File::open(path).map_err(|e| {
            DataLoaderError::InvalidConfig(format!("Failed to open shard '{path}': {e}"))
        })?;
        let mut hdr = [0u8; 16];
        file.read_exact(&mut hdr)
            .map_err(|e| DataLoaderError::InvalidConfig(format!("Invalid shard header: {e}")))?;
        if &hdr[0..8] != SHARD_MAGIC {
            return Err(DataLoaderError::InvalidConfig(
                "Invalid LMIS image shard magic header".to_owned(),
            ));
        }
        let count = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
        let idx_len = count
            .checked_mul(ENTRY_BYTES)
            .ok_or_else(|| DataLoaderError::InvalidConfig("Shard index overflow".to_owned()))?;
        let mut idx_buf = vec![0u8; idx_len];
        file.read_exact(&mut idx_buf)
            .map_err(|e| DataLoaderError::InvalidConfig(format!("Truncated shard index: {e}")))?;
        let mut entries = Vec::with_capacity(count);
        for chunk in idx_buf.as_chunks::<ENTRY_BYTES>().0 {
            entries.push(ShardEntry {
                offset: u64::from_le_bytes(chunk[0..8].try_into().unwrap()),
                width: u32::from_le_bytes(chunk[8..12].try_into().unwrap()),
                height: u32::from_le_bytes(chunk[12..16].try_into().unwrap()),
                label: i64::from_le_bytes(chunk[16..24].try_into().unwrap()),
            });
        }

        let in_memory = if preload_ram {
            file.seek(SeekFrom::Start(0))
                .map_err(|e| DataLoaderError::InvalidConfig(format!("Shard seek failed: {e}")))?;
            let mut full = Vec::new();
            file.read_to_end(&mut full).map_err(|e| {
                DataLoaderError::InvalidConfig(format!("Shard preload failed: {e}"))
            })?;
            Some(full)
        } else {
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
        let stride = (out_h as usize) * (out_w as usize) * 3;
        let expected = indices.len() * stride;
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
                    let mut f = File::open(path).map_err(|err| {
                        DataLoaderError::InvalidConfig(format!("Shard open failed: {err}"))
                    })?;
                    f.seek(SeekFrom::Start(e.offset)).map_err(|err| {
                        DataLoaderError::InvalidConfig(format!("Shard seek failed: {err}"))
                    })?;
                    let mut raw = vec![0u8; nbytes];
                    f.read_exact(&mut raw).map_err(|err| {
                        DataLoaderError::InvalidConfig(format!("Shard read failed: {err}"))
                    })?;
                    resize_rgb_into(
                        &raw, e.width, e.height, slot, out_w, out_h, mode, filter, slot_idx,
                    )
                })?;
        }
        let _ = DEFAULT_MAX_IMAGE_PIXELS;
        Ok(out_labels)
    }
}
