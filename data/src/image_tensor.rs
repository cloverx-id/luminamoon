use std::fs;
use std::sync::Arc;

use rayon::prelude::*;

use crate::error::{DataLoaderError, Result};
use crate::image_codec::decode_rgb;
use crate::image_ops::{
    ImageFilter, ResizeMode, compute_dhash_rgb, decode_and_resize_one, resize_rgb_into,
};

pub use crate::image_codec::{
    DEFAULT_MAX_IMAGE_DIM, DEFAULT_MAX_IMAGE_PIXELS, ImageFormat, ImageHeaderInfo, inspect_header,
};
pub use crate::image_ops::{dhash_blobs_batch, dhash_hamming_distance, filter_image_headers_batch};

/// Per-image descriptor inside a contiguous [`ImageTensor`] byte pool.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageMeta {
    pub offset: u64,
    pub width: u32,
    pub height: u32,
    pub channels: u8,
}

/// Contiguous Rust-owned batch of RGB `uint8` images supporting both uniform `[B, H, W, 3]`
/// and variable-resolution (ragged) layouts without per-image Python objects.
#[derive(Clone, Debug)]
pub struct ImageTensor {
    data: Arc<Vec<u8>>,
    metas: Vec<ImageMeta>,
    uniform_shape: Option<(u32, u32, u8)>,
}

fn checked_stride_and_total(batch: usize, out_h: u32, out_w: u32) -> Result<(usize, usize)> {
    if out_h == 0 || out_w == 0 {
        return Err(DataLoaderError::InvalidConfig(
            "Output height and width must be positive".to_owned(),
        ));
    }
    let stride = (out_h as usize)
        .checked_mul(out_w as usize)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| DataLoaderError::InvalidConfig("Output stride overflow".to_owned()))?;
    let total = batch
        .checked_mul(stride)
        .ok_or_else(|| DataLoaderError::InvalidConfig("Output buffer overflow".to_owned()))?;
    Ok((stride, total))
}

impl ImageTensor {
    pub fn empty() -> Self {
        Self {
            data: Arc::new(Vec::new()),
            metas: Vec::new(),
            uniform_shape: None,
        }
    }

    pub fn from_uniform_rgb(data: Vec<u8>, batch: usize, height: u32, width: u32) -> Result<Self> {
        let (stride, expected) = checked_stride_and_total(batch, height, width)?;
        if data.len() != expected {
            return Err(DataLoaderError::InvalidConfig(format!(
                "Uniform buffer size mismatch: got {}, expected {expected}",
                data.len()
            )));
        }
        let metas = (0..batch)
            .map(|i| ImageMeta {
                offset: (i * stride) as u64,
                width,
                height,
                channels: 3,
            })
            .collect();
        Ok(Self {
            data: Arc::new(data),
            metas,
            uniform_shape: if batch > 0 {
                Some((height, width, 3))
            } else {
                None
            },
        })
    }

    /// Decodes a batch of raw JPEG/PNG blobs into a ragged (or uniform) [`ImageTensor`] in parallel.
    pub fn decode_batch(blobs: &[&[u8]], max_pixels: usize) -> Result<Self> {
        if blobs.is_empty() {
            return Ok(Self::empty());
        }
        let decoded: Vec<(u32, u32, Vec<u8>)> = blobs
            .par_iter()
            .map(|b| decode_rgb(b, max_pixels))
            .collect::<Result<Vec<_>>>()?;

        let mut total_bytes = 0usize;
        let mut uniform: Option<(u32, u32, u8)> = Some((decoded[0].1, decoded[0].0, 3));
        for (w, h, buf) in &decoded {
            total_bytes = total_bytes.checked_add(buf.len()).ok_or_else(|| {
                DataLoaderError::InvalidConfig("Batch byte length overflow".to_owned())
            })?;
            if let Some((uh, uw, _)) = uniform
                && (*h != uh || *w != uw)
            {
                uniform = None;
            }
        }

        let mut data = Vec::with_capacity(total_bytes);
        let mut metas = Vec::with_capacity(decoded.len());
        for (w, h, buf) in decoded {
            let offset = data.len() as u64;
            data.extend_from_slice(&buf);
            metas.push(ImageMeta {
                offset,
                width: w,
                height: h,
                channels: 3,
            });
        }
        Ok(Self {
            data: Arc::new(data),
            metas,
            uniform_shape: uniform,
        })
    }

    /// Fused Rayon decode + crop/resize directly into a caller-supplied contiguous `[B, out_h, out_w, 3]` slice.
    pub fn decode_resize_into_slice(
        blobs: &[&[u8]],
        dst: &mut [u8],
        out_h: u32,
        out_w: u32,
        mode: ResizeMode,
        filter: ImageFilter,
        max_pixels: usize,
    ) -> Result<()> {
        let (stride, expected) = checked_stride_and_total(blobs.len(), out_h, out_w)?;
        if dst.len() != expected {
            return Err(DataLoaderError::InvalidConfig(format!(
                "Destination buffer length mismatch: got {}, expected {expected}",
                dst.len()
            )));
        }
        if blobs.is_empty() {
            return Ok(());
        }
        dst.par_chunks_exact_mut(stride)
            .enumerate()
            .try_for_each(|(idx, slot)| {
                decode_and_resize_one(
                    blobs[idx], slot, out_w, out_h, mode, filter, max_pixels, idx,
                )
            })
    }

    pub fn decode_resize_batch(
        blobs: &[&[u8]],
        out_h: u32,
        out_w: u32,
        mode: ResizeMode,
        filter: ImageFilter,
        max_pixels: usize,
    ) -> Result<Self> {
        let (_, total) = checked_stride_and_total(blobs.len(), out_h, out_w)?;
        let mut buf = vec![0u8; total];
        Self::decode_resize_into_slice(blobs, &mut buf, out_h, out_w, mode, filter, max_pixels)?;
        Self::from_uniform_rgb(buf, blobs.len(), out_h, out_w)
    }

    pub fn decode_resize_files_into_slice(
        paths: &[String],
        dst: &mut [u8],
        out_h: u32,
        out_w: u32,
        mode: ResizeMode,
        filter: ImageFilter,
        max_pixels: usize,
    ) -> Result<()> {
        let (stride, expected) = checked_stride_and_total(paths.len(), out_h, out_w)?;
        if dst.len() != expected {
            return Err(DataLoaderError::InvalidConfig(format!(
                "Destination buffer length mismatch: got {}, expected {expected}",
                dst.len()
            )));
        }
        if paths.is_empty() {
            return Ok(());
        }
        dst.par_chunks_exact_mut(stride)
            .enumerate()
            .try_for_each(|(idx, slot)| {
                let bytes = fs::read(&paths[idx]).map_err(|e| {
                    DataLoaderError::InvalidConfig(format!(
                        "Failed to read image file '{}': {e}",
                        paths[idx]
                    ))
                })?;
                decode_and_resize_one(&bytes, slot, out_w, out_h, mode, filter, max_pixels, idx)
            })
    }

    pub fn decode_resize_files(
        paths: &[String],
        out_h: u32,
        out_w: u32,
        mode: ResizeMode,
        filter: ImageFilter,
        max_pixels: usize,
    ) -> Result<Self> {
        let (_, total) = checked_stride_and_total(paths.len(), out_h, out_w)?;
        let mut buf = vec![0u8; total];
        Self::decode_resize_files_into_slice(
            paths, &mut buf, out_h, out_w, mode, filter, max_pixels,
        )?;
        Self::from_uniform_rgb(buf, paths.len(), out_h, out_w)
    }

    pub fn resize_batch(
        &self,
        out_h: u32,
        out_w: u32,
        mode: ResizeMode,
        filter: ImageFilter,
    ) -> Result<Self> {
        let (stride, total) = checked_stride_and_total(self.metas.len(), out_h, out_w)?;
        let mut buf = vec![0u8; total];
        if !self.metas.is_empty() {
            buf.par_chunks_exact_mut(stride)
                .enumerate()
                .try_for_each(|(idx, slot)| {
                    let meta = self.metas[idx];
                    let src = self.image_bytes(idx).ok_or_else(|| {
                        DataLoaderError::InvalidConfig("Image slice out of bounds".to_owned())
                    })?;
                    resize_rgb_into(
                        src,
                        meta.width,
                        meta.height,
                        slot,
                        out_w,
                        out_h,
                        mode,
                        filter,
                        idx,
                    )
                })?;
        }
        Self::from_uniform_rgb(buf, self.metas.len(), out_h, out_w)
    }

    pub fn dhash_batch(&self) -> Result<Vec<u64>> {
        (0..self.metas.len())
            .into_par_iter()
            .map(|idx| {
                let meta = self.metas[idx];
                let src = self.image_bytes(idx).ok_or_else(|| {
                    DataLoaderError::InvalidConfig("Image slice out of bounds".to_owned())
                })?;
                compute_dhash_rgb(src, meta.width, meta.height)
            })
            .collect()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.metas.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.metas.is_empty()
    }

    #[inline]
    pub fn nbytes(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_uniform(&self) -> bool {
        self.uniform_shape.is_some()
    }

    #[inline]
    pub fn uniform_shape(&self) -> Option<(usize, u32, u32, u8)> {
        self.uniform_shape
            .map(|(h, w, c)| (self.metas.len(), h, w, c))
    }

    #[inline]
    pub fn shapes(&self) -> Vec<(u32, u32, u8)> {
        self.metas
            .iter()
            .map(|m| (m.height, m.width, m.channels))
            .collect()
    }

    #[inline]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    #[inline]
    pub fn data_ptr(&self) -> usize {
        self.data.as_ptr() as usize
    }

    #[inline]
    pub fn image_bytes(&self, index: usize) -> Option<&[u8]> {
        let meta = *self.metas.get(index)?;
        let len = (meta.width as usize)
            .checked_mul(meta.height as usize)?
            .checked_mul(meta.channels as usize)?;
        let start = meta.offset as usize;
        self.data.get(start..start.checked_add(len)?)
    }
}
