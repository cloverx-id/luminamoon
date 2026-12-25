use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::image_tensor::{
    DEFAULT_MAX_IMAGE_PIXELS, dhash_blobs_batch, dhash_hamming_distance,
    filter_image_headers_batch, inspect_header,
};

use super::image::extract_blobs;
use super::to_py_err;

#[pyfunction]
pub fn inspect_image_headers(
    py: Python<'_>,
    blobs: &Bound<'_, PyAny>,
) -> PyResult<Vec<(bool, u32, u32, &'static str)>> {
    let owned = extract_blobs(blobs)?;
    Ok(py.detach(|| {
        owned
            .iter()
            .map(|b| {
                let info = inspect_header(b.as_slice());
                (info.valid, info.width, info.height, info.format.as_str())
            })
            .collect()
    }))
}

#[pyfunction]
#[pyo3(signature = (blobs, min_width = 1, min_height = 1, max_width = 0, max_height = 0, min_aspect = 0.0, max_aspect = 0.0))]
pub fn filter_image_headers(
    py: Python<'_>,
    blobs: &Bound<'_, PyAny>,
    min_width: u32,
    min_height: u32,
    max_width: u32,
    max_height: u32,
    min_aspect: f64,
    max_aspect: f64,
) -> PyResult<Vec<bool>> {
    let owned = extract_blobs(blobs)?;
    Ok(py.detach(|| {
        let refs: Vec<&[u8]> = owned.iter().map(|v| v.as_slice()).collect();
        filter_image_headers_batch(
            &refs, min_width, min_height, max_width, max_height, min_aspect, max_aspect,
        )
    }))
}

#[pyfunction]
#[pyo3(signature = (blobs, max_pixels = DEFAULT_MAX_IMAGE_PIXELS))]
pub fn dhash_image_blobs(
    py: Python<'_>,
    blobs: &Bound<'_, PyAny>,
    max_pixels: usize,
) -> PyResult<Vec<u64>> {
    let owned = extract_blobs(blobs)?;
    py.detach(|| {
        let refs: Vec<&[u8]> = owned.iter().map(|v| v.as_slice()).collect();
        dhash_blobs_batch(&refs, max_pixels)
    })
    .map_err(to_py_err)
}

#[pyfunction]
pub fn dhash_hamming(a: u64, b: u64) -> u32 {
    dhash_hamming_distance(a, b)
}

#[pyfunction]
#[pyo3(signature = (src_ptr, src_len, dst_ptr, dst_len, flip_ptr, flip_len, batch, height, width, scale0, scale1, scale2, bias0, bias1, bias2, out_mode, patch_size, out_dtype))]
#[allow(clippy::too_many_arguments)]
pub fn fused_image_preprocess_cpu(
    py: Python<'_>,
    src_ptr: usize,
    src_len: usize,
    dst_ptr: usize,
    dst_len: usize,
    flip_ptr: usize,
    flip_len: usize,
    batch: usize,
    height: usize,
    width: usize,
    scale0: f32,
    scale1: f32,
    scale2: f32,
    bias0: f32,
    bias1: f32,
    bias2: f32,
    out_mode: u8,
    patch_size: usize,
    out_dtype: u8,
) -> PyResult<()> {
    if src_len == 0 || dst_len == 0 {
        return Ok(());
    }
    if src_ptr == 0 || dst_ptr == 0 {
        return Err(PyValueError::new_err("src_ptr and dst_ptr must not be null"));
    }
    if flip_len > 0 && flip_ptr == 0 {
        return Err(PyValueError::new_err("flip_ptr must not be null when flip_len > 0"));
    }
    py.detach(|| {
        // SAFETY: Caller holds live contiguous tensors for the duration of this call.
        let src = unsafe { std::slice::from_raw_parts(src_ptr as *const u8, src_len) };
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_len) };
        let flip = if flip_len > 0 {
            Some(unsafe { std::slice::from_raw_parts(flip_ptr as *const u8, flip_len) })
        } else {
            None
        };
        crate::image_preprocess::fused_image_preprocess_u8_cpu(
            src,
            dst,
            flip,
            batch,
            height,
            width,
            [scale0, scale1, scale2],
            [bias0, bias1, bias2],
            out_mode,
            patch_size,
            out_dtype,
        )
    })
    .map_err(to_py_err)
}
