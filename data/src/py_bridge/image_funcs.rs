use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::image_ops::ImageFilter;
use crate::image_shard::{ImageShardReader, pack_image_shard as rs_pack_image_shard};
use crate::image_tensor::{
    DEFAULT_MAX_IMAGE_PIXELS, dhash_blobs_batch, dhash_hamming_distance,
    filter_image_headers_batch, inspect_header,
};

use super::image::parse_resize_mode;
use super::image_blobs::extract_blobs;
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
#[allow(clippy::too_many_arguments)]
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

fn ranges_overlap(a_ptr: usize, a_len: usize, b_ptr: usize, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let (Some(a_end), Some(b_end)) = (a_ptr.checked_add(a_len), b_ptr.checked_add(b_len)) else {
        return true;
    };
    a_ptr < b_end && b_ptr < a_end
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
        return Err(PyValueError::new_err(
            "src_ptr and dst_ptr must not be null",
        ));
    }
    if flip_len > 0 && flip_ptr == 0 {
        return Err(PyValueError::new_err(
            "flip_ptr must not be null when flip_len > 0",
        ));
    }
    if ranges_overlap(src_ptr, src_len, dst_ptr, dst_len)
        || ranges_overlap(flip_ptr, flip_len, dst_ptr, dst_len)
    {
        return Err(PyValueError::new_err(
            "src/flip and dst buffers must not overlap",
        ));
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

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn fused_mixup_cpu(
    py: Python<'_>,
    src_ptr: usize,
    dst_ptr: usize,
    nbytes: usize,
    batch: usize,
    sample_elems: usize,
    lam: f32,
    dtype_code: u8,
) -> PyResult<()> {
    if nbytes == 0 {
        return Ok(());
    }
    if src_ptr == 0 || dst_ptr == 0 {
        return Err(PyValueError::new_err(
            "src_ptr and dst_ptr must not be null",
        ));
    }
    if ranges_overlap(src_ptr, nbytes, dst_ptr, nbytes) {
        return Err(PyValueError::new_err(
            "src and dst buffers must not overlap",
        ));
    }
    py.detach(|| {
        let src = unsafe { std::slice::from_raw_parts(src_ptr as *const u8, nbytes) };
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, nbytes) };
        crate::image_mix::fused_mixup_cpu(src, dst, batch, sample_elems, lam, dtype_code)
    })
    .map_err(to_py_err)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn fused_cutmix_cpu(
    py: Python<'_>,
    src_ptr: usize,
    dst_ptr: usize,
    nbytes: usize,
    batch: usize,
    channels: usize,
    height: usize,
    width: usize,
    y1: usize,
    y2: usize,
    x1: usize,
    x2: usize,
    is_nhwc: bool,
    elem_bytes: usize,
) -> PyResult<()> {
    if nbytes == 0 {
        return Ok(());
    }
    if src_ptr == 0 || dst_ptr == 0 {
        return Err(PyValueError::new_err(
            "src_ptr and dst_ptr must not be null",
        ));
    }
    if ranges_overlap(src_ptr, nbytes, dst_ptr, nbytes) {
        return Err(PyValueError::new_err(
            "src and dst buffers must not overlap",
        ));
    }
    py.detach(|| {
        let src = unsafe { std::slice::from_raw_parts(src_ptr as *const u8, nbytes) };
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, nbytes) };
        crate::image_mix::fused_cutmix_cpu(
            src, dst, batch, channels, height, width, y1, y2, x1, x2, is_nhwc, elem_bytes,
        )
    })
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (path, blobs, labels, max_shorter = 0, filter = "bilinear", max_pixels = DEFAULT_MAX_IMAGE_PIXELS))]
pub fn pack_image_shard(
    py: Python<'_>,
    path: String,
    blobs: &Bound<'_, PyAny>,
    labels: Vec<i64>,
    max_shorter: u32,
    filter: &str,
    max_pixels: usize,
) -> PyResult<usize> {
    let flt = ImageFilter::parse(filter).map_err(to_py_err)?;
    let owned = extract_blobs(blobs)?;
    py.detach(|| {
        let refs: Vec<&[u8]> = owned.iter().map(|v| v.as_slice()).collect();
        rs_pack_image_shard(&path, &refs, &labels, max_shorter, flt, max_pixels)
    })
    .map_err(to_py_err)
}

#[pyclass(frozen, name = "ImageShardReader")]
pub struct PyImageShardReader {
    inner: ImageShardReader,
}

#[pymethods]
impl PyImageShardReader {
    #[new]
    #[pyo3(signature = (path, preload_ram = true))]
    pub fn new(py: Python<'_>, path: String, preload_ram: bool) -> PyResult<Self> {
        let inner = py
            .detach(|| ImageShardReader::open(&path, preload_ram))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    pub fn __len__(&self) -> usize {
        self.inner.len()
    }

    pub fn labels(&self) -> Vec<i64> {
        self.inner.labels()
    }

    #[pyo3(signature = (indices, dst_ptr, dst_len, out_h, out_w, mode = "resize", filter = "bilinear", resize_shorter = 0, scale_min = 0.08, scale_max = 1.0, ratio_min = 0.75, ratio_max = 1.3333333333333333, seed = 0, pad_value = 0))]
    #[allow(clippy::too_many_arguments)]
    pub fn read_resize_into(
        &self,
        py: Python<'_>,
        indices: Vec<usize>,
        dst_ptr: usize,
        dst_len: usize,
        out_h: u32,
        out_w: u32,
        mode: &str,
        filter: &str,
        resize_shorter: u32,
        scale_min: f64,
        scale_max: f64,
        ratio_min: f64,
        ratio_max: f64,
        seed: u64,
        pad_value: u8,
    ) -> PyResult<Vec<i64>> {
        let rm = parse_resize_mode(
            mode,
            resize_shorter,
            scale_min,
            scale_max,
            ratio_min,
            ratio_max,
            seed,
            pad_value,
        )?;
        let flt = ImageFilter::parse(filter).map_err(to_py_err)?;
        if dst_len == 0 {
            if indices.is_empty() {
                return Ok(Vec::new());
            }
            return Err(PyValueError::new_err("dst_len is 0 for non-empty indices"));
        }
        if dst_ptr == 0 {
            return Err(PyValueError::new_err("dst_ptr must not be null"));
        }
        py.detach(|| {
            let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_len) };
            self.inner
                .read_resize_into_slice(&indices, dst, out_h, out_w, rm, flt)
        })
        .map_err(to_py_err)
    }
}
