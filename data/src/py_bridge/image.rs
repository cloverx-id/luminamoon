use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};

use crate::error::DataLoaderError;
use crate::image_ops::{ImageFilter, ResizeMode};
use crate::image_tensor::{DEFAULT_MAX_IMAGE_PIXELS, ImageTensor};

use super::image_blobs::extract_blobs;
use super::to_py_err;

#[allow(clippy::too_many_arguments)]
pub(super) fn parse_resize_mode(
    mode: &str,
    resize_shorter: u32,
    scale_min: f64,
    scale_max: f64,
    ratio_min: f64,
    ratio_max: f64,
    seed: u64,
    pad_value: u8,
) -> PyResult<ResizeMode> {
    match mode.to_ascii_lowercase().as_str() {
        "resize" => Ok(ResizeMode::Resize),
        "center_crop" | "center" => Ok(ResizeMode::CenterCrop { resize_shorter }),
        "random_resized_crop" | "rrc" => {
            if !(scale_min > 0.0 && scale_max <= 1.0 && scale_min <= scale_max) {
                return Err(PyValueError::new_err(
                    "random_resized_crop requires 0 < scale_min <= scale_max <= 1.0",
                ));
            }
            if !(ratio_min > 0.0 && ratio_min <= ratio_max) {
                return Err(PyValueError::new_err(
                    "random_resized_crop requires 0 < ratio_min <= ratio_max",
                ));
            }
            Ok(ResizeMode::RandomResizedCrop {
                scale_min,
                scale_max,
                ratio_min,
                ratio_max,
                seed,
            })
        }
        "letterbox" | "pad" => Ok(ResizeMode::Letterbox { pad_value }),
        other => Err(PyValueError::new_err(format!(
            "Unsupported resize mode '{other}'. Expected one of: resize, center_crop, random_resized_crop, letterbox"
        ))),
    }
}

#[pyclass(frozen, name = "LuneImage")]
#[derive(Clone)]
pub struct PyLuneImage {
    pub(super) inner: ImageTensor,
}

#[pymethods]
impl PyLuneImage {
    #[staticmethod]
    pub fn from_uniform_ptr(
        py: Python<'_>,
        src_ptr: usize,
        src_len: usize,
        batch: usize,
        height: u32,
        width: u32,
    ) -> PyResult<Self> {
        if src_len == 0 {
            if batch == 0 {
                return Ok(Self {
                    inner: ImageTensor::empty(),
                });
            }
            return Err(PyValueError::new_err("src_len is 0 for non-empty batch"));
        }
        if src_ptr == 0 {
            return Err(PyValueError::new_err("src_ptr must not be null"));
        }
        let inner = py
            .detach(|| {
                let src = unsafe { std::slice::from_raw_parts(src_ptr as *const u8, src_len) };
                ImageTensor::from_uniform_rgb(src.to_vec(), batch, height, width)
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }
    #[staticmethod]
    #[pyo3(signature = (blobs, max_pixels = DEFAULT_MAX_IMAGE_PIXELS))]
    pub fn decode_batch(
        py: Python<'_>,
        blobs: &Bound<'_, PyAny>,
        max_pixels: usize,
    ) -> PyResult<Self> {
        let owned = extract_blobs(blobs)?;
        let inner = py
            .detach(|| {
                let refs: Vec<&[u8]> = owned.iter().map(|v| v.as_slice()).collect();
                ImageTensor::decode_batch(&refs, max_pixels)
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (blobs, out_h, out_w, mode = "resize", filter = "bilinear", resize_shorter = 0, scale_min = 0.08, scale_max = 1.0, ratio_min = 0.75, ratio_max = 1.3333333333333333, seed = 0, pad_value = 0, max_pixels = DEFAULT_MAX_IMAGE_PIXELS))]
    #[allow(clippy::too_many_arguments)]
    pub fn decode_resize_batch(
        py: Python<'_>,
        blobs: &Bound<'_, PyAny>,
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
        max_pixels: usize,
    ) -> PyResult<Self> {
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
        let owned = extract_blobs(blobs)?;
        let inner = py
            .detach(|| {
                let refs: Vec<&[u8]> = owned.iter().map(|v| v.as_slice()).collect();
                ImageTensor::decode_resize_batch(&refs, out_h, out_w, rm, flt, max_pixels)
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (paths, out_h, out_w, mode = "resize", filter = "bilinear", resize_shorter = 0, scale_min = 0.08, scale_max = 1.0, ratio_min = 0.75, ratio_max = 1.3333333333333333, seed = 0, pad_value = 0, max_pixels = DEFAULT_MAX_IMAGE_PIXELS))]
    #[allow(clippy::too_many_arguments)]
    pub fn decode_resize_files(
        py: Python<'_>,
        paths: Vec<String>,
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
        max_pixels: usize,
    ) -> PyResult<Self> {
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
        let inner = py
            .detach(|| ImageTensor::decode_resize_files(&paths, out_h, out_w, rm, flt, max_pixels))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (blobs, dst_ptr, dst_len, out_h, out_w, mode = "resize", filter = "bilinear", resize_shorter = 0, scale_min = 0.08, scale_max = 1.0, ratio_min = 0.75, ratio_max = 1.3333333333333333, seed = 0, pad_value = 0, max_pixels = DEFAULT_MAX_IMAGE_PIXELS))]
    #[allow(clippy::too_many_arguments)]
    pub fn decode_resize_into(
        py: Python<'_>,
        blobs: &Bound<'_, PyAny>,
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
        max_pixels: usize,
    ) -> PyResult<()> {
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
        let owned = extract_blobs(blobs)?;
        if dst_len == 0 {
            if owned.is_empty() {
                return Ok(());
            }
            return Err(PyValueError::new_err(
                "dst_len is 0 for non-empty image batch",
            ));
        }
        if dst_ptr == 0 {
            return Err(PyValueError::new_err("dst_ptr must not be null"));
        }
        py.detach(|| {
            let refs: Vec<&[u8]> = owned.iter().map(|v| v.as_slice()).collect();
            // SAFETY: Caller holds a live, exclusive, contiguous uint8 buffer of length `dst_len`.
            let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_len) };
            ImageTensor::decode_resize_into_slice(&refs, dst, out_h, out_w, rm, flt, max_pixels)
        })
        .map_err(to_py_err)
    }

    #[staticmethod]
    #[pyo3(signature = (paths, dst_ptr, dst_len, out_h, out_w, mode = "resize", filter = "bilinear", resize_shorter = 0, scale_min = 0.08, scale_max = 1.0, ratio_min = 0.75, ratio_max = 1.3333333333333333, seed = 0, pad_value = 0, max_pixels = DEFAULT_MAX_IMAGE_PIXELS))]
    #[allow(clippy::too_many_arguments)]
    pub fn decode_resize_files_into(
        py: Python<'_>,
        paths: Vec<String>,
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
        max_pixels: usize,
    ) -> PyResult<()> {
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
            if paths.is_empty() {
                return Ok(());
            }
            return Err(PyValueError::new_err(
                "dst_len is 0 for non-empty path batch",
            ));
        }
        if dst_ptr == 0 {
            return Err(PyValueError::new_err("dst_ptr must not be null"));
        }
        py.detach(|| {
            // SAFETY: Caller holds a live, exclusive, contiguous uint8 buffer of length `dst_len`.
            let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_len) };
            ImageTensor::decode_resize_files_into_slice(
                &paths, dst, out_h, out_w, rm, flt, max_pixels,
            )
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature = (out_h, out_w, mode = "resize", filter = "bilinear", resize_shorter = 0, scale_min = 0.08, scale_max = 1.0, ratio_min = 0.75, ratio_max = 1.3333333333333333, seed = 0, pad_value = 0))]
    #[allow(clippy::too_many_arguments)]
    pub fn resize(
        &self,
        py: Python<'_>,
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
    ) -> PyResult<Self> {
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
        let inner = py
            .detach(|| self.inner.resize_batch(out_h, out_w, rm, flt))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    pub fn dhash(&self, py: Python<'_>) -> PyResult<Vec<u64>> {
        py.detach(|| self.inner.dhash_batch()).map_err(to_py_err)
    }

    pub fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    pub fn nbytes(&self) -> usize {
        self.inner.nbytes()
    }

    #[getter]
    pub fn is_uniform(&self) -> bool {
        self.inner.is_uniform()
    }

    #[getter]
    pub fn uniform_shape(&self) -> Option<(usize, u32, u32, u8)> {
        self.inner.uniform_shape()
    }

    #[getter]
    pub fn shapes(&self) -> Vec<(u32, u32, u8)> {
        self.inner.shapes()
    }

    #[getter]
    pub fn data_ptr(&self) -> usize {
        self.inner.data_ptr()
    }

    pub fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.inner.data())
    }

    pub fn image_bytes<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyBytes>> {
        let len = self.inner.len() as isize;
        let idx = if index < 0 { len + index } else { index };
        if idx < 0 || idx >= len {
            return Err(PyIndexError::new_err("LuneImage index out of range"));
        }
        let slice = self
            .inner
            .image_bytes(idx as usize)
            .ok_or_else(|| PyIndexError::new_err("LuneImage slice out of range"))?;
        Ok(PyBytes::new(py, slice))
    }

    pub fn copy_into_ptr(&self, py: Python<'_>, dst_ptr: usize, dst_len: usize) -> PyResult<()> {
        let src = self.inner.data();
        if dst_len != src.len() {
            return Err(to_py_err(DataLoaderError::InvalidConfig(format!(
                "copy_into_ptr length mismatch: got {dst_len}, expected {}",
                src.len()
            ))));
        }
        if dst_len == 0 {
            return Ok(());
        }
        if dst_ptr == 0 {
            return Err(PyValueError::new_err("dst_ptr must not be null"));
        }
        let src_ptr = src.as_ptr() as usize;
        let dst_end = dst_ptr
            .checked_add(dst_len)
            .ok_or_else(|| PyValueError::new_err("dst_ptr + dst_len overflow"))?;
        let src_end = src_ptr.saturating_add(src.len());
        if dst_ptr < src_end && src_ptr < dst_end {
            return Err(PyValueError::new_err(
                "copy_into_ptr destination overlaps source LuneImage buffer",
            ));
        }
        py.detach(|| {
            // SAFETY: Caller guarantees `dst_ptr` points to a valid writable non-overlapping buffer of `dst_len` bytes.
            let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_len) };
            dst.copy_from_slice(src);
        });
        Ok(())
    }

    #[getter]
    pub fn __array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let Some((b, h, w, c)) = self.inner.uniform_shape() else {
            return Err(PyValueError::new_err(
                "__array_interface__ requires a uniform LuneImage (call .resize(...) first)",
            ));
        };
        let dict = PyDict::new(py);
        let shape = PyTuple::new(py, [b, h as usize, w as usize, c as usize])?;
        dict.set_item("shape", shape)?;
        dict.set_item("typestr", "|u1")?;
        dict.set_item("data", (self.inner.data_ptr(), true))?;
        dict.set_item("version", 3u8)?;
        Ok(dict)
    }

    pub fn __repr__(&self) -> String {
        match self.inner.uniform_shape() {
            Some((b, h, w, c)) => format!(
                "LuneImage(len={b}, uniform_shape=({b}, {h}, {w}, {c}), nbytes={})",
                self.inner.nbytes()
            ),
            None => format!(
                "LuneImage(len={}, ragged=True, nbytes={})",
                self.inner.len(),
                self.inner.nbytes()
            ),
        }
    }
}
