//! PyO3 bindings for seekable multimodal `.lune` Lune containers.

use parking_lot::Mutex;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::lune_codec::{LuneCodec, LuneModality};
use crate::lune_format::LuneWriter;
use crate::lune_reader::{LuneReader, is_lune_file as rs_is_lune_file};
use crate::py_bridge::text::PyStringTensor;
use crate::py_bridge::to_py_err;

type PyMultimodalBlock<'py> = (PyStringTensor, Vec<Bound<'py, PyBytes>>, Vec<u32>, Vec<u32>);
type PyTokenBuffers<'py> = (Bound<'py, PyBytes>, Bound<'py, PyBytes>, &'static str);
type PyRawRgbBlock<'py> = (Vec<u32>, Vec<u32>, Vec<i64>, Vec<u64>, Bound<'py, PyBytes>);

#[pyfunction]
pub fn is_lune_file(path: String) -> bool {
    rs_is_lune_file(&path)
}

#[pyclass(name = "LuneWriter")]
pub struct PyLuneWriter {
    inner: Mutex<Option<LuneWriter>>,
}

#[pymethods]
impl PyLuneWriter {
    #[new]
    #[pyo3(signature = (path, modality="text", codec="lz4", metadata_json=None))]
    pub fn new(
        path: String,
        modality: &str,
        codec: &str,
        metadata_json: Option<String>,
    ) -> PyResult<Self> {
        let m = LuneModality::parse(modality).map_err(to_py_err)?;
        let c = LuneCodec::parse(codec).map_err(to_py_err)?;
        let w = LuneWriter::create(&path, m, c, metadata_json.as_deref()).map_err(to_py_err)?;
        Ok(Self {
            inner: Mutex::new(Some(w)),
        })
    }

    pub fn write_text_block(&self, py: Python<'_>, tensor: &PyStringTensor) -> PyResult<()> {
        let st = tensor.inner.clone();
        py.detach(|| {
            let mut guard = self.inner.lock();
            let w = guard.as_mut().ok_or_else(|| {
                crate::error::DataLoaderError::InvalidConfig("LuneWriter already finished".into())
            })?;
            w.write_text_block(&st)
        })
        .map_err(to_py_err)
    }

    pub fn write_text_blocks_parallel(
        &self,
        py: Python<'_>,
        tensors: Vec<PyRef<'_, PyStringTensor>>,
    ) -> PyResult<()> {
        let owned: Vec<crate::string_tensor::StringTensor> =
            tensors.iter().map(|t| t.inner.clone()).collect();
        py.detach(|| {
            let mut guard = self.inner.lock();
            let w = guard.as_mut().ok_or_else(|| {
                crate::error::DataLoaderError::InvalidConfig("LuneWriter already finished".into())
            })?;
            let refs: Vec<&crate::string_tensor::StringTensor> = owned.iter().collect();
            w.write_text_blocks_parallel(&refs)
        })
        .map_err(to_py_err)
    }

    pub fn write_text_list(&self, py: Python<'_>, texts: Vec<String>) -> PyResult<()> {
        py.detach(|| {
            let mut guard = self.inner.lock();
            let w = guard.as_mut().ok_or_else(|| {
                crate::error::DataLoaderError::InvalidConfig("LuneWriter already finished".into())
            })?;
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            w.write_text_slice(&refs)
        })
        .map_err(to_py_err)
    }

    pub fn write_image_block(&self, py: Python<'_>, images: Vec<Vec<u8>>) -> PyResult<()> {
        py.detach(|| {
            let mut guard = self.inner.lock();
            let w = guard.as_mut().ok_or_else(|| {
                crate::error::DataLoaderError::InvalidConfig("LuneWriter already finished".into())
            })?;
            let refs: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
            w.write_image_block(&refs)
        })
        .map_err(to_py_err)
    }

    pub fn write_token_block(
        &self,
        py: Python<'_>,
        flat_ids: Vec<u32>,
        offsets: Vec<u32>,
    ) -> PyResult<()> {
        py.detach(|| {
            let mut guard = self.inner.lock();
            let w = guard.as_mut().ok_or_else(|| {
                crate::error::DataLoaderError::InvalidConfig("LuneWriter already finished".into())
            })?;
            w.write_token_block(&flat_ids, &offsets)
        })
        .map_err(to_py_err)
    }

    pub fn write_token_block_u16(
        &self,
        py: Python<'_>,
        flat_ids: Vec<u16>,
        offsets: Vec<u32>,
    ) -> PyResult<()> {
        py.detach(|| {
            let mut guard = self.inner.lock();
            let w = guard.as_mut().ok_or_else(|| {
                crate::error::DataLoaderError::InvalidConfig("LuneWriter already finished".into())
            })?;
            w.write_token_block_u16(&flat_ids, &offsets)
        })
        .map_err(to_py_err)
    }

    pub fn write_token_block_u16_bytes(
        &self,
        py: Python<'_>,
        ids_le: &[u8],
        offsets_le: &[u8],
    ) -> PyResult<()> {
        py.detach(|| {
            let mut guard = self.inner.lock();
            let w = guard.as_mut().ok_or_else(|| {
                crate::error::DataLoaderError::InvalidConfig("LuneWriter already finished".into())
            })?;
            w.write_token_block_u16_bytes(ids_le, offsets_le)
        })
        .map_err(to_py_err)
    }

    pub fn write_token_block_u32_bytes(
        &self,
        py: Python<'_>,
        ids_le: &[u8],
        offsets_le: &[u8],
    ) -> PyResult<()> {
        py.detach(|| {
            let mut guard = self.inner.lock();
            let w = guard.as_mut().ok_or_else(|| {
                crate::error::DataLoaderError::InvalidConfig("LuneWriter already finished".into())
            })?;
            w.write_token_block_u32_bytes(ids_le, offsets_le)
        })
        .map_err(to_py_err)
    }

    pub fn write_multimodal_block(
        &self,
        py: Python<'_>,
        texts: &PyStringTensor,
        images: Vec<Vec<u8>>,
        token_ids: Vec<u32>,
        token_offsets: Vec<u32>,
    ) -> PyResult<()> {
        let st = texts.inner.clone();
        py.detach(|| {
            let mut guard = self.inner.lock();
            let w = guard.as_mut().ok_or_else(|| {
                crate::error::DataLoaderError::InvalidConfig("LuneWriter already finished".into())
            })?;
            let refs: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
            w.write_multimodal_block(&st, &refs, &token_ids, &token_offsets)
        })
        .map_err(to_py_err)
    }

    pub fn write_multimodal_block_u16(
        &self,
        py: Python<'_>,
        texts: &PyStringTensor,
        images: Vec<Vec<u8>>,
        token_ids: Vec<u16>,
        token_offsets: Vec<u32>,
    ) -> PyResult<()> {
        let st = texts.inner.clone();
        py.detach(|| {
            let mut guard = self.inner.lock();
            let w = guard.as_mut().ok_or_else(|| {
                crate::error::DataLoaderError::InvalidConfig("LuneWriter already finished".into())
            })?;
            let refs: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
            w.write_multimodal_block_u16(&st, &refs, &token_ids, &token_offsets)
        })
        .map_err(to_py_err)
    }

    pub fn write_raw_rgb_block(
        &self,
        py: Python<'_>,
        widths: Vec<u32>,
        heights: Vec<u32>,
        labels: Vec<i64>,
        rgb_blobs: Vec<Vec<u8>>,
    ) -> PyResult<()> {
        py.detach(|| {
            let mut guard = self.inner.lock();
            let w = guard.as_mut().ok_or_else(|| {
                crate::error::DataLoaderError::InvalidConfig("LuneWriter already finished".into())
            })?;
            let refs: Vec<&[u8]> = rgb_blobs.iter().map(Vec::as_slice).collect();
            w.write_raw_rgb_block(&widths, &heights, &labels, &refs)
        })
        .map_err(to_py_err)
    }

    pub fn finish(&self, py: Python<'_>) -> PyResult<u64> {
        py.detach(|| {
            let w = self.inner.lock().take().ok_or_else(|| {
                crate::error::DataLoaderError::InvalidConfig("LuneWriter already finished".into())
            })?;
            w.finish()
        })
        .map_err(to_py_err)
    }

    pub fn abort(&self, py: Python<'_>) {
        py.detach(|| {
            let _ = self.inner.lock().take();
        });
    }
}

#[pyclass(name = "LuneReader")]
pub struct PyLuneReader {
    inner: LuneReader,
}

#[pymethods]
impl PyLuneReader {
    #[staticmethod]
    pub fn open(py: Python<'_>, path: String) -> PyResult<Self> {
        let inner = py.detach(|| LuneReader::open(&path)).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    pub fn num_blocks(&self) -> usize {
        self.inner.num_blocks()
    }

    #[getter]
    pub fn total_rows(&self) -> u64 {
        self.inner.total_rows()
    }

    #[getter]
    pub fn modality(&self) -> &'static str {
        self.inner.header().modality.as_str()
    }

    #[getter]
    pub fn codec(&self) -> &'static str {
        self.inner.header().default_codec.as_str()
    }

    #[getter]
    pub fn metadata(&self) -> Option<String> {
        self.inner.metadata().map(str::to_owned)
    }

    pub fn read_text_block(&self, py: Python<'_>, block_idx: usize) -> PyResult<PyStringTensor> {
        let st = py
            .detach(|| self.inner.read_text_block(block_idx))
            .map_err(to_py_err)?;
        Ok(PyStringTensor { inner: st })
    }

    pub fn read_text_blocks_parallel(
        &self,
        py: Python<'_>,
        block_indices: Vec<usize>,
    ) -> PyResult<Vec<PyStringTensor>> {
        let sts = py
            .detach(|| self.inner.read_text_blocks_parallel(&block_indices))
            .map_err(to_py_err)?;
        Ok(sts
            .into_iter()
            .map(|inner| PyStringTensor { inner })
            .collect())
    }

    pub fn read_text_slice(
        &self,
        py: Python<'_>,
        row_start: u64,
        count: usize,
    ) -> PyResult<PyStringTensor> {
        let st = py
            .detach(|| self.inner.read_text_slice(row_start, count))
            .map_err(to_py_err)?;
        Ok(PyStringTensor { inner: st })
    }

    pub fn read_image_block<'py>(
        &self,
        py: Python<'py>,
        block_idx: usize,
    ) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        let imgs = py
            .detach(|| self.inner.read_image_block(block_idx))
            .map_err(to_py_err)?;
        Ok(imgs.into_iter().map(|b| PyBytes::new(py, &b)).collect())
    }

    pub fn read_token_block(
        &self,
        py: Python<'_>,
        block_idx: usize,
    ) -> PyResult<(Vec<u32>, Vec<u32>)> {
        py.detach(|| self.inner.read_token_block(block_idx))
            .map_err(to_py_err)
    }

    pub fn read_token_block_u16(
        &self,
        py: Python<'_>,
        block_idx: usize,
    ) -> PyResult<(Vec<u16>, Vec<u32>)> {
        py.detach(|| self.inner.read_token_block_u16(block_idx))
            .map_err(to_py_err)
    }

    pub fn read_token_block_buffers<'py>(
        &self,
        py: Python<'py>,
        block_idx: usize,
    ) -> PyResult<PyTokenBuffers<'py>> {
        let (ids_le, off_le, dtype) = py
            .detach(|| self.inner.read_token_block_buffers(block_idx))
            .map_err(to_py_err)?;
        Ok((
            PyBytes::new(py, &ids_le),
            PyBytes::new(py, &off_le),
            dtype.as_str(),
        ))
    }

    pub fn read_raw_rgb_block<'py>(
        &self,
        py: Python<'py>,
        block_idx: usize,
    ) -> PyResult<PyRawRgbBlock<'py>> {
        let blk = py
            .detach(|| self.inner.read_raw_rgb_block(block_idx))
            .map_err(to_py_err)?;
        let widths = blk.entries.iter().map(|e| e.width).collect();
        let heights = blk.entries.iter().map(|e| e.height).collect();
        let labels = blk.entries.iter().map(|e| e.label).collect();
        let offsets = blk.entries.iter().map(|e| e.offset).collect();
        Ok((
            widths,
            heights,
            labels,
            offsets,
            PyBytes::new(py, &blk.payload),
        ))
    }

    pub fn read_multimodal_block<'py>(
        &self,
        py: Python<'py>,
        block_idx: usize,
    ) -> PyResult<PyMultimodalBlock<'py>> {
        let mm = py
            .detach(|| self.inner.read_multimodal_block(block_idx))
            .map_err(to_py_err)?;
        let py_imgs = mm
            .images
            .into_iter()
            .map(|b| PyBytes::new(py, &b))
            .collect();
        Ok((
            PyStringTensor { inner: mm.texts },
            py_imgs,
            mm.token_ids,
            mm.token_offsets,
        ))
    }
}
