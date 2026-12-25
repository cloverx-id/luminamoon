use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple};

use crate::bpe_pretok::PreTokenizerMode;
use crate::bpe_tokenizer::FastBPETokenizer;

use super::text::PyStringTensor;
use super::to_py_err;

/// Rust-owned contiguous `u32` token buffer exposing zero-copy `__array_interface__` (`<u4`).
#[pyclass(frozen, name = "EncodedTokenBuffer")]
pub struct PyEncodedTokenBuffer {
    tokens: Vec<u32>,
    offsets: Vec<u64>,
}

#[pymethods]
impl PyEncodedTokenBuffer {
    pub fn __len__(&self) -> usize {
        self.tokens.len()
    }

    #[getter]
    pub fn offsets(&self) -> Vec<u64> {
        self.offsets.clone()
    }

    #[getter]
    pub fn data_ptr(&self) -> usize {
        self.tokens.as_ptr() as usize
    }

    #[getter]
    pub fn __array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        let shape = PyTuple::new(py, [self.tokens.len()])?;
        dict.set_item("shape", shape)?;
        dict.set_item("typestr", "<u4")?;
        dict.set_item("data", (self.tokens.as_ptr() as usize, true))?;
        dict.set_item("version", 3u8)?;
        Ok(dict)
    }

    pub fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let raw: &[u8] = unsafe {
            std::slice::from_raw_parts(
                self.tokens.as_ptr().cast::<u8>(),
                self.tokens.len() * std::mem::size_of::<u32>(),
            )
        };
        PyBytes::new(py, raw)
    }
}

#[pyclass(frozen, name = "FastBPETokenizer")]
#[derive(Clone)]
pub struct PyFastBPETokenizer {
    inner: FastBPETokenizer,
}

#[pymethods]
impl PyFastBPETokenizer {
    #[staticmethod]
    pub fn from_file(py: Python<'_>, path: String) -> PyResult<Self> {
        let inner = py
            .detach(|| FastBPETokenizer::from_hf_json_file(&path))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    pub fn from_json(py: Python<'_>, json_str: String) -> PyResult<Self> {
        let inner = py
            .detach(|| FastBPETokenizer::from_hf_json_str(&json_str))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (vocab, merges, special_tokens = None, pretokenizer = "gpt2", add_prefix_space = false, unk_id = None))]
    pub fn from_parts(
        py: Python<'_>,
        vocab: Vec<(Vec<u8>, u32)>,
        merges: Vec<(u32, u32, u32)>,
        special_tokens: Option<Vec<(String, u32)>>,
        pretokenizer: &str,
        add_prefix_space: bool,
        unk_id: Option<u32>,
    ) -> PyResult<Self> {
        let mode = PreTokenizerMode::parse(pretokenizer).map_err(to_py_err)?;
        let specials = special_tokens.unwrap_or_default();
        let inner = py
            .detach(|| {
                FastBPETokenizer::from_parts(
                    vocab,
                    merges,
                    specials,
                    mode,
                    add_prefix_space,
                    unk_id,
                )
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    pub fn encode(&self, py: Python<'_>, text: &str) -> Vec<u32> {
        py.detach(|| self.inner.encode(text))
    }

    pub fn encode_batch(
        &self,
        py: Python<'_>,
        texts: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Vec<u32>>> {
        if let Ok(st) = texts.extract::<PyRef<'_, PyStringTensor>>() {
            let st_clone = st.inner.clone();
            return Ok(py.detach(|| self.inner.encode_string_tensor(&st_clone)));
        }
        let owned = extract_strings(texts)?;
        Ok(py.detach(|| {
            let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
            self.inner.encode_batch(&refs)
        }))
    }

    /// Zero-copy flat encoding returning a Rust-owned [`PyEncodedTokenBuffer`] (no PyBytes copy).
    pub fn encode_batch_buffer(
        &self,
        py: Python<'_>,
        texts: &Bound<'_, PyAny>,
    ) -> PyResult<PyEncodedTokenBuffer> {
        let (tokens, offsets) = if let Ok(st) = texts.extract::<PyRef<'_, PyStringTensor>>() {
            let st_clone = st.inner.clone();
            py.detach(|| self.inner.encode_string_tensor_flat(&st_clone))
        } else {
            let owned = extract_strings(texts)?;
            py.detach(|| {
                let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
                self.inner.encode_batch_flat(&refs)
            })
        };
        Ok(PyEncodedTokenBuffer { tokens, offsets })
    }

    pub fn encode_batch_flat<'py>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<u64>)> {
        let buf = self.encode_batch_buffer(py, texts)?;
        let bytes = buf.to_bytes(py);
        Ok((bytes, buf.offsets))
    }

    pub fn decode(&self, py: Python<'_>, ids: Vec<u32>) -> String {
        py.detach(|| self.inner.decode(&ids))
    }

    pub fn decode_batch(&self, py: Python<'_>, batches: Vec<Vec<u32>>) -> Vec<String> {
        py.detach(|| self.inner.decode_batch(&batches))
    }

    /// Zero-copy parallel decode from a flat contiguous `u32` token buffer + `offsets` directly into a `StringTensor`.
    pub fn decode_flat_ptr(
        &self,
        py: Python<'_>,
        tokens_ptr: usize,
        n_tokens: usize,
        offsets: Vec<u64>,
    ) -> PyResult<PyStringTensor> {
        if n_tokens > 0 && tokens_ptr == 0 {
            return Err(PyValueError::new_err("tokens_ptr must not be null"));
        }
        let st = py
            .detach(|| {
                let slice = if n_tokens == 0 {
                    &[]
                } else {
                    unsafe { std::slice::from_raw_parts(tokens_ptr as *const u32, n_tokens) }
                };
                self.inner.decode_flat_to_string_tensor(slice, &offsets)
            })
            .map_err(to_py_err)?;
        Ok(PyStringTensor { inner: st })
    }

    pub fn __repr__(&self) -> String {
        format!("FastBPETokenizer(vocab_size={})", self.inner.vocab_size())
    }
}

fn extract_strings(obj: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let mut out = Vec::new();
    if let Ok(list) = obj.cast::<PyList>() {
        out.reserve(list.len());
        for item in list.iter() {
            if let Ok(s) = item.cast::<PyString>() {
                out.push(s.to_str()?.to_owned());
            } else {
                return Err(PyValueError::new_err(
                    "Expected sequence of str or StringTensor",
                ));
            }
        }
    } else {
        for item in obj.try_iter()? {
            let item = item?;
            out.push(item.extract::<String>()?);
        }
    }
    Ok(out)
}
