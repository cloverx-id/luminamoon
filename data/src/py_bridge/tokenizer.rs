use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyString};

use crate::bpe_pretok::PreTokenizerMode;
use crate::bpe_tokenizer::FastBPETokenizer;

use super::text::PyStringTensor;
use super::to_py_err;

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

    pub fn encode_batch(&self, py: Python<'_>, texts: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<u32>>> {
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

    /// Encodes a batch (`StringTensor` or `Sequence[str]`) into a flat contiguous `uint32`
    /// byte buffer and `u64` document offsets `[0, len_0, ...]`, avoiding Python `int` object overhead.
    pub fn encode_batch_flat<'py>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<u64>)> {
        let (flat, offsets) = if let Ok(st) = texts.extract::<PyRef<'_, PyStringTensor>>() {
            let st_clone = st.inner.clone();
            py.detach(|| self.inner.encode_string_tensor_flat(&st_clone))
        } else {
            let owned = extract_strings(texts)?;
            py.detach(|| {
                let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
                self.inner.encode_batch_flat(&refs)
            })
        };
        let raw_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(flat.as_ptr().cast::<u8>(), flat.len() * std::mem::size_of::<u32>())
        };
        Ok((PyBytes::new(py, raw_bytes), offsets))
    }

    pub fn decode(&self, py: Python<'_>, ids: Vec<u32>) -> String {
        py.detach(|| self.inner.decode(&ids))
    }

    pub fn decode_batch(&self, py: Python<'_>, batches: Vec<Vec<u32>>) -> Vec<String> {
        py.detach(|| self.inner.decode_batch(&batches))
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
                return Err(PyValueError::new_err("Expected sequence of str or StringTensor"));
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
