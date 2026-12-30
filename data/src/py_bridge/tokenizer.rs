use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple};

use crate::bpe_norm::NormalizerMode;
use crate::bpe_pretok::PreTokenizerMode;
use crate::bpe_tokenizer::{FastBPETokenizer, TokenizerConfig};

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
    #[pyo3(signature = (path, normalizer = None, lowercase = None, byte_fallback = true, split_digits = None, split_punctuation = None))]
    pub fn from_file(
        py: Python<'_>,
        path: String,
        normalizer: Option<&str>,
        lowercase: Option<bool>,
        byte_fallback: bool,
        split_digits: Option<bool>,
        split_punctuation: Option<bool>,
    ) -> PyResult<Self> {
        let norm = normalizer
            .map(NormalizerMode::parse)
            .transpose()
            .map_err(to_py_err)?;
        let inner = py
            .detach(|| {
                FastBPETokenizer::from_hf_json_file(
                    &path,
                    norm,
                    lowercase,
                    byte_fallback,
                    split_digits,
                    split_punctuation,
                )
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (json_str, normalizer = None, lowercase = None, byte_fallback = true, split_digits = None, split_punctuation = None))]
    pub fn from_json(
        py: Python<'_>,
        json_str: String,
        normalizer: Option<&str>,
        lowercase: Option<bool>,
        byte_fallback: bool,
        split_digits: Option<bool>,
        split_punctuation: Option<bool>,
    ) -> PyResult<Self> {
        let norm = normalizer
            .map(NormalizerMode::parse)
            .transpose()
            .map_err(to_py_err)?;
        let inner = py
            .detach(|| {
                FastBPETokenizer::from_hf_json_str(
                    &json_str,
                    norm,
                    lowercase,
                    byte_fallback,
                    split_digits,
                    split_punctuation,
                )
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (vocab, merges, special_tokens = None, pretokenizer = "byte_level", normalizer = "none", lowercase = false, add_prefix_space = false, byte_fallback = true, split_digits = true, split_punctuation = true, unk_id = None, bos_id = None, eos_id = None))]
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        py: Python<'_>,
        vocab: Vec<(Vec<u8>, u32)>,
        merges: Vec<(u32, u32, u32)>,
        special_tokens: Option<Vec<(String, u32)>>,
        pretokenizer: &str,
        normalizer: &str,
        lowercase: bool,
        add_prefix_space: bool,
        byte_fallback: bool,
        split_digits: bool,
        split_punctuation: bool,
        unk_id: Option<u32>,
        bos_id: Option<u32>,
        eos_id: Option<u32>,
    ) -> PyResult<Self> {
        let cfg = TokenizerConfig {
            pretokenizer: PreTokenizerMode::parse(pretokenizer).map_err(to_py_err)?,
            normalizer: NormalizerMode::parse(normalizer).map_err(to_py_err)?,
            lowercase,
            add_prefix_space,
            byte_fallback,
            split_digits,
            split_punctuation,
            unk_id,
            bos_id,
            eos_id,
        };
        let specials = special_tokens.unwrap_or_default();
        let inner = py
            .detach(|| FastBPETokenizer::from_parts(vocab, merges, specials, cfg))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (path, special_tokens = None, pretokenizer = "digit3", normalizer = "none", lowercase = false, split_digits = false, split_punctuation = false))]
    pub fn from_tiktoken_file(
        py: Python<'_>,
        path: String,
        special_tokens: Option<Vec<(String, u32)>>,
        pretokenizer: &str,
        normalizer: &str,
        lowercase: bool,
        split_digits: bool,
        split_punctuation: bool,
    ) -> PyResult<Self> {
        let cfg = TokenizerConfig {
            pretokenizer: PreTokenizerMode::parse(pretokenizer).map_err(to_py_err)?,
            normalizer: NormalizerMode::parse(normalizer).map_err(to_py_err)?,
            lowercase,
            split_digits,
            split_punctuation,
            ..TokenizerConfig::default()
        };
        let specials = special_tokens.unwrap_or_default();
        let inner = py
            .detach(|| crate::bpe_tiktoken::from_tiktoken_file(&path, specials, cfg))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (content, special_tokens = None, pretokenizer = "digit3", normalizer = "none", lowercase = false, split_digits = false, split_punctuation = false))]
    pub fn from_tiktoken_str(
        py: Python<'_>,
        content: String,
        special_tokens: Option<Vec<(String, u32)>>,
        pretokenizer: &str,
        normalizer: &str,
        lowercase: bool,
        split_digits: bool,
        split_punctuation: bool,
    ) -> PyResult<Self> {
        let cfg = TokenizerConfig {
            pretokenizer: PreTokenizerMode::parse(pretokenizer).map_err(to_py_err)?,
            normalizer: NormalizerMode::parse(normalizer).map_err(to_py_err)?,
            lowercase,
            split_digits,
            split_punctuation,
            ..TokenizerConfig::default()
        };
        let specials = special_tokens.unwrap_or_default();
        let inner = py
            .detach(|| crate::bpe_tiktoken::from_tiktoken_str(&content, specials, cfg))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (texts, vocab_size, min_frequency = 2, special_tokens = None, pretokenizer = "byte_level", normalizer = "none", lowercase = false, add_prefix_space = false, split_digits = true, split_punctuation = true, superbpe_transition_vocab = None))]
    #[allow(clippy::too_many_arguments)]
    pub fn train(
        py: Python<'_>,
        texts: &Bound<'_, PyAny>,
        vocab_size: usize,
        min_frequency: u64,
        special_tokens: Option<Vec<String>>,
        pretokenizer: &str,
        normalizer: &str,
        lowercase: bool,
        add_prefix_space: bool,
        split_digits: bool,
        split_punctuation: bool,
        superbpe_transition_vocab: Option<usize>,
    ) -> PyResult<Self> {
        let cfg = TokenizerConfig {
            pretokenizer: PreTokenizerMode::parse(pretokenizer).map_err(to_py_err)?,
            normalizer: NormalizerMode::parse(normalizer).map_err(to_py_err)?,
            lowercase,
            add_prefix_space,
            split_digits,
            split_punctuation,
            ..TokenizerConfig::default()
        };
        let specials = special_tokens.unwrap_or_default();
        let inner = if let Ok(st) = texts.extract::<PyRef<'_, PyStringTensor>>() {
            let st_clone = st.inner.clone();
            py.detach(|| {
                crate::bpe_train::train_bpe_corpus(
                    st_clone.len(),
                    |i| st_clone.get(i),
                    vocab_size,
                    min_frequency,
                    specials,
                    cfg,
                    superbpe_transition_vocab,
                )
            })
            .map_err(to_py_err)?
        } else {
            let owned = extract_strings(texts)?;
            py.detach(|| {
                crate::bpe_train::train_bpe_corpus(
                    owned.len(),
                    |i| owned.get(i).map(String::as_str),
                    vocab_size,
                    min_frequency,
                    specials,
                    cfg,
                    superbpe_transition_vocab,
                )
            })
            .map_err(to_py_err)?
        };
        Ok(Self { inner })
    }

    pub fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let vocab_bytes: Vec<Vec<u8>> = (0..self.inner.vocab_size())
                .map(|id| self.inner.token_bytes_pub(id as u32).to_vec())
                .collect();
            crate::bpe_tiktoken::export_hf_tokenizer_json(
                &vocab_bytes,
                self.inner.merges_slice(),
                self.inner.special_tokens_slice(),
                self.inner.config(),
            )
        })
        .map_err(to_py_err)
    }

    pub fn encode_with_offsets(
        &self,
        py: Python<'_>,
        text: &str,
    ) -> (Vec<u32>, Vec<(usize, usize)>) {
        py.detach(|| crate::bpe_tiktoken::encode_with_offsets(&self.inner, text))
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

    #[pyo3(signature = (ids, skip_special_tokens = false))]
    pub fn decode(&self, py: Python<'_>, ids: Vec<u32>, skip_special_tokens: bool) -> String {
        py.detach(|| self.inner.decode(&ids, skip_special_tokens))
    }

    #[pyo3(signature = (batches, skip_special_tokens = false))]
    pub fn decode_batch(
        &self,
        py: Python<'_>,
        batches: Vec<Vec<u32>>,
        skip_special_tokens: bool,
    ) -> Vec<String> {
        py.detach(|| self.inner.decode_batch(&batches, skip_special_tokens))
    }

    /// Safe parallel decode from a contiguous little-endian `u32` byte payload + `offsets` into a `LuneString`.
    #[pyo3(signature = (tokens_bytes, offsets, skip_special_tokens = false))]
    pub fn decode_flat_bytes(
        &self,
        py: Python<'_>,
        tokens_bytes: &[u8],
        offsets: Vec<u64>,
        skip_special_tokens: bool,
    ) -> PyResult<PyStringTensor> {
        if !tokens_bytes.len().is_multiple_of(4) {
            return Err(PyValueError::new_err(format!(
                "tokens_bytes length ({}) must be a multiple of 4",
                tokens_bytes.len()
            )));
        }
        let (chunks, _) = tokens_bytes.as_chunks::<4>();
        let ids: Vec<u32> = chunks.iter().map(|&c| u32::from_le_bytes(c)).collect();
        let st = py
            .detach(|| {
                self.inner
                    .decode_flat_to_string_tensor(&ids, &offsets, skip_special_tokens)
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
