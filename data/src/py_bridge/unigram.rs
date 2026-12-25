//! PyO3 bridge exposing `UnigramTokenizer` over `str`, `list[str]`, and `StringTensor`.

use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::py_bridge::text::PyStringTensor;
use crate::py_bridge::to_py_err;
use crate::unigram_proto::UnigramConfig;
use crate::unigram_tokenizer::UnigramTokenizer;

#[pyclass(name = "UnigramTokenizer")]
#[derive(Clone)]
pub struct PyUnigramTokenizer {
    inner: UnigramTokenizer,
}

#[pymethods]
impl PyUnigramTokenizer {
    #[staticmethod]
    pub fn from_spm_model_file(py: Python<'_>, path: String) -> PyResult<Self> {
        let inner = py
            .detach(|| UnigramTokenizer::from_spm_model_file(&path))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    pub fn from_spm_model_bytes(py: Python<'_>, data: &[u8]) -> PyResult<Self> {
        let owned = data.to_vec();
        let inner = py
            .detach(|| UnigramTokenizer::from_spm_model_bytes(&owned))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    pub fn from_file(py: Python<'_>, path: String) -> PyResult<Self> {
        let inner = py
            .detach(|| UnigramTokenizer::from_hf_json_file(&path))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    pub fn from_json(py: Python<'_>, json_str: String) -> PyResult<Self> {
        let inner = py
            .detach(|| UnigramTokenizer::from_hf_json_str(&json_str))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (texts, vocab_size, special_tokens=None, add_dummy_prefix=true, remove_extra_whitespaces=false, escape_whitespaces=true, lowercase=false, byte_fallback=true, split_digits=true))]
    pub fn train_from_texts(
        py: Python<'_>,
        texts: Vec<String>,
        vocab_size: usize,
        special_tokens: Option<Vec<String>>,
        add_dummy_prefix: bool,
        remove_extra_whitespaces: bool,
        escape_whitespaces: bool,
        lowercase: bool,
        byte_fallback: bool,
        split_digits: bool,
    ) -> PyResult<Self> {
        let cfg = UnigramConfig {
            add_dummy_prefix,
            remove_extra_whitespaces,
            escape_whitespaces,
            lowercase,
            byte_fallback,
            split_digits,
            ..UnigramConfig::default()
        };
        let specials = special_tokens.unwrap_or_default();
        let inner = py
            .detach(|| {
                let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
                UnigramTokenizer::train_from_texts(&refs, vocab_size, specials, cfg)
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (tensor, vocab_size, special_tokens=None, add_dummy_prefix=true, remove_extra_whitespaces=false, escape_whitespaces=true, lowercase=false, byte_fallback=true, split_digits=true))]
    pub fn train_from_string_tensor(
        py: Python<'_>,
        tensor: &PyStringTensor,
        vocab_size: usize,
        special_tokens: Option<Vec<String>>,
        add_dummy_prefix: bool,
        remove_extra_whitespaces: bool,
        escape_whitespaces: bool,
        lowercase: bool,
        byte_fallback: bool,
        split_digits: bool,
    ) -> PyResult<Self> {
        let cfg = UnigramConfig {
            add_dummy_prefix,
            remove_extra_whitespaces,
            escape_whitespaces,
            lowercase,
            byte_fallback,
            split_digits,
            ..UnigramConfig::default()
        };
        let specials = special_tokens.unwrap_or_default();
        let st = tensor.inner.clone();
        let inner = py
            .detach(|| UnigramTokenizer::train_from_string_tensor(&st, vocab_size, specials, cfg))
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
        self.inner.id_to_token(id).map(str::to_owned)
    }

    pub fn id_to_score(&self, id: u32) -> Option<f64> {
        self.inner.id_to_score(id)
    }

    pub fn to_json(&self) -> PyResult<String> {
        self.inner.to_hf_json_str().map_err(to_py_err)
    }

    pub fn to_spm_model_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let bytes = self.inner.to_spm_model_bytes();
        PyBytes::new(py, &bytes)
    }

    pub fn encode(&self, py: Python<'_>, text: &str) -> Vec<u32> {
        let owned = text.to_owned();
        py.detach(|| self.inner.encode(&owned))
    }

    pub fn encode_with_offsets(
        &self,
        py: Python<'_>,
        text: &str,
    ) -> (Vec<u32>, Vec<(usize, usize)>) {
        let owned = text.to_owned();
        py.detach(|| self.inner.encode_with_offsets(&owned))
    }

    #[pyo3(signature = (text, alpha=0.1, seed=0))]
    pub fn sample_encode(
        &self,
        py: Python<'_>,
        text: &str,
        alpha: f64,
        seed: u64,
    ) -> PyResult<Vec<u32>> {
        let owned = text.to_owned();
        py.detach(|| self.inner.sample_encode(&owned, alpha, seed))
            .map_err(to_py_err)
    }

    pub fn encode_batch(&self, py: Python<'_>, texts: Vec<String>) -> Vec<Vec<u32>> {
        py.detach(|| {
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            self.inner.encode_batch(&refs)
        })
    }

    pub fn encode_batch_flat(&self, py: Python<'_>, texts: Vec<String>) -> (Vec<u32>, Vec<u64>) {
        py.detach(|| {
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            self.inner.encode_batch_flat(&refs)
        })
    }

    pub fn encode_string_tensor(&self, py: Python<'_>, tensor: &PyStringTensor) -> Vec<Vec<u32>> {
        let st = tensor.inner.clone();
        py.detach(|| self.inner.encode_string_tensor(&st))
    }

    pub fn encode_string_tensor_flat(
        &self,
        py: Python<'_>,
        tensor: &PyStringTensor,
    ) -> (Vec<u32>, Vec<u64>) {
        let st = tensor.inner.clone();
        py.detach(|| self.inner.encode_string_tensor_flat(&st))
    }

    #[pyo3(signature = (ids, skip_special_tokens=true))]
    pub fn decode(&self, py: Python<'_>, ids: Vec<u32>, skip_special_tokens: bool) -> String {
        py.detach(|| self.inner.decode(&ids, skip_special_tokens))
    }

    #[pyo3(signature = (batches, skip_special_tokens=true))]
    pub fn decode_batch(
        &self,
        py: Python<'_>,
        batches: Vec<Vec<u32>>,
        skip_special_tokens: bool,
    ) -> Vec<String> {
        py.detach(|| self.inner.decode_batch(&batches, skip_special_tokens))
    }

    #[pyo3(signature = (flat_ids, offsets, skip_special_tokens=true))]
    pub fn decode_flat_to_string_tensor(
        &self,
        py: Python<'_>,
        flat_ids: Vec<u32>,
        offsets: Vec<u64>,
        skip_special_tokens: bool,
    ) -> PyResult<PyStringTensor> {
        let st = py
            .detach(|| {
                self.inner
                    .decode_flat_to_string_tensor(&flat_ids, &offsets, skip_special_tokens)
            })
            .map_err(to_py_err)?;
        Ok(PyStringTensor { inner: st })
    }
}
