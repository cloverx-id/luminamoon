mod image;
mod image_blobs;
mod image_funcs;
mod lune;
mod packed_bytes;
mod pipeline;
mod state;
mod text;
mod tokenizer;
mod unigram;
mod wal;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::error::DataLoaderError;

pub use image::PyLuneImage;
pub use image_funcs::{
    PyImageShardReader, dhash_hamming, dhash_image_blobs, filter_image_headers, fused_cutmix_cpu,
    fused_image_preprocess_cpu, fused_mixup_cpu, inspect_image_headers, pack_image_shard,
};
pub use lune::{PyLuneReader, PyLuneWriter, is_lune_file};
pub use packed_bytes::{
    packed_bytes_ascii_lower_into, packed_bytes_hash64_into, packed_bytes_histogram_into,
    packed_bytes_is_ascii_into, packed_bytes_pack_dense_into, packed_bytes_unpack_dense_into,
};
pub use pipeline::{
    clean_batch_records, clean_single_record, dataloader_cpu_isa, extract_py_columns_table,
    fused_pipeline_process_batch, fused_pipeline_process_batch_indexed, serialize_table_to_bytes,
    suggest_closest_matches,
};
pub use state::{PyStateTracker, PyStreamCoordinate, PyStreamDeduplicator};
pub use text::{PyMinHashDeduplicator, PyQualityFilter, PyStringTensor};
pub use tokenizer::{PyEncodedTokenBuffer, PyFastBPETokenizer};
pub use unigram::PyUnigramTokenizer;

pub(super) fn to_py_err(err: DataLoaderError) -> PyErr {
    match err {
        DataLoaderError::InvalidConfig(msg) | DataLoaderError::ColumnNotFound(msg) => {
            PyValueError::new_err(msg)
        }
        DataLoaderError::InvalidCoordinate => PyValueError::new_err(err.to_string()),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

pub fn register_dataloader_module(parent_module: &Bound<'_, PyModule>) -> PyResult<()> {
    parent_module.add_class::<PyStreamCoordinate>()?;
    parent_module.add_class::<PyStreamDeduplicator>()?;
    parent_module.add_class::<PyStateTracker>()?;
    parent_module.add_class::<PyQualityFilter>()?;
    parent_module.add_class::<PyMinHashDeduplicator>()?;
    parent_module.add_class::<PyStringTensor>()?;
    parent_module.add("StringTensor", parent_module.getattr("LuneString")?)?;
    parent_module.add_class::<PyFastBPETokenizer>()?;
    parent_module.add_class::<PyEncodedTokenBuffer>()?;
    parent_module.add_class::<PyUnigramTokenizer>()?;
    parent_module.add_class::<PyLuneImage>()?;
    parent_module.add_class::<PyImageShardReader>()?;
    parent_module.add_class::<PyLuneWriter>()?;
    parent_module.add_class::<PyLuneReader>()?;
    parent_module.add_function(wrap_pyfunction!(is_lune_file, parent_module)?)?;
    parent_module.add_function(wrap_pyfunction!(inspect_image_headers, parent_module)?)?;
    parent_module.add_function(wrap_pyfunction!(filter_image_headers, parent_module)?)?;
    parent_module.add_function(wrap_pyfunction!(dhash_image_blobs, parent_module)?)?;
    parent_module.add_function(wrap_pyfunction!(dhash_hamming, parent_module)?)?;
    parent_module.add_function(wrap_pyfunction!(fused_image_preprocess_cpu, parent_module)?)?;
    parent_module.add_function(wrap_pyfunction!(fused_mixup_cpu, parent_module)?)?;
    parent_module.add_function(wrap_pyfunction!(fused_cutmix_cpu, parent_module)?)?;
    parent_module.add_function(wrap_pyfunction!(pack_image_shard, parent_module)?)?;
    parent_module.add_function(wrap_pyfunction!(dataloader_cpu_isa, parent_module)?)?;
    parent_module.add_function(wrap_pyfunction!(suggest_closest_matches, parent_module)?)?;
    parent_module.add_function(wrap_pyfunction!(serialize_table_to_bytes, parent_module)?)?;
    parent_module.add_function(wrap_pyfunction!(clean_single_record, parent_module)?)?;
    parent_module.add_function(wrap_pyfunction!(clean_batch_records, parent_module)?)?;
    parent_module.add_function(wrap_pyfunction!(
        fused_pipeline_process_batch,
        parent_module
    )?)?;
    parent_module.add_function(wrap_pyfunction!(
        fused_pipeline_process_batch_indexed,
        parent_module
    )?)?;
    parent_module.add_function(wrap_pyfunction!(
        packed_bytes_ascii_lower_into,
        parent_module
    )?)?;
    parent_module.add_function(wrap_pyfunction!(
        packed_bytes_unpack_dense_into,
        parent_module
    )?)?;
    parent_module.add_function(wrap_pyfunction!(
        packed_bytes_pack_dense_into,
        parent_module
    )?)?;
    parent_module.add_function(wrap_pyfunction!(packed_bytes_hash64_into, parent_module)?)?;
    parent_module.add_function(wrap_pyfunction!(packed_bytes_is_ascii_into, parent_module)?)?;
    parent_module.add_function(wrap_pyfunction!(
        packed_bytes_histogram_into,
        parent_module
    )?)?;
    Ok(())
}
