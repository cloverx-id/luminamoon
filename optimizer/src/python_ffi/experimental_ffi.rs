#[cfg(not(feature = "experimental"))]
use pyo3::exceptions::PyRuntimeError;
#[cfg(feature = "experimental")]
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

#[pyfunction]
pub fn is_experimental_rust_available_pyo3() -> bool {
    cfg!(feature = "experimental")
}

#[cfg(feature = "experimental")]
#[pyfunction]
pub fn exp_h16_inplace_f32_pyo3(data: Vec<f32>) -> PyResult<Vec<f32>> {
    let mut out = data;
    luminav_experimental::nn::h16_blocks_inplace(&mut out).map_err(PyValueError::new_err)?;
    Ok(out)
}

#[cfg(not(feature = "experimental"))]
#[pyfunction]
pub fn exp_h16_inplace_f32_pyo3(_data: Vec<f32>) -> PyResult<Vec<f32>> {
    Err(PyRuntimeError::new_err(
        "luminav-experimental was not enabled at compile time (rebuild with --features experimental).",
    ))
}

#[cfg(feature = "experimental")]
#[pyfunction]
pub fn exp_f2_hash_batch_pyo3(
    num_shards: usize,
    seed: u64,
    keys: Vec<u64>,
) -> PyResult<Vec<usize>> {
    let hasher = luminav_experimental::data::F2LinearHasher::from_seed(num_shards, seed)
        .map_err(PyValueError::new_err)?;
    Ok(keys.into_iter().map(|k| hasher.partition_one(k)).collect())
}

#[cfg(not(feature = "experimental"))]
#[pyfunction]
pub fn exp_f2_hash_batch_pyo3(
    _num_shards: usize,
    _seed: u64,
    _keys: Vec<u64>,
) -> PyResult<Vec<usize>> {
    Err(PyRuntimeError::new_err(
        "luminav-experimental was not enabled at compile time (rebuild with --features experimental).",
    ))
}

#[cfg(feature = "experimental")]
#[pyfunction]
pub fn exp_compress_bf16_lmz1_pyo3<'py>(py: Python<'py>, bits: Vec<u16>) -> Bound<'py, PyBytes> {
    let payload = luminav_experimental::data::compress_bf16_bits(&bits);
    PyBytes::new(py, &payload)
}

#[cfg(not(feature = "experimental"))]
#[pyfunction]
pub fn exp_compress_bf16_lmz1_pyo3<'py>(
    _py: Python<'py>,
    _bits: Vec<u16>,
) -> PyResult<Bound<'py, PyBytes>> {
    Err(PyRuntimeError::new_err(
        "luminav-experimental was not enabled at compile time (rebuild with --features experimental).",
    ))
}

#[cfg(feature = "experimental")]
#[pyfunction]
pub fn exp_decompress_bf16_lmz1_pyo3(
    payload: &[u8],
    max_output_bytes: usize,
) -> PyResult<Vec<u16>> {
    luminav_experimental::data::decompress_bf16_bits(payload, max_output_bytes)
        .map_err(PyValueError::new_err)
}

#[cfg(not(feature = "experimental"))]
#[pyfunction]
pub fn exp_decompress_bf16_lmz1_pyo3(
    _payload: &[u8],
    _max_output_bytes: usize,
) -> PyResult<Vec<u16>> {
    Err(PyRuntimeError::new_err(
        "luminav-experimental was not enabled at compile time (rebuild with --features experimental).",
    ))
}

#[cfg(feature = "experimental")]
#[pyfunction]
pub fn exp_tmac_2bit_gemv_f32_pyo3(
    x: Vec<f32>,
    packed_rows: &[u8],
    row_scales: Vec<f32>,
    out_features: usize,
) -> PyResult<Vec<f32>> {
    luminav_experimental::nn::tmac_2bit_gemv(&x, packed_rows, &row_scales, out_features)
        .map_err(PyValueError::new_err)
}

#[cfg(not(feature = "experimental"))]
#[pyfunction]
pub fn exp_tmac_2bit_gemv_f32_pyo3(
    _x: Vec<f32>,
    _packed_rows: &[u8],
    _row_scales: Vec<f32>,
    _out_features: usize,
) -> PyResult<Vec<f32>> {
    Err(PyRuntimeError::new_err(
        "luminav-experimental was not enabled at compile time (rebuild with --features experimental).",
    ))
}

type PackedFp8StepOutput = (Vec<u16>, Vec<u16>, Vec<i8>, Vec<i8>);

#[cfg(feature = "experimental")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn exp_t2_l1_fp8_packed16_bf16_step_pyo3(
    mut w_bf16: Vec<u16>,
    g_bf16: Vec<u16>,
    mut ms_packed16: Vec<u16>,
    mut m_exp: Vec<i8>,
    mut s_exp: Vec<i8>,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
    var_temper: f32,
    step_num: u64,
    use_rtv: bool,
    use_bound: bool,
    use_cautious: bool,
    use_cwd: bool,
) -> PyResult<PackedFp8StepOutput> {
    let cfg = luminav_experimental::fp8_simd::T2L1Fp8Config {
        lr,
        beta1,
        beta2,
        eps,
        wd,
        var_temper,
        step_num,
        use_rtv,
        use_bound,
        use_cautious,
        use_cwd,
    };
    luminav_experimental::fp8_simd::step_t2_l1_fp8_packed16_bf16(
        &mut w_bf16,
        &g_bf16,
        &mut ms_packed16,
        &mut m_exp,
        &mut s_exp,
        cfg,
    )
    .map_err(PyValueError::new_err)?;
    Ok((w_bf16, ms_packed16, m_exp, s_exp))
}

#[cfg(not(feature = "experimental"))]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn exp_t2_l1_fp8_packed16_bf16_step_pyo3(
    _w_bf16: Vec<u16>,
    _g_bf16: Vec<u16>,
    _ms_packed16: Vec<u16>,
    _m_exp: Vec<i8>,
    _s_exp: Vec<i8>,
    _lr: f32,
    _beta1: f32,
    _beta2: f32,
    _eps: f32,
    _wd: f32,
    _var_temper: f32,
    _step_num: u64,
    _use_rtv: bool,
    _use_bound: bool,
    _use_cautious: bool,
    _use_cwd: bool,
) -> PyResult<PackedFp8StepOutput> {
    Err(PyRuntimeError::new_err(
        "luminav-experimental was not enabled at compile time (rebuild with --features experimental).",
    ))
}
