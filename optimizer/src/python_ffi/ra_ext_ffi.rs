use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use luminav_core::DTypeMode;
use luminav_simd::{
    dynamic_ra_erf_batch_f32, dynamic_ra_tanh_batch_f32, hadamard_h16_batch_f32,
    hadamard_ranorm_h16_batch_f32, hnet_ema_scan_bwd_f32, hnet_ema_scan_fwd_f32, pos_ra_gate_slice,
    quantize_e8m0_f32, quantize_fp4_2d_f32, ra_erf_slice, ra_gelu_bwd_slice, ra_gelu_slice,
    tmac_2bit_gemv_batch_f32,
};

use super::extract::{extract_tensor_info, extract_tensor_info_mut};
use super::ra_ffi::{check_disjoint_bytes, check_non_null, check_positive_finite};

fn extract_optional_f32_param<'py>(
    param: Option<Bound<'py, PyAny>>,
    name: &str,
    expected_len: usize,
    out_ptr: usize,
    out_bytes: usize,
) -> PyResult<Option<(usize, usize)>> {
    if let Some(t) = param {
        let (ptr, len, dtype) = extract_tensor_info(&t, name)?;
        if dtype != DTypeMode::Float32 {
            return Err(PyValueError::new_err(format!(
                "Parameter '{name}' must have dtype float32."
            )));
        }
        if len != expected_len {
            return Err(PyValueError::new_err(format!(
                "Parameter '{name}' length {len} must match cols {expected_len}."
            )));
        }
        check_non_null(ptr, len, name)?;
        check_disjoint_bytes(
            ptr,
            len.saturating_mul(std::mem::size_of::<f32>()),
            name,
            out_ptr,
            out_bytes,
            "output",
        )?;
        Ok(Some((ptr, len)))
    } else {
        Ok(None)
    }
}

#[pyfunction]
pub fn ra_gelu_f32_pyo3<'py>(
    py: Python<'py>,
    input: Bound<'py, PyAny>,
    output: Bound<'py, PyAny>,
) -> PyResult<()> {
    let (in_ptr, in_len, in_dtype) = extract_tensor_info(&input, "input")?;
    let (out_ptr, out_len, out_dtype) = extract_tensor_info_mut(&output, "output")?;
    if in_dtype != DTypeMode::Float32 || out_dtype != DTypeMode::Float32 {
        return Err(PyValueError::new_err(
            "ra_gelu_f32_pyo3 requires float32 tensors.",
        ));
    }
    if in_len != out_len {
        return Err(PyValueError::new_err(
            "Input and output lengths must match.",
        ));
    }
    if in_len == 0 {
        return Ok(());
    }
    let bytes = in_len.saturating_mul(std::mem::size_of::<f32>());
    check_non_null(in_ptr, in_len, "input")?;
    check_non_null(out_ptr, out_len, "output")?;
    check_disjoint_bytes(in_ptr, bytes, "input", out_ptr, bytes, "output")?;
    py.detach(|| {
        let i = unsafe { std::slice::from_raw_parts(in_ptr as *const f32, in_len) };
        let o = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, out_len) };
        ra_gelu_slice(i, o);
    });
    Ok(())
}

#[pyfunction]
pub fn ra_gelu_bwd_f32_pyo3<'py>(
    py: Python<'py>,
    grad_out: Bound<'py, PyAny>,
    input: Bound<'py, PyAny>,
    dx: Bound<'py, PyAny>,
) -> PyResult<()> {
    let (g_ptr, g_len, g_dtype) = extract_tensor_info(&grad_out, "grad_out")?;
    let (in_ptr, in_len, in_dtype) = extract_tensor_info(&input, "input")?;
    let (dx_ptr, dx_len, dx_dtype) = extract_tensor_info_mut(&dx, "dx")?;
    if g_dtype != DTypeMode::Float32
        || in_dtype != DTypeMode::Float32
        || dx_dtype != DTypeMode::Float32
    {
        return Err(PyValueError::new_err(
            "ra_gelu_bwd_f32_pyo3 requires float32 tensors.",
        ));
    }
    if g_len != in_len || dx_len != in_len {
        return Err(PyValueError::new_err(
            "Input, grad_out, and dx lengths must match.",
        ));
    }
    if in_len == 0 {
        return Ok(());
    }
    let bytes = in_len.saturating_mul(std::mem::size_of::<f32>());
    check_non_null(g_ptr, g_len, "grad_out")?;
    check_non_null(in_ptr, in_len, "input")?;
    check_non_null(dx_ptr, dx_len, "dx")?;
    check_disjoint_bytes(g_ptr, bytes, "grad_out", dx_ptr, bytes, "dx")?;
    check_disjoint_bytes(in_ptr, bytes, "input", dx_ptr, bytes, "dx")?;
    py.detach(|| {
        let g = unsafe { std::slice::from_raw_parts(g_ptr as *const f32, g_len) };
        let i = unsafe { std::slice::from_raw_parts(in_ptr as *const f32, in_len) };
        let d = unsafe { std::slice::from_raw_parts_mut(dx_ptr as *mut f32, dx_len) };
        ra_gelu_bwd_slice(g, i, d);
    });
    Ok(())
}

#[pyfunction]
pub fn ra_erf_f32_pyo3<'py>(
    py: Python<'py>,
    input: Bound<'py, PyAny>,
    output: Bound<'py, PyAny>,
) -> PyResult<()> {
    let (in_ptr, in_len, in_dtype) = extract_tensor_info(&input, "input")?;
    let (out_ptr, out_len, out_dtype) = extract_tensor_info_mut(&output, "output")?;
    if in_dtype != DTypeMode::Float32 || out_dtype != DTypeMode::Float32 {
        return Err(PyValueError::new_err(
            "ra_erf_f32_pyo3 requires float32 tensors.",
        ));
    }
    if in_len != out_len {
        return Err(PyValueError::new_err(
            "Input and output lengths must match.",
        ));
    }
    if in_len == 0 {
        return Ok(());
    }
    let bytes = in_len.saturating_mul(std::mem::size_of::<f32>());
    check_non_null(in_ptr, in_len, "input")?;
    check_non_null(out_ptr, out_len, "output")?;
    check_disjoint_bytes(in_ptr, bytes, "input", out_ptr, bytes, "output")?;
    py.detach(|| {
        let i = unsafe { std::slice::from_raw_parts(in_ptr as *const f32, in_len) };
        let o = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, out_len) };
        ra_erf_slice(i, o);
    });
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn dynamic_ra_tanh_f32_pyo3<'py>(
    py: Python<'py>,
    input: Bound<'py, PyAny>,
    output: Bound<'py, PyAny>,
    alpha: f32,
    shift: f32,
    weight: Option<Bound<'py, PyAny>>,
    bias: Option<Bound<'py, PyAny>>,
    cols: usize,
    b: f32,
) -> PyResult<()> {
    check_positive_finite(b, "b")?;
    let (in_ptr, in_len, in_dtype) = extract_tensor_info(&input, "input")?;
    let (out_ptr, out_len, out_dtype) = extract_tensor_info_mut(&output, "output")?;
    if in_dtype != DTypeMode::Float32 || out_dtype != DTypeMode::Float32 {
        return Err(PyValueError::new_err(
            "dynamic_ra_tanh_f32_pyo3 requires float32 tensors.",
        ));
    }
    if in_len != out_len || cols == 0 || !in_len.is_multiple_of(cols) {
        return Err(PyValueError::new_err(
            "Input/output lengths must be a multiple of cols.",
        ));
    }
    if in_len == 0 {
        return Ok(());
    }
    let out_bytes = out_len.saturating_mul(std::mem::size_of::<f32>());
    check_non_null(in_ptr, in_len, "input")?;
    check_non_null(out_ptr, out_len, "output")?;
    check_disjoint_bytes(in_ptr, out_bytes, "input", out_ptr, out_bytes, "output")?;
    let w_info = extract_optional_f32_param(weight, "weight", cols, out_ptr, out_bytes)?;
    let b_info = extract_optional_f32_param(bias, "bias", cols, out_ptr, out_bytes)?;
    let rows = in_len / cols;
    py.detach(|| {
        let i = unsafe { std::slice::from_raw_parts(in_ptr as *const f32, in_len) };
        let o = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, out_len) };
        let w = w_info.map(|(p, l)| unsafe { std::slice::from_raw_parts(p as *const f32, l) });
        let bi = b_info.map(|(p, l)| unsafe { std::slice::from_raw_parts(p as *const f32, l) });
        dynamic_ra_tanh_batch_f32(i, o, alpha, shift, w, bi, rows, cols, b);
    });
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn dynamic_ra_erf_f32_pyo3<'py>(
    py: Python<'py>,
    input: Bound<'py, PyAny>,
    output: Bound<'py, PyAny>,
    alpha: f32,
    shift: f32,
    weight: Option<Bound<'py, PyAny>>,
    bias: Option<Bound<'py, PyAny>>,
    cols: usize,
) -> PyResult<()> {
    let (in_ptr, in_len, in_dtype) = extract_tensor_info(&input, "input")?;
    let (out_ptr, out_len, out_dtype) = extract_tensor_info_mut(&output, "output")?;
    if in_dtype != DTypeMode::Float32 || out_dtype != DTypeMode::Float32 {
        return Err(PyValueError::new_err(
            "dynamic_ra_erf_f32_pyo3 requires float32 tensors.",
        ));
    }
    if in_len != out_len || cols == 0 || !in_len.is_multiple_of(cols) {
        return Err(PyValueError::new_err(
            "Input/output lengths must be a multiple of cols.",
        ));
    }
    if in_len == 0 {
        return Ok(());
    }
    let out_bytes = out_len.saturating_mul(std::mem::size_of::<f32>());
    check_non_null(in_ptr, in_len, "input")?;
    check_non_null(out_ptr, out_len, "output")?;
    check_disjoint_bytes(in_ptr, out_bytes, "input", out_ptr, out_bytes, "output")?;
    let w_info = extract_optional_f32_param(weight, "weight", cols, out_ptr, out_bytes)?;
    let b_info = extract_optional_f32_param(bias, "bias", cols, out_ptr, out_bytes)?;
    let rows = in_len / cols;
    py.detach(|| {
        let i = unsafe { std::slice::from_raw_parts(in_ptr as *const f32, in_len) };
        let o = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, out_len) };
        let w = w_info.map(|(p, l)| unsafe { std::slice::from_raw_parts(p as *const f32, l) });
        let bi = b_info.map(|(p, l)| unsafe { std::slice::from_raw_parts(p as *const f32, l) });
        dynamic_ra_erf_batch_f32(i, o, alpha, shift, w, bi, rows, cols);
    });
    Ok(())
}

#[pyfunction]
pub fn hadamard_h16_f32_pyo3<'py>(
    py: Python<'py>,
    input: Bound<'py, PyAny>,
    output: Bound<'py, PyAny>,
) -> PyResult<()> {
    let (in_ptr, in_len, in_dtype) = extract_tensor_info(&input, "input")?;
    let (out_ptr, out_len, out_dtype) = extract_tensor_info_mut(&output, "output")?;
    if in_dtype != DTypeMode::Float32 || out_dtype != DTypeMode::Float32 {
        return Err(PyValueError::new_err(
            "hadamard_h16_f32_pyo3 requires float32 tensors.",
        ));
    }
    if in_len != out_len || !in_len.is_multiple_of(16) {
        return Err(PyValueError::new_err(
            "Input/output lengths must match and be divisible by 16.",
        ));
    }
    if in_len == 0 {
        return Ok(());
    }
    let bytes = in_len.saturating_mul(std::mem::size_of::<f32>());
    check_non_null(in_ptr, in_len, "input")?;
    check_non_null(out_ptr, out_len, "output")?;
    check_disjoint_bytes(in_ptr, bytes, "input", out_ptr, bytes, "output")?;
    py.detach(|| {
        let i = unsafe { std::slice::from_raw_parts(in_ptr as *const f32, in_len) };
        let o = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, out_len) };
        hadamard_h16_batch_f32(i, o);
    });
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn hadamard_ranorm_h16_f32_pyo3<'py>(
    py: Python<'py>,
    input: Bound<'py, PyAny>,
    output: Bound<'py, PyAny>,
    weight: Option<Bound<'py, PyAny>>,
    bias: Option<Bound<'py, PyAny>>,
    cols: usize,
    eps: f32,
    inverse_transform: bool,
) -> PyResult<()> {
    check_positive_finite(eps, "eps")?;
    let (in_ptr, in_len, in_dtype) = extract_tensor_info(&input, "input")?;
    let (out_ptr, out_len, out_dtype) = extract_tensor_info_mut(&output, "output")?;
    if in_dtype != DTypeMode::Float32 || out_dtype != DTypeMode::Float32 {
        return Err(PyValueError::new_err(
            "hadamard_ranorm_h16_f32_pyo3 requires float32 tensors.",
        ));
    }
    if in_len != out_len || cols == 0 || !cols.is_multiple_of(16) || !in_len.is_multiple_of(cols) {
        return Err(PyValueError::new_err(
            "Invalid shape for hadamard_ranorm_h16_f32_pyo3.",
        ));
    }
    if in_len == 0 {
        return Ok(());
    }
    let out_bytes = out_len.saturating_mul(std::mem::size_of::<f32>());
    check_non_null(in_ptr, in_len, "input")?;
    check_non_null(out_ptr, out_len, "output")?;
    check_disjoint_bytes(in_ptr, out_bytes, "input", out_ptr, out_bytes, "output")?;
    let w_info = extract_optional_f32_param(weight, "weight", cols, out_ptr, out_bytes)?;
    let b_info = extract_optional_f32_param(bias, "bias", cols, out_ptr, out_bytes)?;
    let rows = in_len / cols;
    py.detach(|| {
        let i = unsafe { std::slice::from_raw_parts(in_ptr as *const f32, in_len) };
        let o = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, out_len) };
        let w = w_info.map(|(p, l)| unsafe { std::slice::from_raw_parts(p as *const f32, l) });
        let bi = b_info.map(|(p, l)| unsafe { std::slice::from_raw_parts(p as *const f32, l) });
        hadamard_ranorm_h16_batch_f32(i, o, w, bi, rows, cols, eps, inverse_transform);
    });
    Ok(())
}

#[pyfunction]
pub fn quantize_e8m0_f32_pyo3<'py>(
    py: Python<'py>,
    input: Bound<'py, PyAny>,
    output: Bound<'py, PyAny>,
    block_size: usize,
    is_fp16: bool,
) -> PyResult<()> {
    let (in_ptr, in_len, in_dtype) = extract_tensor_info(&input, "input")?;
    let (out_ptr, out_len, out_dtype) = extract_tensor_info_mut(&output, "output")?;
    if in_dtype != DTypeMode::Float32 || out_dtype != DTypeMode::Float32 {
        return Err(PyValueError::new_err(
            "quantize_e8m0_f32_pyo3 requires float32 tensors.",
        ));
    }
    if in_len != out_len || block_size == 0 {
        return Err(PyValueError::new_err(
            "Invalid length or block_size for quantize_e8m0_f32_pyo3.",
        ));
    }
    if in_len == 0 {
        return Ok(());
    }
    let bytes = in_len.saturating_mul(std::mem::size_of::<f32>());
    check_non_null(in_ptr, in_len, "input")?;
    check_non_null(out_ptr, out_len, "output")?;
    check_disjoint_bytes(in_ptr, bytes, "input", out_ptr, bytes, "output")?;
    py.detach(|| {
        let i = unsafe { std::slice::from_raw_parts(in_ptr as *const f32, in_len) };
        let o = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, out_len) };
        quantize_e8m0_f32(i, o, block_size, is_fp16);
    });
    Ok(())
}

#[pyfunction]
pub fn quantize_fp4_2d_f32_pyo3<'py>(
    py: Python<'py>,
    input: Bound<'py, PyAny>,
    output: Bound<'py, PyAny>,
    rows: usize,
    cols: usize,
    block_size: usize,
) -> PyResult<()> {
    let (in_ptr, in_len, in_dtype) = extract_tensor_info(&input, "input")?;
    let (out_ptr, out_len, out_dtype) = extract_tensor_info_mut(&output, "output")?;
    if in_dtype != DTypeMode::Float32 || out_dtype != DTypeMode::Float32 {
        return Err(PyValueError::new_err(
            "quantize_fp4_2d_f32_pyo3 requires float32 tensors.",
        ));
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| PyValueError::new_err("rows * cols overflow"))?;
    if in_len != expected || out_len != expected || block_size == 0 {
        return Err(PyValueError::new_err(
            "Invalid shape or block_size for quantize_fp4_2d_f32_pyo3.",
        ));
    }
    if expected == 0 {
        return Ok(());
    }
    let bytes = expected.saturating_mul(std::mem::size_of::<f32>());
    check_non_null(in_ptr, in_len, "input")?;
    check_non_null(out_ptr, out_len, "output")?;
    check_disjoint_bytes(in_ptr, bytes, "input", out_ptr, bytes, "output")?;
    py.detach(|| {
        let i = unsafe { std::slice::from_raw_parts(in_ptr as *const f32, in_len) };
        let o = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, out_len) };
        quantize_fp4_2d_f32(i, o, rows, cols, block_size);
    });
    Ok(())
}

#[pyfunction]
pub fn pos_ra_gate_f32_pyo3<'py>(
    py: Python<'py>,
    input: Bound<'py, PyAny>,
    output: Bound<'py, PyAny>,
    b: f32,
) -> PyResult<()> {
    check_positive_finite(b, "b")?;
    let (in_ptr, in_len, in_dtype) = extract_tensor_info(&input, "input")?;
    let (out_ptr, out_len, out_dtype) = extract_tensor_info_mut(&output, "output")?;
    if in_dtype != DTypeMode::Float32 || out_dtype != DTypeMode::Float32 {
        return Err(PyValueError::new_err(
            "pos_ra_gate_f32_pyo3 requires float32 tensors.",
        ));
    }
    if in_len != out_len {
        return Err(PyValueError::new_err(
            "Input and output lengths must match.",
        ));
    }
    if in_len == 0 {
        return Ok(());
    }
    let bytes = in_len.saturating_mul(std::mem::size_of::<f32>());
    check_non_null(in_ptr, in_len, "input")?;
    check_non_null(out_ptr, out_len, "output")?;
    check_disjoint_bytes(in_ptr, bytes, "input", out_ptr, bytes, "output")?;
    py.detach(|| {
        let i = unsafe { std::slice::from_raw_parts(in_ptr as *const f32, in_len) };
        let o = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, out_len) };
        pos_ra_gate_slice(i, o, b);
    });
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn tmac_2bit_gemv_batch_f32_pyo3<'py>(
    py: Python<'py>,
    x: Bound<'py, PyAny>,
    packed_weights: Bound<'py, PyAny>,
    row_scales: Bound<'py, PyAny>,
    bias: Option<Bound<'py, PyAny>>,
    output: Bound<'py, PyAny>,
    batch: usize,
    in_features: usize,
    out_features: usize,
) -> PyResult<()> {
    let (x_ptr, x_len, x_dtype) = extract_tensor_info(&x, "x")?;
    let (s_ptr, s_len, s_dtype) = extract_tensor_info(&row_scales, "row_scales")?;
    let (o_ptr, o_len, o_dtype) = extract_tensor_info_mut(&output, "output")?;
    if x_dtype != DTypeMode::Float32
        || s_dtype != DTypeMode::Float32
        || o_dtype != DTypeMode::Float32
    {
        return Err(PyValueError::new_err(
            "tmac_2bit_gemv_batch_f32_pyo3 requires float32 x, row_scales, and output.",
        ));
    }
    let packed_cols = in_features.div_ceil(4);
    let expected_pw = out_features
        .checked_mul(packed_cols)
        .ok_or_else(|| PyValueError::new_err("packed_weights size overflow"))?;
    let expected_x = batch
        .checked_mul(in_features)
        .ok_or_else(|| PyValueError::new_err("x size overflow"))?;
    let expected_o = batch
        .checked_mul(out_features)
        .ok_or_else(|| PyValueError::new_err("output size overflow"))?;
    if x_len != expected_x || s_len != out_features || o_len != expected_o {
        return Err(PyValueError::new_err(
            "Shape mismatch in tmac_2bit_gemv_batch_f32_pyo3.",
        ));
    }
    if packed_weights.hasattr("__cuda_array_interface__")?
        || !packed_weights
            .call_method0("is_contiguous")?
            .extract::<bool>()?
    {
        return Err(PyValueError::new_err(
            "packed_weights must be a contiguous CPU uint8 tensor.",
        ));
    }
    if let Ok(dev) = packed_weights.getattr("device") {
        let dev_type = dev
            .getattr("type")
            .and_then(|t| t.extract::<String>())
            .unwrap_or_default();
        if !dev_type.eq_ignore_ascii_case("cpu") {
            return Err(PyValueError::new_err("packed_weights must reside on CPU."));
        }
    }
    let pw_dtype = packed_weights.getattr("dtype")?.str()?.to_string();
    if pw_dtype != "torch.uint8" {
        return Err(PyValueError::new_err(
            "packed_weights must have dtype torch.uint8.",
        ));
    }
    let pw_len: usize = packed_weights.call_method0("numel")?.extract()?;
    if pw_len != expected_pw {
        return Err(PyValueError::new_err("packed_weights length mismatch."));
    }
    let pw_ptr: usize = packed_weights.call_method0("data_ptr")?.extract()?;
    if batch == 0 || out_features == 0 {
        return Ok(());
    }
    let out_bytes = expected_o.saturating_mul(std::mem::size_of::<f32>());
    check_non_null(x_ptr, x_len, "x")?;
    check_non_null(pw_ptr, pw_len, "packed_weights")?;
    check_non_null(s_ptr, s_len, "row_scales")?;
    check_non_null(o_ptr, o_len, "output")?;
    check_disjoint_bytes(
        x_ptr,
        x_len.saturating_mul(std::mem::size_of::<f32>()),
        "x",
        o_ptr,
        out_bytes,
        "output",
    )?;
    check_disjoint_bytes(pw_ptr, pw_len, "packed_weights", o_ptr, out_bytes, "output")?;
    check_disjoint_bytes(
        s_ptr,
        s_len.saturating_mul(std::mem::size_of::<f32>()),
        "row_scales",
        o_ptr,
        out_bytes,
        "output",
    )?;
    let b_info = extract_optional_f32_param(bias, "bias", out_features, o_ptr, out_bytes)?;
    py.detach(|| {
        let xs = unsafe {
            let ptr = if x_len == 0 {
                std::ptr::NonNull::<f32>::dangling().as_ptr()
            } else {
                x_ptr as *const f32
            };
            std::slice::from_raw_parts(ptr, x_len)
        };
        let pw = unsafe {
            let ptr = if pw_len == 0 {
                std::ptr::NonNull::<u8>::dangling().as_ptr()
            } else {
                pw_ptr as *const u8
            };
            std::slice::from_raw_parts(ptr, pw_len)
        };
        let sc = unsafe { std::slice::from_raw_parts(s_ptr as *const f32, s_len) };
        let bi = b_info.map(|(p, l)| unsafe { std::slice::from_raw_parts(p as *const f32, l) });
        let out = unsafe { std::slice::from_raw_parts_mut(o_ptr as *mut f32, o_len) };
        tmac_2bit_gemv_batch_f32(xs, pw, sc, bi, out, batch, in_features, out_features);
    });
    Ok(())
}

#[pyfunction]
pub fn hnet_ema_scan_fwd_f32_pyo3<'py>(
    py: Python<'py>,
    z: Bound<'py, PyAny>,
    p: Bound<'py, PyAny>,
    output: Bound<'py, PyAny>,
    batch: usize,
    m: usize,
    d: usize,
) -> PyResult<()> {
    let (z_ptr, z_len, z_dt) = extract_tensor_info(&z, "z")?;
    let (p_ptr, p_len, p_dt) = extract_tensor_info(&p, "p")?;
    let (o_ptr, o_len, o_dt) = extract_tensor_info_mut(&output, "output")?;
    if z_dt != DTypeMode::Float32 || p_dt != DTypeMode::Float32 || o_dt != DTypeMode::Float32 {
        return Err(PyValueError::new_err(
            "hnet_ema_scan_fwd_f32_pyo3 requires float32 tensors.",
        ));
    }
    let bmd = batch
        .checked_mul(m)
        .and_then(|v| v.checked_mul(d))
        .ok_or_else(|| PyValueError::new_err("size overflow"))?;
    let bm = batch
        .checked_mul(m)
        .ok_or_else(|| PyValueError::new_err("size overflow"))?;
    if z_len != bmd || o_len != bmd || p_len != bm {
        return Err(PyValueError::new_err(
            "Shape mismatch in hnet_ema_scan_fwd_f32_pyo3.",
        ));
    }
    let bytes = bmd.saturating_mul(std::mem::size_of::<f32>());
    check_non_null(z_ptr, z_len, "z")?;
    check_non_null(p_ptr, p_len, "p")?;
    check_non_null(o_ptr, o_len, "output")?;
    check_disjoint_bytes(z_ptr, bytes, "z", o_ptr, bytes, "output")?;
    py.detach(|| {
        let zs = unsafe { std::slice::from_raw_parts(z_ptr as *const f32, z_len) };
        let ps = unsafe { std::slice::from_raw_parts(p_ptr as *const f32, p_len) };
        let os = unsafe { std::slice::from_raw_parts_mut(o_ptr as *mut f32, o_len) };
        hnet_ema_scan_fwd_f32(zs, ps, os, batch, m, d);
    });
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn hnet_ema_scan_bwd_f32_pyo3<'py>(
    py: Python<'py>,
    grad_out: Bound<'py, PyAny>,
    z: Bound<'py, PyAny>,
    p: Bound<'py, PyAny>,
    out: Bound<'py, PyAny>,
    dz: Bound<'py, PyAny>,
    dp: Bound<'py, PyAny>,
    batch: usize,
    m: usize,
    d: usize,
) -> PyResult<()> {
    let (go_ptr, go_len, go_dt) = extract_tensor_info(&grad_out, "grad_out")?;
    let (z_ptr, z_len, z_dt) = extract_tensor_info(&z, "z")?;
    let (p_ptr, p_len, p_dt) = extract_tensor_info(&p, "p")?;
    let (o_ptr, o_len, o_dt) = extract_tensor_info(&out, "out")?;
    let (dz_ptr, dz_len, dz_dt) = extract_tensor_info_mut(&dz, "dz")?;
    let (dp_ptr, dp_len, dp_dt) = extract_tensor_info_mut(&dp, "dp")?;
    if go_dt != DTypeMode::Float32
        || z_dt != DTypeMode::Float32
        || p_dt != DTypeMode::Float32
        || o_dt != DTypeMode::Float32
        || dz_dt != DTypeMode::Float32
        || dp_dt != DTypeMode::Float32
    {
        return Err(PyValueError::new_err(
            "hnet_ema_scan_bwd_f32_pyo3 requires float32 tensors.",
        ));
    }
    let bmd = batch
        .checked_mul(m)
        .and_then(|v| v.checked_mul(d))
        .ok_or_else(|| PyValueError::new_err("size overflow"))?;
    let bm = batch
        .checked_mul(m)
        .ok_or_else(|| PyValueError::new_err("size overflow"))?;
    if go_len != bmd || z_len != bmd || o_len != bmd || dz_len != bmd || p_len != bm || dp_len != bm
    {
        return Err(PyValueError::new_err(
            "Shape mismatch in hnet_ema_scan_bwd_f32_pyo3.",
        ));
    }
    let bytes = bmd.saturating_mul(std::mem::size_of::<f32>());
    let p_bytes = bm.saturating_mul(std::mem::size_of::<f32>());
    check_non_null(go_ptr, go_len, "grad_out")?;
    check_non_null(z_ptr, z_len, "z")?;
    check_non_null(p_ptr, p_len, "p")?;
    check_non_null(o_ptr, o_len, "out")?;
    check_non_null(dz_ptr, dz_len, "dz")?;
    check_non_null(dp_ptr, dp_len, "dp")?;
    check_disjoint_bytes(go_ptr, bytes, "grad_out", dz_ptr, bytes, "dz")?;
    check_disjoint_bytes(z_ptr, bytes, "z", dz_ptr, bytes, "dz")?;
    check_disjoint_bytes(o_ptr, bytes, "out", dz_ptr, bytes, "dz")?;
    check_disjoint_bytes(p_ptr, p_bytes, "p", dp_ptr, p_bytes, "dp")?;
    py.detach(|| {
        let gos = unsafe { std::slice::from_raw_parts(go_ptr as *const f32, go_len) };
        let zs = unsafe { std::slice::from_raw_parts(z_ptr as *const f32, z_len) };
        let ps = unsafe { std::slice::from_raw_parts(p_ptr as *const f32, p_len) };
        let os = unsafe { std::slice::from_raw_parts(o_ptr as *const f32, o_len) };
        let dzs = unsafe { std::slice::from_raw_parts_mut(dz_ptr as *mut f32, dz_len) };
        let dps = unsafe { std::slice::from_raw_parts_mut(dp_ptr as *mut f32, dp_len) };
        hnet_ema_scan_bwd_f32(gos, zs, ps, os, dzs, dps, batch, m, d);
    });
    Ok(())
}
