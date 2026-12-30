use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::packed_bytes::{
    ascii_lower_into, byte_histogram_into, hash64_fnv1a_into, is_ascii_into, pack_from_dense_into,
    unpack_to_dense_into,
};

fn extract_cpu_tensor<T>(
    tensor: &Bound<'_, PyAny>,
    expected_dtype: &str,
    name: &str,
) -> PyResult<(usize, usize)> {
    let dev_type: String = tensor.getattr("device")?.getattr("type")?.extract()?;
    if dev_type != "cpu" {
        return Err(PyValueError::new_err(format!(
            "{name} must be a CPU tensor, got device '{dev_type}'"
        )));
    }
    let is_contig: bool = tensor.call_method0("is_contiguous")?.extract()?;
    if !is_contig {
        return Err(PyValueError::new_err(format!("{name} must be contiguous")));
    }
    let dtype_str = tensor.getattr("dtype")?.str()?.to_string();
    if dtype_str != expected_dtype {
        return Err(PyValueError::new_err(format!(
            "{name} must have dtype {expected_dtype}, got {dtype_str}"
        )));
    }
    let numel: usize = tensor.call_method0("numel")?.extract()?;
    let ptr: usize = tensor.call_method0("data_ptr")?.extract()?;
    if numel > 0 {
        if ptr == 0 {
            return Err(PyValueError::new_err(format!(
                "{name} has null data pointer"
            )));
        }
        let align = std::mem::align_of::<T>();
        if !ptr.is_multiple_of(align) {
            return Err(PyValueError::new_err(format!(
                "{name} data pointer is not aligned to {align} bytes"
            )));
        }
    }
    Ok((ptr, numel))
}

fn check_non_overlapping(
    a_ptr: usize,
    a_bytes: usize,
    b_ptr: usize,
    b_bytes: usize,
) -> PyResult<()> {
    if a_bytes == 0 || b_bytes == 0 {
        return Ok(());
    }
    let a_end = a_ptr.saturating_add(a_bytes);
    let b_end = b_ptr.saturating_add(b_bytes);
    if a_end <= b_ptr || b_end <= a_ptr {
        return Ok(());
    }
    Err(PyValueError::new_err(
        "source and destination tensors must not alias",
    ))
}

#[pyfunction]
pub fn packed_bytes_ascii_lower_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let (src_ptr, n) = extract_cpu_tensor::<u8>(src, "torch.uint8", "src")?;
    let (dst_ptr, dst_n) = extract_cpu_tensor::<u8>(dst, "torch.uint8", "dst")?;
    if dst_n != n {
        return Err(PyValueError::new_err("src and dst length mismatch"));
    }
    check_non_overlapping(src_ptr, n, dst_ptr, n)?;

    // SAFETY: Both CPU tensors are contiguous, dtype/alignment verified, non-aliasing, and
    // kept alive by the Bound references for the duration of `py.detach`.
    let src_slice = if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(src_ptr as *const u8, n) }
    };
    let dst_slice = if n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, n) }
    };

    py.detach(|| ascii_lower_into(src_slice, dst_slice))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
pub fn packed_bytes_unpack_dense_into(
    py: Python<'_>,
    offsets: &Bound<'_, PyAny>,
    payload: &Bound<'_, PyAny>,
    dst_dense: &Bound<'_, PyAny>,
    max_len: usize,
    pad_value: u8,
) -> PyResult<()> {
    let (off_ptr, off_n) = extract_cpu_tensor::<i32>(offsets, "torch.int32", "offsets")?;
    let (pay_ptr, pay_n) = extract_cpu_tensor::<u8>(payload, "torch.uint8", "payload")?;
    let (dst_ptr, dst_n) = extract_cpu_tensor::<u8>(dst_dense, "torch.uint8", "dst_dense")?;
    check_non_overlapping(off_ptr, off_n.saturating_mul(4), dst_ptr, dst_n)?;
    check_non_overlapping(pay_ptr, pay_n, dst_ptr, dst_n)?;

    // SAFETY: CPU tensors are contiguous, aligned, non-aliasing, and kept alive across detach.
    let off_slice = if off_n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(off_ptr as *const i32, off_n) }
    };
    let pay_slice = if pay_n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(pay_ptr as *const u8, pay_n) }
    };
    let dst_slice = if dst_n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_n) }
    };

    py.detach(|| unpack_to_dense_into(off_slice, pay_slice, dst_slice, max_len, pad_value))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
pub fn packed_bytes_pack_dense_into(
    py: Python<'_>,
    src_dense: &Bound<'_, PyAny>,
    offsets: &Bound<'_, PyAny>,
    dst_payload: &Bound<'_, PyAny>,
    width: usize,
) -> PyResult<()> {
    let (src_ptr, src_n) = extract_cpu_tensor::<u8>(src_dense, "torch.uint8", "src_dense")?;
    let (off_ptr, off_n) = extract_cpu_tensor::<i32>(offsets, "torch.int32", "offsets")?;
    let (dst_ptr, dst_n) = extract_cpu_tensor::<u8>(dst_payload, "torch.uint8", "dst_payload")?;
    check_non_overlapping(off_ptr, off_n.saturating_mul(4), dst_ptr, dst_n)?;
    check_non_overlapping(src_ptr, src_n, dst_ptr, dst_n)?;

    // SAFETY: CPU tensors are contiguous, aligned, non-aliasing, and kept alive across detach.
    let src_slice = if src_n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(src_ptr as *const u8, src_n) }
    };
    let off_slice = if off_n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(off_ptr as *const i32, off_n) }
    };
    let dst_slice = if dst_n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_n) }
    };

    py.detach(|| pack_from_dense_into(src_slice, off_slice, dst_slice, width))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
pub fn packed_bytes_hash64_into(
    py: Python<'_>,
    offsets: &Bound<'_, PyAny>,
    payload: &Bound<'_, PyAny>,
    dst_i64: &Bound<'_, PyAny>,
    seed: u64,
) -> PyResult<()> {
    let (off_ptr, off_n) = extract_cpu_tensor::<i32>(offsets, "torch.int32", "offsets")?;
    let (pay_ptr, pay_n) = extract_cpu_tensor::<u8>(payload, "torch.uint8", "payload")?;
    let (dst_ptr, dst_n) = extract_cpu_tensor::<i64>(dst_i64, "torch.int64", "dst_i64")?;
    let dst_bytes = dst_n.saturating_mul(8);
    check_non_overlapping(off_ptr, off_n.saturating_mul(4), dst_ptr, dst_bytes)?;
    check_non_overlapping(pay_ptr, pay_n, dst_ptr, dst_bytes)?;

    // SAFETY: CPU tensors are contiguous, aligned, non-aliasing, and kept alive across detach.
    let off_slice = if off_n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(off_ptr as *const i32, off_n) }
    };
    let pay_slice = if pay_n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(pay_ptr as *const u8, pay_n) }
    };
    let dst_slice = if dst_n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut i64, dst_n) }
    };

    py.detach(|| hash64_fnv1a_into(off_slice, pay_slice, dst_slice, seed))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
pub fn packed_bytes_is_ascii_into(
    py: Python<'_>,
    offsets: &Bound<'_, PyAny>,
    payload: &Bound<'_, PyAny>,
    dst_u8: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let (off_ptr, off_n) = extract_cpu_tensor::<i32>(offsets, "torch.int32", "offsets")?;
    let (pay_ptr, pay_n) = extract_cpu_tensor::<u8>(payload, "torch.uint8", "payload")?;
    let (dst_ptr, dst_n) = extract_cpu_tensor::<u8>(dst_u8, "torch.uint8", "dst_u8")?;
    check_non_overlapping(off_ptr, off_n.saturating_mul(4), dst_ptr, dst_n)?;
    check_non_overlapping(pay_ptr, pay_n, dst_ptr, dst_n)?;

    // SAFETY: CPU tensors are contiguous, aligned, non-aliasing, and kept alive across detach.
    let off_slice = if off_n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(off_ptr as *const i32, off_n) }
    };
    let pay_slice = if pay_n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(pay_ptr as *const u8, pay_n) }
    };
    let dst_slice = if dst_n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_n) }
    };

    py.detach(|| is_ascii_into(off_slice, pay_slice, dst_slice))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
pub fn packed_bytes_histogram_into(
    py: Python<'_>,
    payload: &Bound<'_, PyAny>,
    dst_i64: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let (pay_ptr, pay_n) = extract_cpu_tensor::<u8>(payload, "torch.uint8", "payload")?;
    let (dst_ptr, dst_n) = extract_cpu_tensor::<i64>(dst_i64, "torch.int64", "dst_i64")?;
    check_non_overlapping(pay_ptr, pay_n, dst_ptr, dst_n.saturating_mul(8))?;

    // SAFETY: CPU tensors are contiguous, aligned, non-aliasing, and kept alive across detach.
    let pay_slice = if pay_n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(pay_ptr as *const u8, pay_n) }
    };
    let dst_slice = if dst_n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut i64, dst_n) }
    };

    py.detach(|| byte_histogram_into(pay_slice, dst_slice))
        .map_err(PyValueError::new_err)
}
