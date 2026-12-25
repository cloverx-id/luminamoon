use std::fs;

use arrow_array::Array;
use arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi};
use parking_lot::Mutex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyCapsule, PyDict, PyList, PyTuple};

pub(super) enum BlobEntry {
    PyBytes {
        _owner: Py<PyBytes>,
        ptr: *const u8,
        len: usize,
    },
    Owned(Vec<u8>),
}

// SAFETY: `Py<PyBytes>` keeps the immutable Python `bytes` buffer alive while Rayon reads it.
unsafe impl Send for BlobEntry {}
unsafe impl Sync for BlobEntry {}

impl BlobEntry {
    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::PyBytes { ptr, len, .. } => {
                if *len == 0 {
                    &[]
                } else {
                    unsafe { std::slice::from_raw_parts(*ptr, *len) }
                }
            }
            Self::Owned(v) => v.as_slice(),
        }
    }
}

fn extract_arrow_binary_blobs(obj: &Bound<'_, PyAny>) -> PyResult<Vec<BlobEntry>> {
    let pair = obj.call_method0("__arrow_c_array__")?;
    let tuple = pair.cast::<PyTuple>()?;
    if tuple.len() != 2 {
        return Err(PyValueError::new_err(
            "__arrow_c_array__() must return a 2-tuple",
        ));
    }
    let schema_cap = tuple.get_item(0)?.cast_into::<PyCapsule>()?;
    let array_cap = tuple.get_item(1)?.cast_into::<PyCapsule>()?;
    let schema_ptr = schema_cap
        .pointer_checked(Some(c"arrow_schema"))?
        .as_ptr()
        .cast::<FFI_ArrowSchema>();
    let array_ptr = array_cap
        .pointer_checked(Some(c"arrow_array"))?
        .as_ptr()
        .cast::<FFI_ArrowArray>();
    static ARROW_BIN_LOCK: Mutex<()> = Mutex::new(());
    let array_data = {
        let _guard = ARROW_BIN_LOCK.lock();
        unsafe {
            let owned_array = std::ptr::replace(array_ptr, FFI_ArrowArray::empty());
            from_ffi(owned_array, &*schema_ptr).map_err(|e| {
                PyValueError::new_err(format!("Arrow binary FFI import failed: {e}"))
            })?
        }
    };
    let arr = arrow_array::make_array(array_data);
    let mut out = Vec::with_capacity(arr.len());
    if let Some(bin) = arr.as_any().downcast_ref::<arrow_array::BinaryArray>() {
        for i in 0..bin.len() {
            out.push(BlobEntry::Owned(if bin.is_null(i) {
                Vec::new()
            } else {
                bin.value(i).to_vec()
            }));
        }
    } else if let Some(lbin) = arr.as_any().downcast_ref::<arrow_array::LargeBinaryArray>() {
        for i in 0..lbin.len() {
            out.push(BlobEntry::Owned(if lbin.is_null(i) {
                Vec::new()
            } else {
                lbin.value(i).to_vec()
            }));
        }
    } else if let Some(bview) = arr.as_any().downcast_ref::<arrow_array::BinaryViewArray>() {
        for i in 0..bview.len() {
            out.push(BlobEntry::Owned(if bview.is_null(i) {
                Vec::new()
            } else {
                bview.value(i).to_vec()
            }));
        }
    } else {
        return Err(PyValueError::new_err(format!(
            "Unsupported Arrow array type {:?} for image blobs (expected Binary, LargeBinary, or BinaryView)",
            arr.data_type()
        )));
    }
    Ok(out)
}

pub(super) fn extract_blobs<'py>(blobs: &Bound<'py, PyAny>) -> PyResult<Vec<BlobEntry>> {
    if blobs.hasattr("__arrow_c_array__")? {
        return extract_arrow_binary_blobs(blobs);
    }
    let mut out = Vec::new();
    let push_item = |item: Bound<'py, PyAny>, dst: &mut Vec<BlobEntry>| -> PyResult<()> {
        if let Ok(b) = item.cast::<PyBytes>() {
            let slice = b.as_bytes();
            dst.push(BlobEntry::PyBytes {
                ptr: slice.as_ptr(),
                len: slice.len(),
                _owner: b.clone().unbind(),
            });
        } else if let Ok(d) = item.cast::<PyDict>() {
            // Hugging Face datasets `Image(decode=False)` dict: `{"bytes": ..., "path": ...}`.
            if let Ok(Some(raw_val)) = d.get_item("bytes")
                && !raw_val.is_none()
            {
                if let Ok(b) = raw_val.cast::<PyBytes>() {
                    let slice = b.as_bytes();
                    dst.push(BlobEntry::PyBytes {
                        ptr: slice.as_ptr(),
                        len: slice.len(),
                        _owner: b.clone().unbind(),
                    });
                } else {
                    dst.push(BlobEntry::Owned(raw_val.extract::<Vec<u8>>()?));
                }
            } else if let Ok(Some(path_val)) = d.get_item("path")
                && !path_val.is_none()
            {
                let path: String = path_val.extract()?;
                let raw = fs::read(&path).map_err(|e| {
                    PyValueError::new_err(format!("Failed to read image path '{path}': {e}"))
                })?;
                dst.push(BlobEntry::Owned(raw));
            } else {
                return Err(PyValueError::new_err(
                    "Image dict item must contain non-empty 'bytes' or 'path'",
                ));
            }
        } else {
            dst.push(BlobEntry::Owned(item.extract::<Vec<u8>>()?));
        }
        Ok(())
    };
    if let Ok(list) = blobs.cast::<PyList>() {
        out.reserve(list.len());
        for item in list.iter() {
            push_item(item, &mut out)?;
        }
    } else {
        for item in blobs.try_iter()? {
            push_item(item?, &mut out)?;
        }
    }
    Ok(out)
}
