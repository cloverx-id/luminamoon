use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use luminav_core::DTypeMode;

fn check_cpu_device(tensor: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if tensor.hasattr("__cuda_array_interface__")? {
        return Err(PyValueError::new_err(format!(
            "Tensor '{}' exposes __cuda_array_interface__. Expected a CPU tensor.",
            name
        )));
    }
    if let Ok(dev) = tensor.getattr("device") {
        let dt = if let Ok(dev_type) = dev.getattr("type") {
            dev_type.extract::<String>()?
        } else if let Ok(dev_str) = dev.extract::<String>() {
            dev_str
        } else {
            dev.str()?.to_string()
        };
        if !dt.eq_ignore_ascii_case("cpu") {
            return Err(PyValueError::new_err(format!(
                "Tensor '{}' resides on device '{}'. Expected 'cpu' tensor.",
                name, dt
            )));
        }
    }
    Ok(())
}

enum VerifiedTensor<'py> {
    Torch(Bound<'py, PyAny>),
    NumPy(Bound<'py, PyAny>),
}

fn verify_concrete_tensor<'py>(
    tensor: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<VerifiedTensor<'py>> {
    let py = tensor.py();
    let modules = py.import("sys")?.getattr("modules")?;
    if let Ok(torch_mod) = modules.get_item("torch")
        && !torch_mod.is_none()
        && let Ok(tensor_cls) = torch_mod.getattr("Tensor")
        && tensor.is_instance(&tensor_cls)?
    {
        return Ok(VerifiedTensor::Torch(tensor_cls));
    }
    if let Ok(np_mod) = modules.get_item("numpy")
        && !np_mod.is_none()
        && let Ok(ndarray_cls) = np_mod.getattr("ndarray")
        && tensor.is_instance(&ndarray_cls)?
    {
        return Ok(VerifiedTensor::NumPy(ndarray_cls));
    }
    Err(PyValueError::new_err(format!(
        "Object '{}' must be a concrete torch.Tensor or numpy.ndarray.",
        name
    )))
}

fn check_contiguous_and_writable(
    tensor: &Bound<'_, PyAny>,
    kind: &VerifiedTensor<'_>,
    name: &str,
    require_writeable: bool,
) -> PyResult<()> {
    let is_contiguous = match kind {
        VerifiedTensor::Torch(tensor_cls) => tensor_cls
            .call_method1("is_contiguous", (tensor,))?
            .extract::<bool>()?,
        VerifiedTensor::NumPy(_) => tensor
            .getattr("flags")?
            .getattr("c_contiguous")?
            .extract::<bool>()?,
    };

    if !is_contiguous {
        return Err(PyValueError::new_err(format!(
            "Tensor/array '{}' is non-contiguous. Please call .contiguous() or np.ascontiguousarray() before passing it to LuminaV.",
            name
        )));
    }

    if require_writeable {
        match kind {
            VerifiedTensor::Torch(tensor_cls) => {
                if let Ok(is_inf_fn) = tensor_cls.getattr("is_inference")
                    && is_inf_fn
                        .call1((tensor,))
                        .and_then(|v| v.extract::<bool>())
                        .unwrap_or(false)
                {
                    let in_inference_mode = tensor
                        .py()
                        .import("torch")
                        .and_then(|torch_mod| torch_mod.call_method0("is_inference_mode_enabled"))
                        .and_then(|val| val.extract::<bool>())
                        .unwrap_or(false);
                    if !in_inference_mode {
                        return Err(PyValueError::new_err(format!(
                            "Mutable buffer '{}' is an inference tensor and cannot be updated in place outside torch.inference_mode().",
                            name
                        )));
                    }
                }
            }
            VerifiedTensor::NumPy(ndarray_cls) => {
                if !tensor
                    .getattr("flags")?
                    .getattr("writeable")?
                    .extract::<bool>()?
                {
                    return Err(PyValueError::new_err(format!(
                        "Mutable buffer '{}' is read-only (flags.writeable == False).",
                        name
                    )));
                }
                if let Ok(desc) = ndarray_cls.getattr("__array_interface__")
                    && let Ok(array_iface) = desc.call_method1("__get__", (tensor, ndarray_cls))
                    && let Ok(data_tuple) = array_iface.get_item("data")
                    && let Ok(ro_flag) = data_tuple.get_item(1)
                    && ro_flag.extract::<bool>().unwrap_or(false)
                {
                    return Err(PyValueError::new_err(format!(
                        "Mutable buffer '{}' is read-only (__array_interface__['data'][1] == True).",
                        name
                    )));
                }
            }
        }
    }

    Ok(())
}

fn extract_raw_ptr(
    tensor: &Bound<'_, PyAny>,
    kind: &VerifiedTensor<'_>,
    name: &str,
) -> PyResult<usize> {
    match kind {
        VerifiedTensor::Torch(tensor_cls) => {
            tensor_cls.call_method1("data_ptr", (tensor,))?.extract()
        }
        VerifiedTensor::NumPy(ndarray_cls) => {
            let desc = ndarray_cls.getattr("__array_interface__")?;
            let array_iface = desc.call_method1("__get__", (tensor, ndarray_cls))?;
            let data_tuple = array_iface.get_item("data")?;
            data_tuple.get_item(0)?.extract().map_err(|_| {
                PyValueError::new_err(format!(
                    "Unable to extract raw memory pointer from numpy.ndarray '{}'.",
                    name
                ))
            })
        }
    }
}

fn extract_numel(
    tensor: &Bound<'_, PyAny>,
    kind: &VerifiedTensor<'_>,
    _name: &str,
) -> PyResult<usize> {
    match kind {
        VerifiedTensor::Torch(tensor_cls) => tensor_cls.call_method1("numel", (tensor,))?.extract(),
        VerifiedTensor::NumPy(_) => tensor.getattr("size")?.extract(),
    }
}

fn validate_scalar_dtype_layout(
    tensor: &Bound<'_, PyAny>,
    dtype_obj: &Bound<'_, PyAny>,
    expected_itemsize: usize,
    name: &str,
) -> PyResult<()> {
    if let Ok(fields) = dtype_obj.getattr("fields")
        && !fields.is_none()
    {
        return Err(PyValueError::new_err(format!(
            "Structured dtype is not supported for '{}'.",
            name
        )));
    }
    if let Ok(subdtype) = dtype_obj.getattr("subdtype")
        && !subdtype.is_none()
    {
        return Err(PyValueError::new_err(format!(
            "Subarray dtype is not supported for '{}'.",
            name
        )));
    }
    if let Ok(byteorder_obj) = dtype_obj.getattr("byteorder")
        && let Ok(bo) = byteorder_obj.extract::<String>()
    {
        let native_bo = if cfg!(target_endian = "little") {
            "<"
        } else {
            ">"
        };
        if bo != "=" && bo != "|" && bo != native_bo {
            return Err(PyValueError::new_err(format!(
                "Non-native byteorder '{}' is not supported for '{}'.",
                bo, name
            )));
        }
    }
    let actual_itemsize: Option<usize> = if let Ok(method) = tensor.getattr("element_size")
        && method.is_callable()
    {
        Some(method.call0()?.extract()?)
    } else if let Ok(itemsize) = tensor.getattr("itemsize") {
        Some(itemsize.extract()?)
    } else if let Ok(itemsize) = dtype_obj.getattr("itemsize") {
        Some(itemsize.extract()?)
    } else {
        None
    };

    match actual_itemsize {
        Some(sz) if sz == expected_itemsize => Ok(()),
        Some(sz) => Err(PyValueError::new_err(format!(
            "Element size mismatch for '{}': expected {} bytes, got {} bytes.",
            name, expected_itemsize, sz
        ))),
        None => Err(PyValueError::new_err(format!(
            "Unable to verify element byte size for '{}'.",
            name
        ))),
    }
}

#[cfg(windows)]
#[repr(C)]
struct MemoryBasicInformation {
    base_address: *mut std::ffi::c_void,
    allocation_base: *mut std::ffi::c_void,
    allocation_protect: u32,
    #[cfg(target_pointer_width = "64")]
    partition_id: u16,
    region_size: usize,
    state: u32,
    protect: u32,
    type_: u32,
}

#[cfg(windows)]
unsafe extern "system" {
    fn VirtualQuery(
        lp_address: *const std::ffi::c_void,
        lp_buffer: *mut MemoryBasicInformation,
        dw_length: usize,
    ) -> usize;
}

#[cfg(windows)]
fn check_os_pages_writable(ptr: usize, total_bytes: usize, name: &str) -> PyResult<()> {
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_GUARD: u32 = 0x100;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_WRITECOPY: u32 = 0x08;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;

    let end = ptr.checked_add(total_bytes).ok_or_else(|| {
        PyValueError::new_err(format!("Tensor '{}' address range overflows usize.", name))
    })?;
    let mut cur = ptr;
    while cur < end {
        let mut mbi = std::mem::MaybeUninit::<MemoryBasicInformation>::zeroed();
        let queried = unsafe {
            VirtualQuery(
                cur as *const std::ffi::c_void,
                mbi.as_mut_ptr(),
                std::mem::size_of::<MemoryBasicInformation>(),
            )
        };
        if queried == 0 {
            return Err(PyValueError::new_err(format!(
                "Mutable buffer '{}' points to inaccessible memory.",
                name
            )));
        }
        let mbi = unsafe { mbi.assume_init() };
        let base_prot = mbi.protect & 0xFF;
        let is_writable = mbi.state == MEM_COMMIT
            && (mbi.protect & PAGE_GUARD) == 0
            && matches!(
                base_prot,
                PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
            );
        if !is_writable {
            return Err(PyValueError::new_err(format!(
                "Mutable buffer '{}' points to read-only or non-writable OS memory pages.",
                name
            )));
        }
        let region_end = (mbi.base_address as usize).saturating_add(mbi.region_size);
        if region_end <= cur {
            return Err(PyValueError::new_err(format!(
                "Mutable buffer '{}' failed OS page range verification.",
                name
            )));
        }
        cur = region_end;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn check_os_pages_writable(ptr: usize, total_bytes: usize, name: &str) -> PyResult<()> {
    let end = ptr.checked_add(total_bytes).ok_or_else(|| {
        PyValueError::new_err(format!("Tensor '{}' address range overflows usize.", name))
    })?;
    let maps = std::fs::read_to_string("/proc/self/maps").map_err(|_| {
        PyValueError::new_err(format!(
            "Mutable buffer '{}' could not verify OS memory permissions via /proc/self/maps.",
            name
        ))
    })?;
    let mut cur = ptr;
    for line in maps.lines() {
        let mut parts = line.split_whitespace();
        let (Some(range), Some(perms)) = (parts.next(), parts.next()) else {
            continue;
        };
        let Some((start_hex, end_hex)) = range.split_once('-') else {
            continue;
        };
        let (Ok(m_start), Ok(m_end)) = (
            usize::from_str_radix(start_hex, 16),
            usize::from_str_radix(end_hex, 16),
        ) else {
            continue;
        };
        if m_end <= cur {
            continue;
        }
        if m_start > cur {
            return Err(PyValueError::new_err(format!(
                "Mutable buffer '{}' points to unmapped OS memory pages.",
                name
            )));
        }
        if !perms.as_bytes().get(1).is_some_and(|&b| b == b'w') {
            return Err(PyValueError::new_err(format!(
                "Mutable buffer '{}' points to read-only or non-writable OS memory pages.",
                name
            )));
        }
        cur = m_end;
        if cur >= end {
            return Ok(());
        }
    }
    Err(PyValueError::new_err(format!(
        "Mutable buffer '{}' points past mapped writable OS memory pages.",
        name
    )))
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct VmRegionBasicInfo64 {
    protection: i32,
    max_protection: i32,
    inheritance: u32,
    shared: u32,
    reserved: u32,
    // Split 64-bit offset into two u32 halves to match XNU #pragma pack(4) (36 bytes / 9 words).
    offset_lo: u32,
    offset_hi: u32,
    behavior: i32,
    user_wired_count: u16,
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    static mach_task_self_: u32;
    fn mach_vm_region(
        target_task: u32,
        address: *mut u64,
        size: *mut u64,
        flavor: i32,
        info: *mut i32,
        info_cnt: *mut u32,
        object_name: *mut u32,
    ) -> i32;
}

#[cfg(target_os = "macos")]
fn check_os_pages_writable(ptr: usize, total_bytes: usize, name: &str) -> PyResult<()> {
    const VM_REGION_BASIC_INFO_64: i32 = 9;
    const VM_PROT_WRITE: i32 = 0x02;
    const KERN_SUCCESS: i32 = 0;

    let end = ptr.checked_add(total_bytes).ok_or_else(|| {
        PyValueError::new_err(format!("Tensor '{}' address range overflows usize.", name))
    })?;
    let mut cur = ptr as u64;
    let end_u64 = end as u64;
    while cur < end_u64 {
        let mut addr = cur;
        let mut size: u64 = 0;
        let mut info = std::mem::MaybeUninit::<VmRegionBasicInfo64>::zeroed();
        let mut info_cnt = (std::mem::size_of::<VmRegionBasicInfo64>() / 4) as u32;
        let mut obj_name: u32 = 0;
        let kr = unsafe {
            mach_vm_region(
                mach_task_self_,
                &mut addr,
                &mut size,
                VM_REGION_BASIC_INFO_64,
                info.as_mut_ptr().cast::<i32>(),
                &mut info_cnt,
                &mut obj_name,
            )
        };
        if kr != KERN_SUCCESS || addr > cur || size == 0 {
            return Err(PyValueError::new_err(format!(
                "Mutable buffer '{}' points to inaccessible OS memory pages.",
                name
            )));
        }
        let info = unsafe { info.assume_init() };
        if (info.protection & VM_PROT_WRITE) == 0 {
            return Err(PyValueError::new_err(format!(
                "Mutable buffer '{}' points to read-only or non-writable OS memory pages.",
                name
            )));
        }
        let region_end = addr.saturating_add(size);
        if region_end <= cur {
            return Err(PyValueError::new_err(format!(
                "Mutable buffer '{}' failed OS page range verification.",
                name
            )));
        }
        cur = region_end;
    }
    Ok(())
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn check_os_pages_writable(_ptr: usize, _total_bytes: usize, _name: &str) -> PyResult<()> {
    Ok(())
}

fn validate_ptr_bounds(
    ptr: usize,
    numel: usize,
    elem_bytes: usize,
    name: &str,
    require_writeable: bool,
) -> PyResult<()> {
    let total_bytes = numel
        .checked_mul(elem_bytes)
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "Tensor '{}' byte size overflows isize::MAX (numel={}, elem_bytes={}).",
                name, numel, elem_bytes
            ))
        })?;
    if total_bytes == 0 {
        return Ok(());
    }
    if ptr == 0 {
        return Err(PyValueError::new_err(format!(
            "Tensor '{}' has a null data pointer for non-empty length {}.",
            name, numel
        )));
    }
    if !ptr.is_multiple_of(elem_bytes) {
        return Err(PyValueError::new_err(format!(
            "Tensor '{}' pointer 0x{:x} is not {}-byte aligned.",
            name, ptr, elem_bytes
        )));
    }
    if require_writeable {
        check_os_pages_writable(ptr, total_bytes, name)?;
    }
    Ok(())
}

fn parse_float_dtype_exact(dtype_str: &str) -> Option<(DTypeMode, usize)> {
    let native_f4 = if cfg!(target_endian = "little") {
        "<f4"
    } else {
        ">f4"
    };
    let native_f2 = if cfg!(target_endian = "little") {
        "<f2"
    } else {
        ">f2"
    };
    if dtype_str == "torch.float32"
        || dtype_str == "float32"
        || dtype_str == "f4"
        || dtype_str == "=f4"
        || dtype_str == native_f4
    {
        Some((DTypeMode::Float32, 4))
    } else if dtype_str == "torch.bfloat16" || dtype_str == "bfloat16" {
        Some((DTypeMode::BFloat16, 2))
    } else if dtype_str == "torch.float16"
        || dtype_str == "float16"
        || dtype_str == "f2"
        || dtype_str == "=f2"
        || dtype_str == native_f2
    {
        Some((DTypeMode::Float16, 2))
    } else {
        None
    }
}

fn extract_tensor_info_impl(
    tensor: &Bound<'_, PyAny>,
    name: &str,
    require_writeable: bool,
) -> PyResult<(usize, usize, DTypeMode)> {
    let kind = verify_concrete_tensor(tensor, name)?;
    check_cpu_device(tensor, name)?;
    check_contiguous_and_writable(tensor, &kind, name, require_writeable)?;

    let dtype_obj = tensor.getattr("dtype")?;
    let dtype_str = dtype_obj.str()?.to_string().to_lowercase();
    let (dtype_mode, elem_bytes) = parse_float_dtype_exact(&dtype_str).ok_or_else(|| {
        PyValueError::new_err(format!(
            "Unsupported dtype '{}' for '{}'. Supported dtypes are torch.float32 (float32), torch.bfloat16 (bfloat16), and torch.float16 (float16).",
            dtype_str, name
        ))
    })?;
    validate_scalar_dtype_layout(tensor, &dtype_obj, elem_bytes, name)?;

    let data_ptr = extract_raw_ptr(tensor, &kind, name)?;
    let numel = extract_numel(tensor, &kind, name)?;
    validate_ptr_bounds(data_ptr, numel, elem_bytes, name, require_writeable)?;
    Ok((data_ptr, numel, dtype_mode))
}

pub(crate) fn extract_tensor_info(
    tensor: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(usize, usize, DTypeMode)> {
    extract_tensor_info_impl(tensor, name, false)
}

pub(crate) fn extract_tensor_info_mut(
    tensor: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(usize, usize, DTypeMode)> {
    extract_tensor_info_impl(tensor, name, true)
}

pub(crate) fn extract_scratch_ptr(scratch: &Bound<'_, PyAny>) -> PyResult<usize> {
    let (data_ptr, numel, dtype_mode) = extract_tensor_info_impl(scratch, "scratch", true)?;
    if dtype_mode != DTypeMode::Float32 {
        return Err(PyValueError::new_err(format!(
            "Tensor 'scratch' must have dtype float32, got {:?}.",
            dtype_mode
        )));
    }
    if numel < 6 {
        return Err(PyValueError::new_err(format!(
            "Scratch buffer must have at least 6 elements, got {}.",
            numel
        )));
    }
    Ok(data_ptr)
}

fn extract_i64_tensor_info_impl(
    tensor: &Bound<'_, PyAny>,
    name: &str,
    require_writeable: bool,
) -> PyResult<(usize, usize)> {
    let kind = verify_concrete_tensor(tensor, name)?;
    check_cpu_device(tensor, name)?;
    check_contiguous_and_writable(tensor, &kind, name, require_writeable)?;

    let dtype_obj = tensor.getattr("dtype")?;
    let dtype_str = dtype_obj.str()?.to_string().to_lowercase();
    let native_i8 = if cfg!(target_endian = "little") {
        "<i8"
    } else {
        ">i8"
    };
    if dtype_str != "torch.int64"
        && dtype_str != "int64"
        && dtype_str != "i8"
        && dtype_str != "=i8"
        && dtype_str != native_i8
    {
        return Err(PyValueError::new_err(format!(
            "Tensor '{}' must have dtype int64, got '{}'.",
            name, dtype_str
        )));
    }
    validate_scalar_dtype_layout(tensor, &dtype_obj, 8, name)?;

    let data_ptr = extract_raw_ptr(tensor, &kind, name)?;
    let numel = extract_numel(tensor, &kind, name)?;
    validate_ptr_bounds(data_ptr, numel, 8, name, require_writeable)?;
    Ok((data_ptr, numel))
}

pub(crate) fn extract_i64_tensor_info(
    tensor: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(usize, usize)> {
    extract_i64_tensor_info_impl(tensor, name, false)
}

pub(crate) fn extract_i64_tensor_info_mut(
    tensor: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(usize, usize)> {
    extract_i64_tensor_info_impl(tensor, name, true)
}

#[pyfunction]
pub fn detect_hardware_pyo3(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let caps = luminav_dispatch::detect_hardware();
    let dict = PyDict::new(py);
    dict.set_item("simd_backend", caps.simd_backend.name())?;
    dict.set_item("triton_aot_available", caps.triton_aot_available)?;
    dict.set_item("triton_arch", caps.triton_arch.as_deref())?;
    dict.set_item("cubecl_available", caps.cubecl_available)?;
    dict.set_item("cubecl_backend", caps.cubecl_backend.as_deref())?;
    dict.set_item("gpu_device_name", caps.gpu_device_name.as_deref())?;
    dict.set_item("wave32_supported", caps.wave32_supported)?;
    dict.set_item(
        "gpu_dispatch_threshold",
        luminav_dispatch::GPU_DISPATCH_THRESHOLD,
    )?;
    Ok(dict)
}
