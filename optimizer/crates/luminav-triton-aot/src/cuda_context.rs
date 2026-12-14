use std::ffi::{c_char, c_int, c_uint, c_void};

use crate::cuda_driver::{
    CUDA_SUCCESS, CUcontext, CUdevice, CUdeviceptr, CUfunction, CUmodule, CUresult, CUstream,
    CudaDriverError, check_cu,
};

pub(crate) type FnCuInit = unsafe extern "C" fn(flags: c_uint) -> CUresult;
pub(crate) type FnCuDeviceGetCount = unsafe extern "C" fn(count: *mut c_int) -> CUresult;
pub(crate) type FnCuDeviceGet =
    unsafe extern "C" fn(device: *mut CUdevice, ordinal: c_int) -> CUresult;
pub(crate) type FnCuDeviceGetName =
    unsafe extern "C" fn(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
pub(crate) type FnCuDeviceGetAttribute =
    unsafe extern "C" fn(pi: *mut c_int, attrib: c_int, dev: CUdevice) -> CUresult;
pub(crate) type FnCuDevicePrimaryCtxGetState =
    unsafe extern "C" fn(dev: CUdevice, flags: *mut c_uint, active: *mut c_int) -> CUresult;
pub(crate) type FnCuDevicePrimaryCtxRetain =
    unsafe extern "C" fn(pctx: *mut CUcontext, dev: CUdevice) -> CUresult;
pub(crate) type FnCuDevicePrimaryCtxRelease = unsafe extern "C" fn(dev: CUdevice) -> CUresult;
pub(crate) type FnCuCtxGetCurrent = unsafe extern "C" fn(pctx: *mut CUcontext) -> CUresult;
pub(crate) type FnCuCtxGetDevice = unsafe extern "C" fn(device: *mut CUdevice) -> CUresult;
pub(crate) type FnCuCtxSetCurrent = unsafe extern "C" fn(ctx: CUcontext) -> CUresult;
pub(crate) type FnCuModuleLoadData =
    unsafe extern "C" fn(module: *mut CUmodule, image: *const c_void) -> CUresult;
pub(crate) type FnCuModuleUnload = unsafe extern "C" fn(hmod: CUmodule) -> CUresult;
pub(crate) type FnCuModuleGetFunction =
    unsafe extern "C" fn(hfunc: *mut CUfunction, hmod: CUmodule, name: *const c_char) -> CUresult;
pub(crate) type FnCuLaunchKernel = unsafe extern "C" fn(
    f: CUfunction,
    grid_dim_x: c_uint,
    grid_dim_y: c_uint,
    grid_dim_z: c_uint,
    block_dim_x: c_uint,
    block_dim_y: c_uint,
    block_dim_z: c_uint,
    shared_mem_bytes: c_uint,
    h_stream: CUstream,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> CUresult;
pub(crate) type FnCuMemAllocV2 =
    unsafe extern "C" fn(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
pub(crate) type FnCuMemFreeV2 = unsafe extern "C" fn(dptr: CUdeviceptr) -> CUresult;
pub(crate) type FnCuMemcpyHtoDV2 = unsafe extern "C" fn(
    dst_device: CUdeviceptr,
    src_host: *const c_void,
    byte_count: usize,
) -> CUresult;
pub(crate) type FnCuMemcpyDtoHV2 = unsafe extern "C" fn(
    dst_host: *mut c_void,
    src_device: CUdeviceptr,
    byte_count: usize,
) -> CUresult;
pub(crate) type FnCuStreamSynchronize = unsafe extern "C" fn(h_stream: CUstream) -> CUresult;

fn parse_arch_major_minor(num_str: &str) -> Option<(i32, i32)> {
    let d = num_str.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    let (maj, min) = (d.len() >= 2).then(|| d.split_at(d.len() - 1))?;
    Some((maj.parse().ok()?, min.parse().ok()?))
}

pub fn resolve_cuda_cubin_arch(major: i32, minor: i32, available: &[&str]) -> Option<String> {
    let exact = format!("sm_{major}{minor}");
    if available.contains(&exact.as_str()) {
        return Some(exact);
    }
    let (mut best_cubin, mut best_ptx, target_cc) = (None, None, major * 10 + minor);
    for &cand in available {
        if let Some((c_maj, c_min)) = cand.strip_prefix("sm_").and_then(parse_arch_major_minor)
            && c_maj == major
            && c_min <= minor
            && best_cubin.is_none_or(|(m, _)| c_min > m)
        {
            best_cubin = Some((c_min, cand));
        } else if let Some((c_maj, c_min)) = cand
            .strip_prefix("compute_")
            .and_then(parse_arch_major_minor)
        {
            let cc = c_maj * 10 + c_min;
            if cc <= target_cc && best_ptx.is_none_or(|(m, _)| cc > m) {
                best_ptx = Some((cc, cand));
            }
        }
    }
    best_cubin.or(best_ptx).map(|(_, s)| s.to_string())
}

// Restores the caller thread's active CUDA context so multi-GPU ranks do not lose their device binding.
pub(crate) struct ScopedCudaContext {
    cu_ctx_set_current: FnCuCtxSetCurrent,
    restore: Option<CUcontext>,
}

impl ScopedCudaContext {
    pub(crate) fn enter(
        target: CUcontext,
        cu_ctx_get_current: FnCuCtxGetCurrent,
        cu_ctx_set_current: FnCuCtxSetCurrent,
    ) -> Result<Self, CudaDriverError> {
        let mut prev: CUcontext = std::ptr::null_mut();
        check_cu("cuCtxGetCurrent", unsafe { cu_ctx_get_current(&mut prev) })?;
        if prev == target {
            return Ok(Self {
                cu_ctx_set_current,
                restore: None,
            });
        }
        check_cu("cuCtxSetCurrent", unsafe { cu_ctx_set_current(target) })?;
        Ok(Self {
            cu_ctx_set_current,
            restore: Some(prev),
        })
    }
}

impl Drop for ScopedCudaContext {
    fn drop(&mut self) {
        if let Some(prev) = self.restore {
            unsafe {
                let _ = (self.cu_ctx_set_current)(prev);
            }
        }
    }
}

// Respect the calling thread's active CUDA device (or the sole active primary context in this process)
// instead of hardcoding ordinal 0 on multi-GPU hosts.
pub(crate) unsafe fn select_probe_device(
    device_count: c_int,
    cu_ctx_get_current: FnCuCtxGetCurrent,
    cu_ctx_get_device: Option<FnCuCtxGetDevice>,
    cu_primary_ctx_get_state: Option<FnCuDevicePrimaryCtxGetState>,
    cu_device_get: FnCuDeviceGet,
) -> Result<CUdevice, CudaDriverError> {
    let mut dev: CUdevice = 0;
    let mut prev_ctx: CUcontext = std::ptr::null_mut();
    let has_active_ctx =
        unsafe { cu_ctx_get_current(&mut prev_ctx) } == CUDA_SUCCESS && !prev_ctx.is_null();
    if has_active_ctx && cu_ctx_get_device.is_some_and(|f| unsafe { f(&mut dev) } == CUDA_SUCCESS) {
        return Ok(dev);
    }
    if device_count > 1
        && let Some(get_state) = cu_primary_ctx_get_state
    {
        let mut sole_active: Option<CUdevice> = None;
        for ordinal in 0..device_count {
            let mut cand: CUdevice = 0;
            if unsafe { cu_device_get(&mut cand, ordinal) } != CUDA_SUCCESS {
                continue;
            }
            let (mut flags, mut active): (c_uint, c_int) = (0, 0);
            if unsafe { get_state(cand, &mut flags, &mut active) } == CUDA_SUCCESS && active != 0 {
                if sole_active.is_some() {
                    sole_active = None;
                    break;
                }
                sole_active = Some(cand);
            }
        }
        if let Some(active_dev) = sole_active {
            return Ok(active_dev);
        }
    }
    check_cu("cuDeviceGet", unsafe { cu_device_get(&mut dev, 0) })?;
    Ok(dev)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    thread_local! {
        static MOCK_CTX: Cell<usize> = const { Cell::new(0) };
        static MOCK_DEV: Cell<CUdevice> = const { Cell::new(0) };
        static MOCK_GET_ERR: Cell<CUresult> = const { Cell::new(CUDA_SUCCESS) };
        static MOCK_SET_ERR: Cell<CUresult> = const { Cell::new(CUDA_SUCCESS) };
        static MOCK_ACTIVE_MASK: Cell<u32> = const { Cell::new(0) };
        static MOCK_SET_CALLS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
        static MOCK_GET_DEV_CALLS: Cell<usize> = const { Cell::new(0) };
    }

    unsafe extern "C" fn mock_get_current(pctx: *mut CUcontext) -> CUresult {
        let err = MOCK_GET_ERR.with(Cell::get);
        if err != CUDA_SUCCESS {
            return err;
        }
        MOCK_CTX.with(|c| unsafe { *pctx = c.get() as CUcontext });
        CUDA_SUCCESS
    }

    unsafe extern "C" fn mock_set_current(ctx: CUcontext) -> CUresult {
        let addr = ctx as usize;
        MOCK_SET_CALLS.with(|log| log.borrow_mut().push(addr));
        let err = MOCK_SET_ERR.with(Cell::get);
        if err != CUDA_SUCCESS {
            return err;
        }
        MOCK_CTX.with(|c| c.set(addr));
        CUDA_SUCCESS
    }

    unsafe extern "C" fn mock_ctx_get_device(dev: *mut CUdevice) -> CUresult {
        MOCK_DEV.with(|d| unsafe { *dev = d.get() });
        CUDA_SUCCESS
    }

    unsafe extern "C" fn mock_primary_ctx_get_state(
        dev: CUdevice,
        flags: *mut c_uint,
        active: *mut c_int,
    ) -> CUresult {
        unsafe {
            *flags = 0;
            *active = if (MOCK_ACTIVE_MASK.with(Cell::get) & (1u32 << (dev as u32))) != 0 {
                1
            } else {
                0
            };
        }
        CUDA_SUCCESS
    }

    unsafe extern "C" fn mock_device_get(dev: *mut CUdevice, ordinal: c_int) -> CUresult {
        MOCK_GET_DEV_CALLS.with(|n| n.set(n.get() + 1));
        unsafe { *dev = ordinal };
        CUDA_SUCCESS
    }

    #[test]
    fn scoped_cuda_context_restores_previous_context_and_skips_redundant_switch() {
        let rank1_ctx = 0x1111_usize;
        let rank0_ctx = 0x2222_usize;
        MOCK_GET_ERR.with(|e| e.set(CUDA_SUCCESS));
        MOCK_SET_ERR.with(|e| e.set(CUDA_SUCCESS));

        MOCK_CTX.with(|c| c.set(rank1_ctx));
        MOCK_SET_CALLS.with(|log| log.borrow_mut().clear());
        {
            let _guard = ScopedCudaContext::enter(
                rank0_ctx as CUcontext,
                mock_get_current,
                mock_set_current,
            )
            .expect("enter should succeed");
            assert_eq!(MOCK_CTX.with(Cell::get), rank0_ctx);
        }
        assert_eq!(MOCK_CTX.with(Cell::get), rank1_ctx);
        assert_eq!(
            MOCK_SET_CALLS.with(|log| log.borrow().clone()),
            vec![rank0_ctx, rank1_ctx]
        );

        // Unbound thread (NULL context) must also be restored to NULL on drop.
        MOCK_CTX.with(|c| c.set(0));
        MOCK_SET_CALLS.with(|log| log.borrow_mut().clear());
        {
            let _guard = ScopedCudaContext::enter(
                rank0_ctx as CUcontext,
                mock_get_current,
                mock_set_current,
            )
            .expect("enter from NULL should succeed");
            assert_eq!(MOCK_CTX.with(Cell::get), rank0_ctx);
        }
        assert_eq!(MOCK_CTX.with(Cell::get), 0);
        assert_eq!(
            MOCK_SET_CALLS.with(|log| log.borrow().clone()),
            vec![rank0_ctx, 0]
        );

        // Already on target context: zero cuCtxSetCurrent calls.
        MOCK_CTX.with(|c| c.set(rank0_ctx));
        MOCK_SET_CALLS.with(|log| log.borrow_mut().clear());
        {
            let _guard = ScopedCudaContext::enter(
                rank0_ctx as CUcontext,
                mock_get_current,
                mock_set_current,
            )
            .expect("same-context enter should succeed");
        }
        assert!(MOCK_SET_CALLS.with(|log| log.borrow().is_empty()));
    }

    #[test]
    fn scoped_cuda_context_propagates_errors_without_clobbering() {
        let rank1_ctx = 0x1111_usize;
        let rank0_ctx = 0x2222_usize;

        MOCK_CTX.with(|c| c.set(rank1_ctx));
        MOCK_GET_ERR.with(|e| e.set(201));
        MOCK_SET_ERR.with(|e| e.set(CUDA_SUCCESS));
        MOCK_SET_CALLS.with(|log| log.borrow_mut().clear());
        let err =
            ScopedCudaContext::enter(rank0_ctx as CUcontext, mock_get_current, mock_set_current);
        assert!(matches!(
            err,
            Err(CudaDriverError::DriverError {
                api: "cuCtxGetCurrent",
                code: 201
            })
        ));
        assert!(MOCK_SET_CALLS.with(|log| log.borrow().is_empty()));
        assert_eq!(MOCK_CTX.with(Cell::get), rank1_ctx);

        MOCK_GET_ERR.with(|e| e.set(CUDA_SUCCESS));
        MOCK_SET_ERR.with(|e| e.set(201));
        MOCK_SET_CALLS.with(|log| log.borrow_mut().clear());
        let err2 =
            ScopedCudaContext::enter(rank0_ctx as CUcontext, mock_get_current, mock_set_current);
        assert!(matches!(
            err2,
            Err(CudaDriverError::DriverError {
                api: "cuCtxSetCurrent",
                code: 201
            })
        ));
        // Only the failing enter call occurred; Drop must not invoke cuCtxSetCurrent again.
        assert_eq!(
            MOCK_SET_CALLS.with(|log| log.borrow().clone()),
            vec![rank0_ctx]
        );
        assert_eq!(MOCK_CTX.with(Cell::get), rank1_ctx);
        MOCK_SET_ERR.with(|e| e.set(CUDA_SUCCESS));
    }

    #[test]
    fn select_probe_device_prefers_active_context_or_sole_primary_ctx_over_ordinal_zero() {
        MOCK_GET_ERR.with(|e| e.set(CUDA_SUCCESS));
        MOCK_CTX.with(|c| c.set(0x1111));
        MOCK_DEV.with(|d| d.set(1));
        MOCK_ACTIVE_MASK.with(|m| m.set(0));
        MOCK_GET_DEV_CALLS.with(|n| n.set(0));

        let dev = unsafe {
            select_probe_device(
                2,
                mock_get_current,
                Some(mock_ctx_get_device),
                Some(mock_primary_ctx_get_state),
                mock_device_get,
            )
        }
        .expect("active device should resolve");
        assert_eq!(dev, 1);
        assert_eq!(MOCK_GET_DEV_CALLS.with(Cell::get), 0);

        // No current context, but only device 1 has an active primary context in this process.
        MOCK_CTX.with(|c| c.set(0));
        MOCK_ACTIVE_MASK.with(|m| m.set(0b10));
        let sole_dev = unsafe {
            select_probe_device(
                2,
                mock_get_current,
                Some(mock_ctx_get_device),
                Some(mock_primary_ctx_get_state),
                mock_device_get,
            )
        }
        .expect("sole active primary context should resolve");
        assert_eq!(sole_dev, 1);

        // Ambiguous (both active) or none active: fall back to cuDeviceGet(0).
        MOCK_ACTIVE_MASK.with(|m| m.set(0b11));
        let fallback_dev = unsafe {
            select_probe_device(
                2,
                mock_get_current,
                Some(mock_ctx_get_device),
                Some(mock_primary_ctx_get_state),
                mock_device_get,
            )
        }
        .expect("fallback device 0 should resolve");
        assert_eq!(fallback_dev, 0);
    }
}
