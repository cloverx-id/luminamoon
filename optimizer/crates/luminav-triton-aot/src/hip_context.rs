use std::ffi::{c_char, c_int, c_uint, c_void};

use crate::hip_driver::{
    HipDevice, HipDevicePropBuffer, HipDeviceptr, HipDriverError, HipError, HipFunction, HipModule,
    HipStream, check_hip,
};

pub(crate) type FnHipInit = unsafe extern "C" fn(c_uint) -> HipError;
pub(crate) type FnHipGetDeviceCount = unsafe extern "C" fn(*mut c_int) -> HipError;
pub(crate) type FnHipGetDevice = unsafe extern "C" fn(*mut HipDevice) -> HipError;
pub(crate) type FnHipSetDevice = unsafe extern "C" fn(HipDevice) -> HipError;
pub(crate) type FnHipGetDeviceProperties =
    unsafe extern "C" fn(*mut HipDevicePropBuffer, HipDevice) -> HipError;
pub(crate) type FnHipModuleLoadData =
    unsafe extern "C" fn(*mut HipModule, *const c_void) -> HipError;
pub(crate) type FnHipModuleUnload = unsafe extern "C" fn(HipModule) -> HipError;
pub(crate) type FnHipModuleGetFunction =
    unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> HipError;
pub(crate) type FnHipModuleLaunchKernel = unsafe extern "C" fn(
    HipFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    HipStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> HipError;
pub(crate) type FnHipMalloc = unsafe extern "C" fn(*mut HipDeviceptr, usize) -> HipError;
pub(crate) type FnHipFree = unsafe extern "C" fn(HipDeviceptr) -> HipError;
pub(crate) type FnHipMemcpyAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_uint, HipStream) -> HipError;
pub(crate) type FnHipStreamSynchronize = unsafe extern "C" fn(HipStream) -> HipError;

pub fn resolve_amd_gfx_arch(gcn_arch_raw: &str, available: &[&str]) -> Option<String> {
    let base = gcn_arch_raw
        .trim_matches('\0')
        .trim()
        .split(':')
        .next()
        .unwrap_or("")
        .trim();
    if available.contains(&base) {
        return Some(base.to_string());
    }
    let fallback = if matches!(base, "gfx940" | "gfx941" | "gfx950") {
        Some("gfx942")
    } else if base.starts_with("gfx125") {
        // Why: gfx125x (Instinct MI450) has a distinct ISA from RDNA 3/4; never fall back to gfx1100.
        Some("gfx1250")
    } else if base.starts_with("gfx120") {
        Some("gfx1200")
    } else if base.starts_with("gfx11") {
        Some("gfx1100")
    } else {
        None
    };
    fallback
        .filter(|f| available.contains(f))
        .map(str::to_string)
}

#[inline]
pub fn wavefront_size_for_arch(arch: &str) -> u32 {
    if arch.starts_with("gfx10") || arch.starts_with("gfx11") || arch.starts_with("gfx12") {
        32
    } else {
        64
    }
}

pub fn extract_gcn_arch_from_prop_bytes(bytes: &[u8]) -> Option<String> {
    for (i, w) in bytes.windows(6).enumerate() {
        if &w[..3] == b"gfx" && w[3..6].iter().all(u8::is_ascii_alphanumeric) {
            let end = bytes[i..]
                .iter()
                .position(|&b| b == 0)
                .map_or(bytes.len(), |p| i + p);
            if let Ok(s) = std::str::from_utf8(&bytes[i..end]) {
                return Some(s.to_string());
            }
        }
    }
    None
}

// Restores the caller thread's active HIP device so multi-GPU ROCm ranks keep their device binding.
pub(crate) struct ScopedHipDevice {
    hip_set_device: FnHipSetDevice,
    restore: Option<HipDevice>,
}

impl ScopedHipDevice {
    pub(crate) fn enter(
        target: HipDevice,
        hip_get_device: FnHipGetDevice,
        hip_set_device: FnHipSetDevice,
    ) -> Result<Self, HipDriverError> {
        let mut prev: HipDevice = 0;
        check_hip("hipGetDevice", unsafe { hip_get_device(&mut prev) })?;
        if prev == target {
            return Ok(Self {
                hip_set_device,
                restore: None,
            });
        }
        check_hip("hipSetDevice", unsafe { hip_set_device(target) })?;
        Ok(Self {
            hip_set_device,
            restore: Some(prev),
        })
    }
}

impl Drop for ScopedHipDevice {
    fn drop(&mut self) {
        if let Some(prev) = self.restore {
            unsafe {
                let _ = (self.hip_set_device)(prev);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hip_driver::HIP_SUCCESS;
    use std::cell::{Cell, RefCell};

    thread_local! {
        static MOCK_HIP_DEV: Cell<HipDevice> = const { Cell::new(0) };
        static MOCK_HIP_GET_ERR: Cell<HipError> = const { Cell::new(HIP_SUCCESS) };
        static MOCK_HIP_SET_ERR: Cell<HipError> = const { Cell::new(HIP_SUCCESS) };
        static MOCK_HIP_SET_CALLS: RefCell<Vec<HipDevice>> = const { RefCell::new(Vec::new()) };
    }

    unsafe extern "C" fn mock_get_device(dev: *mut HipDevice) -> HipError {
        let err = MOCK_HIP_GET_ERR.with(Cell::get);
        if err != HIP_SUCCESS {
            return err;
        }
        MOCK_HIP_DEV.with(|d| unsafe { *dev = d.get() });
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_set_device(dev: HipDevice) -> HipError {
        MOCK_HIP_SET_CALLS.with(|log| log.borrow_mut().push(dev));
        let err = MOCK_HIP_SET_ERR.with(Cell::get);
        if err != HIP_SUCCESS {
            return err;
        }
        MOCK_HIP_DEV.with(|d| d.set(dev));
        HIP_SUCCESS
    }

    #[test]
    fn scoped_hip_device_restores_previous_device_and_handles_errors() {
        MOCK_HIP_GET_ERR.with(|e| e.set(HIP_SUCCESS));
        MOCK_HIP_SET_ERR.with(|e| e.set(HIP_SUCCESS));
        MOCK_HIP_DEV.with(|d| d.set(1));
        MOCK_HIP_SET_CALLS.with(|log| log.borrow_mut().clear());
        {
            let _guard = ScopedHipDevice::enter(0, mock_get_device, mock_set_device)
                .expect("enter should succeed");
            assert_eq!(MOCK_HIP_DEV.with(Cell::get), 0);
        }
        assert_eq!(MOCK_HIP_DEV.with(Cell::get), 1);
        assert_eq!(
            MOCK_HIP_SET_CALLS.with(|log| log.borrow().clone()),
            vec![0, 1]
        );

        // Same device: zero hipSetDevice calls.
        MOCK_HIP_SET_CALLS.with(|log| log.borrow_mut().clear());
        {
            let _guard = ScopedHipDevice::enter(1, mock_get_device, mock_set_device)
                .expect("same-device enter should succeed");
        }
        assert!(MOCK_HIP_SET_CALLS.with(|log| log.borrow().is_empty()));

        // Error in hipGetDevice: does not call hipSetDevice.
        MOCK_HIP_GET_ERR.with(|e| e.set(1));
        let err = ScopedHipDevice::enter(0, mock_get_device, mock_set_device);
        assert!(matches!(
            err,
            Err(HipDriverError::DriverError {
                api: "hipGetDevice",
                code: 1
            })
        ));
        assert!(MOCK_HIP_SET_CALLS.with(|log| log.borrow().is_empty()));
        MOCK_HIP_GET_ERR.with(|e| e.set(HIP_SUCCESS));
    }
}
