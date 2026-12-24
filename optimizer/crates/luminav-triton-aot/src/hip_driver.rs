use std::collections::HashMap;
use std::ffi::{CString, c_int, c_uint, c_void};
use std::sync::Mutex;

use libloading::Library;
use thiserror::Error;

use crate::cuda_driver::pack_triton_abi_args;
use crate::hip_context::{
    FnHipFree, FnHipGetDevice, FnHipGetDeviceCount, FnHipGetDeviceProperties, FnHipInit,
    FnHipMalloc, FnHipMemcpyAsync, FnHipModuleGetFunction, FnHipModuleLaunchKernel,
    FnHipModuleLoadData, FnHipModuleUnload, FnHipSetDevice, FnHipStreamSynchronize,
    ScopedHipDevice,
};
pub use crate::hip_context::{
    extract_gcn_arch_from_prop_bytes, resolve_amd_gfx_arch, wavefront_size_for_arch,
};
use crate::manifest::{KernelMetadata, TargetBinaryConfig};

pub type HipError = c_int;
pub type HipDevice = c_int;
pub type HipModule = *mut c_void;
pub type HipFunction = *mut c_void;
pub type HipStream = *mut c_void;
pub type HipDeviceptr = *mut c_void;

pub const HIP_SUCCESS: HipError = 0;
pub const HIP_MEMCPY_HOST_TO_DEVICE: c_uint = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: c_uint = 2;
pub const SUPPORTED_ROCM_ARCHS: &[&str] = &[
    "gfx908", "gfx90a", "gfx942", "gfx950", "gfx1100", "gfx1103", "gfx1151", "gfx1200", "gfx1201",
    "gfx1250",
];

#[repr(C, align(16))]
pub struct HipDevicePropBuffer {
    pub raw: [u8; 4096],
}
impl Default for HipDevicePropBuffer {
    fn default() -> Self {
        Self { raw: [0u8; 4096] }
    }
}

#[derive(Debug, Error)]
pub enum HipDriverError {
    #[error("ROCm HIP Driver library (amdhip64.dll / libamdhip64.so) not found: {0}")]
    LibraryLoad(#[from] libloading::Error),
    #[error("ROCm HIP API call '{api}' failed with hipError_t = {code}")]
    DriverError { api: &'static str, code: HipError },
    #[error("No ROCm-capable AMD GPU detected")]
    NoDeviceFound,
    #[error("Unsupported AMD GCN/CDNA/RDNA architecture '{0}'")]
    UnsupportedArch(String),
    #[error("Invalid C symbol name: {0}")]
    InvalidSymbol(#[from] std::ffi::NulError),
}

#[inline]
pub(crate) fn check_hip(api: &'static str, code: HipError) -> Result<(), HipDriverError> {
    if code == HIP_SUCCESS {
        Ok(())
    } else {
        Err(HipDriverError::DriverError { api, code })
    }
}

pub const HIP_DLL_CANDIDATES_WINDOWS: &[&str] = &[
    "amdhip64_10.dll",
    "amdhip64_7.dll",
    "amdhip64_6.dll",
    "amdhip64.dll",
];
pub const HIP_SO_CANDIDATES_UNIX: &[&str] = &[
    "libamdhip64.so.10",
    "libamdhip64.so.7",
    "libamdhip64.so.6",
    "libamdhip64.so",
    "libamdhip64.so.5",
];

pub fn candidate_hip_lib_names() -> &'static [&'static str] {
    if cfg!(target_os = "windows") {
        HIP_DLL_CANDIDATES_WINDOWS
    } else {
        HIP_SO_CANDIDATES_UNIX
    }
}

pub struct HipDriver {
    pub device: HipDevice,
    pub gcn_arch_name: String,
    pub arch_tag: String,
    pub device_name: String,
    pub warp_size: u32,
    hip_get_device: FnHipGetDevice,
    hip_set_device: FnHipSetDevice,
    hip_module_load_data: FnHipModuleLoadData,
    hip_module_unload: FnHipModuleUnload,
    hip_module_get_function: FnHipModuleGetFunction,
    hip_module_launch_kernel: FnHipModuleLaunchKernel,
    hip_malloc: FnHipMalloc,
    hip_free: FnHipFree,
    hip_memcpy_async: FnHipMemcpyAsync,
    hip_stream_sync: FnHipStreamSynchronize,
    module_cache: Mutex<HashMap<String, (usize, usize)>>,
    _lib: Library,
}

unsafe impl Send for HipDriver {}
unsafe impl Sync for HipDriver {}

impl Drop for HipDriver {
    fn drop(&mut self) {
        if let Ok(cache) = self.module_cache.get_mut() {
            if !cache.is_empty()
                && let Ok(_dev_guard) =
                    ScopedHipDevice::enter(self.device, self.hip_get_device, self.hip_set_device)
            {
                for &(mod_addr, _) in cache.values() {
                    if mod_addr != 0 {
                        unsafe {
                            let _ = (self.hip_module_unload)(mod_addr as HipModule);
                        }
                    }
                }
            }
            cache.clear();
        }
    }
}

fn load_hip_library() -> Result<Library, HipDriverError> {
    let mut last_err = None;
    #[cfg(target_os = "windows")]
    {
        // Restrict Windows HIP DLL loading to System32 first, then resolved %HIP_PATH%\bin, never CWD.
        use libloading::os::windows::Library as WinLib;
        const SYS32: u32 = 0x0000_0800;
        const DLL_DEF: u32 = 0x0000_0100 | 0x0000_1000;
        let hip_bin = std::env::var_os("HIP_PATH")
            .and_then(|p| std::fs::canonicalize(std::path::PathBuf::from(p).join("bin")).ok());
        for &cand in candidate_hip_lib_names() {
            match unsafe { WinLib::load_with_flags(cand, SYS32).map(Library::from) } {
                Ok(l) => return Ok(l),
                Err(e) => last_err = Some(e),
            }
            if let Some(full) = hip_bin
                .as_ref()
                .map(|d| d.join(cand))
                .filter(|p| p.is_file())
            {
                match unsafe { WinLib::load_with_flags(&full, DLL_DEF).map(Library::from) } {
                    Ok(l) => return Ok(l),
                    Err(e) => last_err = Some(e),
                }
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    for &cand in candidate_hip_lib_names() {
        match unsafe { Library::new(cand) } {
            Ok(l) => return Ok(l),
            Err(e) => last_err = Some(e),
        }
    }
    Err(HipDriverError::LibraryLoad(last_err.unwrap()))
}

impl HipDriver {
    pub fn probe() -> Result<Self, HipDriverError> {
        let lib = load_hip_library()?;

        unsafe {
            let hip_init: FnHipInit = *lib.get(b"hipInit\0")?;
            let hip_get_device_count: FnHipGetDeviceCount = *lib.get(b"hipGetDeviceCount\0")?;
            let hip_get_device: FnHipGetDevice = *lib.get(b"hipGetDevice\0")?;
            let hip_set_device: FnHipSetDevice = *lib.get(b"hipSetDevice\0")?;
            let hip_get_device_props: FnHipGetDeviceProperties = *lib
                .get(b"hipGetDevicePropertiesR0600\0")
                .or_else(|_| lib.get(b"hipGetDeviceProperties\0"))?;
            let hip_module_load_data: FnHipModuleLoadData = *lib.get(b"hipModuleLoadData\0")?;
            let hip_module_unload: FnHipModuleUnload = *lib.get(b"hipModuleUnload\0")?;
            let hip_module_get_function: FnHipModuleGetFunction =
                *lib.get(b"hipModuleGetFunction\0")?;
            let hip_module_launch_kernel: FnHipModuleLaunchKernel =
                *lib.get(b"hipModuleLaunchKernel\0")?;
            let hip_malloc: FnHipMalloc = *lib.get(b"hipMalloc\0")?;
            let hip_free: FnHipFree = *lib.get(b"hipFree\0")?;
            let hip_memcpy_async: FnHipMemcpyAsync = *lib.get(b"hipMemcpyAsync\0")?;
            let hip_stream_sync: FnHipStreamSynchronize = *lib.get(b"hipStreamSynchronize\0")?;

            check_hip("hipInit", hip_init(0))?;
            let mut count: c_int = 0;
            if hip_get_device_count(&mut count) != HIP_SUCCESS || count <= 0 {
                return Err(HipDriverError::NoDeviceFound);
            }
            let mut dev: HipDevice = 0;
            check_hip("hipGetDevice", hip_get_device(&mut dev))?;
            let mut prop_buf = HipDevicePropBuffer::default();
            check_hip(
                "hipGetDeviceProperties",
                hip_get_device_props(&mut prop_buf, dev),
            )?;
            let gcn_arch_name = extract_gcn_arch_from_prop_bytes(&prop_buf.raw)
                .or_else(|| {
                    std::env::var("LUMINAV_ROCM_ARCH")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                })
                .ok_or_else(|| HipDriverError::UnsupportedArch("unknown".to_string()))?;
            let arch_tag = resolve_amd_gfx_arch(&gcn_arch_name, SUPPORTED_ROCM_ARCHS)
                .ok_or_else(|| HipDriverError::UnsupportedArch(gcn_arch_name.clone()))?;
            let warp_size = wavefront_size_for_arch(&arch_tag);
            let name_end = prop_buf.raw[..256]
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(256);
            let raw_name = String::from_utf8_lossy(&prop_buf.raw[..name_end])
                .trim()
                .to_string();
            let device_name = if raw_name.is_empty() {
                format!("ROCm {arch_tag}")
            } else {
                raw_name
            };
            Ok(Self {
                device: dev,
                gcn_arch_name,
                arch_tag,
                device_name,
                warp_size,
                hip_get_device,
                hip_set_device,
                hip_module_load_data,
                hip_module_unload,
                hip_module_get_function,
                hip_module_launch_kernel,
                hip_malloc,
                hip_free,
                hip_memcpy_async,
                hip_stream_sync,
                module_cache: Mutex::new(HashMap::new()),
                _lib: lib,
            })
        }
    }

    #[inline]
    fn enter_device(&self) -> Result<ScopedHipDevice, HipDriverError> {
        ScopedHipDevice::enter(self.device, self.hip_get_device, self.hip_set_device)
    }

    pub fn alloc_bytes(&self, byte_size: usize) -> Result<u64, HipDriverError> {
        let _dev = self.enter_device()?;
        let mut dptr: HipDeviceptr = std::ptr::null_mut();
        check_hip("hipMalloc", unsafe {
            (self.hip_malloc)(&mut dptr, byte_size.max(16))
        })?;
        Ok(dptr as u64)
    }

    fn memcpy_sync(
        &self,
        api: &'static str,
        dst: *mut c_void,
        src: *const c_void,
        byte_size: usize,
        kind: c_uint,
    ) -> Result<(), HipDriverError> {
        let _dev = self.enter_device()?;
        if byte_size > 0 {
            let null = std::ptr::null_mut();
            check_hip(api, unsafe {
                (self.hip_memcpy_async)(dst, src, byte_size, kind, null)
            })?;
            // Synchronize before returning so callers can drop or reuse host buffers safely.
            check_hip("hipStreamSynchronize", unsafe {
                (self.hip_stream_sync)(null)
            })?;
        }
        Ok(())
    }

    pub fn upload_into(&self, dptr: u64, host_slice: &[f32]) -> Result<(), HipDriverError> {
        self.memcpy_sync(
            "hipMemcpyAsync(HtoD)",
            dptr as HipDeviceptr,
            host_slice.as_ptr().cast(),
            std::mem::size_of_val(host_slice),
            HIP_MEMCPY_HOST_TO_DEVICE,
        )
    }

    pub fn download_from(&self, dptr: u64, host_slice: &mut [f32]) -> Result<(), HipDriverError> {
        self.memcpy_sync(
            "hipMemcpyAsync(DtoH)",
            host_slice.as_mut_ptr().cast(),
            dptr as *const c_void,
            std::mem::size_of_val(host_slice),
            HIP_MEMCPY_DEVICE_TO_HOST,
        )
    }

    pub fn alloc_and_upload(&self, host_slice: &[f32]) -> Result<u64, HipDriverError> {
        let dptr = self.alloc_bytes(std::mem::size_of_val(host_slice))?;
        if let Err(e) = self.upload_into(dptr, host_slice) {
            self.free_device_ptr(dptr);
            return Err(e);
        }
        Ok(dptr)
    }

    pub fn download_and_free(
        &self,
        dptr: u64,
        host_slice: &mut [f32],
    ) -> Result<(), HipDriverError> {
        let _dev = self.enter_device()?;
        let byte_size = std::mem::size_of_val(host_slice);
        let dl = if byte_size > 0 {
            let null = std::ptr::null_mut();
            check_hip("hipMemcpyAsync(DtoH)", unsafe {
                (self.hip_memcpy_async)(
                    host_slice.as_mut_ptr().cast(),
                    dptr as *const c_void,
                    byte_size,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    null,
                )
            })
            .and_then(|()| {
                check_hip("hipStreamSynchronize", unsafe {
                    (self.hip_stream_sync)(null)
                })
            })
        } else {
            Ok(())
        };
        let res = unsafe { (self.hip_free)(dptr as HipDeviceptr) };
        dl?;
        check_hip("hipFree", res)
    }

    pub fn free_device_ptr(&self, dptr: u64) {
        if dptr != 0
            && let Ok(_dev) = self.enter_device()
        {
            unsafe {
                let _ = (self.hip_free)(dptr as HipDeviceptr);
            }
        }
    }

    pub fn launch_hsaco_kernel(
        &self,
        hsaco_bytes: &[u8],
        meta: &KernelMetadata,
        target_cfg: &TargetBinaryConfig,
        grid_x: u32,
        user_arg_ptrs: &[*mut c_void],
    ) -> Result<(), HipDriverError> {
        let _dev = self.enter_device()?;
        let mut launch_params =
            pack_triton_abi_args(user_arg_ptrs, target_cfg.num_trailing_scratch_ptrs);
        // Key includes kernel_name so distinct constexpr specializations sharing a symbol_name never collide.
        let cache_key = format!(
            "{}::{}::{}",
            meta.kernel_name, meta.symbol_name, target_cfg.arch
        );

        let func: HipFunction = {
            let mut cache = self.module_cache.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(&(_, func_addr)) = cache.get(&cache_key) {
                func_addr as HipFunction
            } else {
                let mut module: HipModule = std::ptr::null_mut();
                let mut loaded_func: HipFunction = std::ptr::null_mut();
                let sym = CString::new(meta.symbol_name.as_str())?;
                unsafe {
                    let raw = hsaco_bytes.as_ptr().cast();
                    check_hip(
                        "hipModuleLoadData",
                        (self.hip_module_load_data)(&mut module, raw),
                    )?;
                    let res =
                        (self.hip_module_get_function)(&mut loaded_func, module, sym.as_ptr());
                    if res != HIP_SUCCESS {
                        let _ = (self.hip_module_unload)(module);
                        return Err(HipDriverError::DriverError {
                            api: "hipModuleGetFunction",
                            code: res,
                        });
                    }
                }
                cache.insert(cache_key, (module as usize, loaded_func as usize));
                loaded_func
            }
        };

        unsafe {
            let block_x = target_cfg.block_threads.max(self.warp_size);
            let null = std::ptr::null_mut();
            let launch_res = (self.hip_module_launch_kernel)(
                func,
                grid_x.max(1),
                1,
                1,
                block_x,
                1,
                1,
                target_cfg.shared_memory_bytes,
                null,
                launch_params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            check_hip("hipModuleLaunchKernel", launch_res)?;
            check_hip("hipStreamSynchronize", (self.hip_stream_sync)(null))?;
        }
        Ok(())
    }
}
