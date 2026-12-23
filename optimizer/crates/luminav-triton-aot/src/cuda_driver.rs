use std::collections::HashMap;
use std::ffi::{CString, c_char, c_int, c_void};
use std::sync::Mutex;

use libloading::Library;
use thiserror::Error;

pub use crate::cuda_context::resolve_cuda_cubin_arch;
use crate::cuda_context::{
    FnCuCtxGetCurrent, FnCuCtxGetDevice, FnCuCtxSetCurrent, FnCuDeviceGet, FnCuDeviceGetAttribute,
    FnCuDeviceGetCount, FnCuDeviceGetName, FnCuDevicePrimaryCtxGetState,
    FnCuDevicePrimaryCtxRelease, FnCuDevicePrimaryCtxRetain, FnCuInit, FnCuLaunchKernel,
    FnCuMemAllocV2, FnCuMemFreeV2, FnCuMemcpyDtoHV2, FnCuMemcpyHtoDV2, FnCuModuleGetFunction,
    FnCuModuleLoadData, FnCuModuleUnload, FnCuStreamSynchronize, ScopedCudaContext,
    select_probe_device,
};
use crate::manifest::{KernelMetadata, TargetBinaryConfig};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUdeviceptr = u64;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

pub static TRITON_NULL_SCRATCH: u64 = 0;

pub const SUPPORTED_CUDA_ARCHS: &[&str] = &[
    "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_103", "sm_120", "sm_121",
];

#[derive(Debug, Error)]
pub enum CudaDriverError {
    #[error("CUDA Driver library (nvcuda.dll / libcuda.so.1) not found: {0}")]
    LibraryLoad(#[from] libloading::Error),

    #[error("CUDA Driver API call '{api}' failed with CUresult = {code}")]
    DriverError { api: &'static str, code: CUresult },

    #[error("No CUDA-capable GPU detected")]
    NoDeviceFound,

    #[error("Unsupported NVIDIA SM architecture sm_{0}{1}")]
    UnsupportedArch(i32, i32),

    #[error("Invalid C symbol name: {0}")]
    InvalidSymbol(#[from] std::ffi::NulError),
}

#[inline]
pub(crate) fn check_cu(api: &'static str, code: CUresult) -> Result<(), CudaDriverError> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaDriverError::DriverError { api, code })
    }
}

pub struct CudaDriver {
    pub device: CUdevice,
    pub major: i32,
    pub minor: i32,
    pub arch_tag: String,
    pub device_name: String,
    device_count: c_int,
    retained_ctx: Mutex<Option<(CUdevice, usize)>>,
    cu_device_get: FnCuDeviceGet,
    cu_ctx_get_current: FnCuCtxGetCurrent,
    cu_ctx_get_device: Option<FnCuCtxGetDevice>,
    cu_ctx_set_current: FnCuCtxSetCurrent,
    cu_primary_ctx_get_state: Option<FnCuDevicePrimaryCtxGetState>,
    cu_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    cu_primary_ctx_release: Option<FnCuDevicePrimaryCtxRelease>,
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_unload: FnCuModuleUnload,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_mem_alloc: FnCuMemAllocV2,
    cu_mem_free: FnCuMemFreeV2,
    cu_memcpy_htod: FnCuMemcpyHtoDV2,
    cu_memcpy_dtoh: FnCuMemcpyDtoHV2,
    cu_stream_sync: FnCuStreamSynchronize,
    module_cache: Mutex<HashMap<String, (usize, usize)>>,
    _lib: Library,
}

unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

impl Drop for CudaDriver {
    fn drop(&mut self) {
        let retained = self.retained_ctx.get_mut().ok().and_then(Option::take);
        if let Some((retained_dev, ctx_addr)) = retained {
            if let Ok(cache) = self.module_cache.get_mut() {
                if !cache.is_empty()
                    && let Ok(_ctx_guard) = ScopedCudaContext::enter(
                        ctx_addr as CUcontext,
                        self.cu_ctx_get_current,
                        self.cu_ctx_set_current,
                    )
                {
                    for &(mod_addr, _) in cache.values() {
                        if mod_addr != 0 {
                            unsafe {
                                let _ = (self.cu_module_unload)(mod_addr as CUmodule);
                            }
                        }
                    }
                }
                cache.clear();
            }
            if let Some(release_fn) = self.cu_primary_ctx_release {
                unsafe {
                    let _ = release_fn(retained_dev);
                }
            }
        }
    }
}

impl CudaDriver {
    pub fn probe() -> Result<Self, CudaDriverError> {
        let lib = unsafe {
            #[cfg(target_os = "windows")]
            {
                // Restrict nvcuda.dll probing to System32 to prevent CWD DLL search-order hijacking.
                const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
                libloading::os::windows::Library::load_with_flags(
                    "nvcuda.dll",
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
                .map(Library::from)?
            }
            #[cfg(not(target_os = "windows"))]
            {
                Library::new("libcuda.so.1").or_else(|_| Library::new("libcuda.so"))?
            }
        };

        unsafe {
            let cu_init: FnCuInit = *lib.get(b"cuInit\0")?;
            let cu_device_get_count: FnCuDeviceGetCount = *lib.get(b"cuDeviceGetCount\0")?;
            let cu_device_get: FnCuDeviceGet = *lib.get(b"cuDeviceGet\0")?;
            let cu_device_get_attribute: FnCuDeviceGetAttribute =
                *lib.get(b"cuDeviceGetAttribute\0")?;
            let cu_primary_ctx_get_state: Option<FnCuDevicePrimaryCtxGetState> = lib
                .get::<FnCuDevicePrimaryCtxGetState>(b"cuDevicePrimaryCtxGetState\0")
                .ok()
                .map(|sym| *sym);
            let cu_primary_ctx_retain: FnCuDevicePrimaryCtxRetain =
                *lib.get(b"cuDevicePrimaryCtxRetain\0")?;
            let cu_primary_ctx_release: Option<FnCuDevicePrimaryCtxRelease> = lib
                .get::<FnCuDevicePrimaryCtxRelease>(b"cuDevicePrimaryCtxRelease_v2\0")
                .or_else(|_| lib.get::<FnCuDevicePrimaryCtxRelease>(b"cuDevicePrimaryCtxRelease\0"))
                .ok()
                .map(|sym| *sym);
            let cu_ctx_get_current: FnCuCtxGetCurrent = *lib.get(b"cuCtxGetCurrent\0")?;
            let cu_ctx_get_device: Option<FnCuCtxGetDevice> = lib
                .get::<FnCuCtxGetDevice>(b"cuCtxGetDevice\0")
                .ok()
                .map(|sym| *sym);
            let cu_ctx_set_current: FnCuCtxSetCurrent = *lib.get(b"cuCtxSetCurrent\0")?;
            let cu_module_load_data: FnCuModuleLoadData = *lib.get(b"cuModuleLoadData\0")?;
            let cu_module_unload: FnCuModuleUnload = *lib.get(b"cuModuleUnload\0")?;
            let cu_module_get_function: FnCuModuleGetFunction =
                *lib.get(b"cuModuleGetFunction\0")?;
            let cu_launch_kernel: FnCuLaunchKernel = *lib.get(b"cuLaunchKernel\0")?;
            let cu_mem_alloc: FnCuMemAllocV2 = *lib.get(b"cuMemAlloc_v2\0")?;
            let cu_mem_free: FnCuMemFreeV2 = *lib.get(b"cuMemFree_v2\0")?;
            let cu_memcpy_htod: FnCuMemcpyHtoDV2 = *lib.get(b"cuMemcpyHtoD_v2\0")?;
            let cu_memcpy_dtoh: FnCuMemcpyDtoHV2 = *lib.get(b"cuMemcpyDtoH_v2\0")?;
            let cu_stream_sync: FnCuStreamSynchronize = *lib.get(b"cuStreamSynchronize\0")?;

            check_cu("cuInit", cu_init(0))?;

            let mut count: c_int = 0;
            if cu_device_get_count(&mut count) != CUDA_SUCCESS || count <= 0 {
                return Err(CudaDriverError::NoDeviceFound);
            }

            let dev = select_probe_device(
                count,
                cu_ctx_get_current,
                cu_ctx_get_device,
                cu_primary_ctx_get_state,
                cu_device_get,
            )?;

            let (mut major, mut minor): (c_int, c_int) = (0, 0);
            for (dst, attr) in [
                (&mut major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
                (&mut minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
            ] {
                check_cu(
                    "cuDeviceGetAttribute",
                    cu_device_get_attribute(dst, attr, dev),
                )?;
            }

            let arch_tag = resolve_cuda_cubin_arch(major, minor, SUPPORTED_CUDA_ARCHS)
                .ok_or(CudaDriverError::UnsupportedArch(major, minor))?;

            let mut name_buf = [0u8; 256];
            let device_name = lib
                .get::<FnCuDeviceGetName>(b"cuDeviceGetName\0")
                .ok()
                .filter(|f| f(name_buf.as_mut_ptr() as *mut c_char, 256, dev) == CUDA_SUCCESS)
                .map(|_| {
                    let end = name_buf.iter().position(|&b| b == 0).unwrap_or(256);
                    String::from_utf8_lossy(&name_buf[..end]).trim().to_string()
                })
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("CUDA {arch_tag}"));

            // Defer cuDevicePrimaryCtxRetain until the first real GPU operation so hardware
            // probing creates zero CUDA contexts and allocates zero VRAM on any rank.
            Ok(Self {
                device: dev,
                major,
                minor,
                arch_tag,
                device_name,
                device_count: count,
                retained_ctx: Mutex::new(None),
                cu_device_get,
                cu_ctx_get_current,
                cu_ctx_get_device,
                cu_ctx_set_current,
                cu_primary_ctx_get_state,
                cu_primary_ctx_retain,
                cu_primary_ctx_release,
                cu_module_load_data,
                cu_module_unload,
                cu_module_get_function,
                cu_launch_kernel,
                cu_mem_alloc,
                cu_mem_free,
                cu_memcpy_htod,
                cu_memcpy_dtoh,
                cu_stream_sync,
                module_cache: Mutex::new(HashMap::new()),
                _lib: lib,
            })
        }
    }

    fn ensure_retained_context(&self) -> Result<CUcontext, CudaDriverError> {
        let mut guard = self.retained_ctx.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((_, ctx_addr)) = *guard {
            return Ok(ctx_addr as CUcontext);
        }
        let dev = unsafe {
            select_probe_device(
                self.device_count,
                self.cu_ctx_get_current,
                self.cu_ctx_get_device,
                self.cu_primary_ctx_get_state,
                self.cu_device_get,
            )?
        };
        let mut ctx: CUcontext = std::ptr::null_mut();
        check_cu("cuDevicePrimaryCtxRetain", unsafe {
            (self.cu_primary_ctx_retain)(&mut ctx, dev)
        })?;
        *guard = Some((dev, ctx as usize));
        Ok(ctx)
    }

    #[inline]
    fn enter_context(&self) -> Result<ScopedCudaContext, CudaDriverError> {
        let ctx = self.ensure_retained_context()?;
        ScopedCudaContext::enter(ctx, self.cu_ctx_get_current, self.cu_ctx_set_current)
    }

    pub fn alloc_bytes(&self, byte_size: usize) -> Result<CUdeviceptr, CudaDriverError> {
        let _ctx = self.enter_context()?;
        let mut dptr: CUdeviceptr = 0;
        check_cu("cuMemAlloc_v2", unsafe {
            (self.cu_mem_alloc)(&mut dptr, byte_size.max(16))
        })?;
        Ok(dptr)
    }

    pub fn upload_into(
        &self,
        dptr: CUdeviceptr,
        host_slice: &[f32],
    ) -> Result<(), CudaDriverError> {
        let _ctx = self.enter_context()?;
        let byte_size = std::mem::size_of_val(host_slice);
        if byte_size > 0 {
            check_cu("cuMemcpyHtoD_v2", unsafe {
                (self.cu_memcpy_htod)(dptr, host_slice.as_ptr().cast(), byte_size)
            })?;
        }
        Ok(())
    }

    pub fn download_from(
        &self,
        dptr: CUdeviceptr,
        host_slice: &mut [f32],
    ) -> Result<(), CudaDriverError> {
        let _ctx = self.enter_context()?;
        let byte_size = std::mem::size_of_val(host_slice);
        if byte_size > 0 {
            check_cu("cuMemcpyDtoH_v2", unsafe {
                (self.cu_memcpy_dtoh)(host_slice.as_mut_ptr().cast(), dptr, byte_size)
            })?;
        }
        Ok(())
    }

    pub fn alloc_and_upload(&self, host_slice: &[f32]) -> Result<CUdeviceptr, CudaDriverError> {
        let dptr = self.alloc_bytes(std::mem::size_of_val(host_slice))?;
        if let Err(e) = self.upload_into(dptr, host_slice) {
            self.free_device_ptr(dptr);
            return Err(e);
        }
        Ok(dptr)
    }

    pub fn download_and_free(
        &self,
        dptr: CUdeviceptr,
        host_slice: &mut [f32],
    ) -> Result<(), CudaDriverError> {
        let _ctx = self.enter_context()?;
        let byte_size = std::mem::size_of_val(host_slice);
        let dl = if byte_size > 0 {
            check_cu("cuMemcpyDtoH_v2", unsafe {
                (self.cu_memcpy_dtoh)(host_slice.as_mut_ptr().cast(), dptr, byte_size)
            })
        } else {
            Ok(())
        };
        let res = unsafe { (self.cu_mem_free)(dptr) };
        dl?;
        check_cu("cuMemFree_v2", res)
    }

    pub fn free_device_ptr(&self, dptr: CUdeviceptr) {
        if dptr != 0
            && let Ok(_ctx) = self.enter_context()
        {
            unsafe {
                let _ = (self.cu_mem_free)(dptr);
            }
        }
    }

    pub fn launch_cubin_kernel(
        &self,
        cubin_bytes: &[u8],
        meta: &KernelMetadata,
        target_cfg: &TargetBinaryConfig,
        grid_x: u32,
        user_arg_ptrs: &[*mut c_void],
    ) -> Result<(), CudaDriverError> {
        let _ctx = self.enter_context()?;
        let mut launch_params =
            pack_triton_abi_args(user_arg_ptrs, target_cfg.num_trailing_scratch_ptrs);
        // Key includes kernel_name so distinct constexpr specializations sharing a symbol_name never collide.
        let cache_key = format!(
            "{}::{}::{}",
            meta.kernel_name, meta.symbol_name, target_cfg.arch
        );

        let func: CUfunction = {
            let mut cache = self.module_cache.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(&(_, func_addr)) = cache.get(&cache_key) {
                func_addr as CUfunction
            } else {
                let mut module: CUmodule = std::ptr::null_mut();
                let mut loaded_func: CUfunction = std::ptr::null_mut();
                let sym = CString::new(meta.symbol_name.as_str())?;
                unsafe {
                    let raw = cubin_bytes.as_ptr().cast();
                    check_cu(
                        "cuModuleLoadData",
                        (self.cu_module_load_data)(&mut module, raw),
                    )?;
                    let res = (self.cu_module_get_function)(&mut loaded_func, module, sym.as_ptr());
                    if res != CUDA_SUCCESS {
                        let _ = (self.cu_module_unload)(module);
                        return Err(CudaDriverError::DriverError {
                            api: "cuModuleGetFunction",
                            code: res,
                        });
                    }
                }
                cache.insert(cache_key, (module as usize, loaded_func as usize));
                loaded_func
            }
        };

        unsafe {
            let block_x = target_cfg.block_threads.max(32);
            check_cu(
                "cuLaunchKernel",
                (self.cu_launch_kernel)(
                    func,
                    grid_x.max(1),
                    1,
                    1,
                    block_x,
                    1,
                    1,
                    target_cfg.shared_memory_bytes,
                    std::ptr::null_mut(),
                    launch_params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
            )?;
            check_cu(
                "cuStreamSynchronize",
                (self.cu_stream_sync)(std::ptr::null_mut()),
            )?;
        }

        Ok(())
    }
}

pub fn pack_triton_abi_args(
    user_arg_ptrs: &[*mut c_void],
    num_trailing_scratch_ptrs: usize,
) -> Vec<*mut c_void> {
    let mut args = Vec::with_capacity(user_arg_ptrs.len() + num_trailing_scratch_ptrs);
    args.extend_from_slice(user_arg_ptrs);
    let scratch_ptr = (&TRITON_NULL_SCRATCH as *const u64) as *mut c_void;
    for _ in 0..num_trailing_scratch_ptrs {
        args.push(scratch_ptr);
    }
    args
}
