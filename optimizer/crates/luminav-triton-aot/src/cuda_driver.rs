use std::collections::HashMap;
use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::sync::Mutex;

use libloading::Library;
use thiserror::Error;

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
    "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_103", "sm_120",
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
fn check_cu(api: &'static str, code: CUresult) -> Result<(), CudaDriverError> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaDriverError::DriverError { api, code })
    }
}

type FnCuInit = unsafe extern "C" fn(flags: c_uint) -> CUresult;
type FnCuDeviceGetCount = unsafe extern "C" fn(count: *mut c_int) -> CUresult;
type FnCuDeviceGet = unsafe extern "C" fn(device: *mut CUdevice, ordinal: c_int) -> CUresult;
type FnCuDeviceGetName =
    unsafe extern "C" fn(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
type FnCuDeviceGetAttribute =
    unsafe extern "C" fn(pi: *mut c_int, attrib: c_int, dev: CUdevice) -> CUresult;
type FnCuDevicePrimaryCtxRetain =
    unsafe extern "C" fn(pctx: *mut CUcontext, dev: CUdevice) -> CUresult;
type FnCuDevicePrimaryCtxRelease = unsafe extern "C" fn(dev: CUdevice) -> CUresult;
type FnCuCtxSetCurrent = unsafe extern "C" fn(ctx: CUcontext) -> CUresult;
type FnCuModuleLoadData =
    unsafe extern "C" fn(module: *mut CUmodule, image: *const c_void) -> CUresult;
type FnCuModuleUnload = unsafe extern "C" fn(hmod: CUmodule) -> CUresult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(hfunc: *mut CUfunction, hmod: CUmodule, name: *const c_char) -> CUresult;
type FnCuLaunchKernel = unsafe extern "C" fn(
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
type FnCuMemAllocV2 = unsafe extern "C" fn(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
type FnCuMemFreeV2 = unsafe extern "C" fn(dptr: CUdeviceptr) -> CUresult;
type FnCuMemcpyHtoDV2 = unsafe extern "C" fn(
    dst_device: CUdeviceptr,
    src_host: *const c_void,
    byte_count: usize,
) -> CUresult;
type FnCuMemcpyDtoHV2 = unsafe extern "C" fn(
    dst_host: *mut c_void,
    src_device: CUdeviceptr,
    byte_count: usize,
) -> CUresult;
type FnCuStreamSynchronize = unsafe extern "C" fn(h_stream: CUstream) -> CUresult;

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

pub struct CudaDriver {
    pub device: CUdevice,
    pub context: CUcontext,
    pub major: i32,
    pub minor: i32,
    pub arch_tag: String,
    pub device_name: String,
    cu_ctx_set_current: FnCuCtxSetCurrent,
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
        unsafe {
            let _ = (self.cu_ctx_set_current)(self.context);
        }
        if let Ok(cache) = self.module_cache.get_mut() {
            for &(mod_addr, _) in cache.values() {
                if mod_addr != 0 {
                    unsafe {
                        let _ = (self.cu_module_unload)(mod_addr as CUmodule);
                    }
                }
            }
            cache.clear();
        }
        if let Some(release_fn) = self.cu_primary_ctx_release {
            unsafe {
                let _ = release_fn(self.device);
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
            let cu_primary_ctx_retain: FnCuDevicePrimaryCtxRetain =
                *lib.get(b"cuDevicePrimaryCtxRetain\0")?;
            let cu_primary_ctx_release: Option<FnCuDevicePrimaryCtxRelease> = lib
                .get::<FnCuDevicePrimaryCtxRelease>(b"cuDevicePrimaryCtxRelease_v2\0")
                .or_else(|_| lib.get::<FnCuDevicePrimaryCtxRelease>(b"cuDevicePrimaryCtxRelease\0"))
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

            let mut dev: CUdevice = 0;
            check_cu("cuDeviceGet", cu_device_get(&mut dev, 0))?;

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

            let mut context: CUcontext = std::ptr::null_mut();
            check_cu(
                "cuDevicePrimaryCtxRetain",
                cu_primary_ctx_retain(&mut context, dev),
            )?;
            check_cu("cuCtxSetCurrent", cu_ctx_set_current(context))?;

            Ok(Self {
                device: dev,
                context,
                major,
                minor,
                arch_tag,
                device_name,
                cu_ctx_set_current,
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

    #[inline]
    fn ensure_context(&self) -> Result<(), CudaDriverError> {
        check_cu("cuCtxSetCurrent", unsafe {
            (self.cu_ctx_set_current)(self.context)
        })
    }

    pub fn alloc_bytes(&self, byte_size: usize) -> Result<CUdeviceptr, CudaDriverError> {
        self.ensure_context()?;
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
        self.ensure_context()?;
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
        self.ensure_context()?;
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
        let dl = self.download_from(dptr, host_slice);
        let res = unsafe { (self.cu_mem_free)(dptr) };
        dl?;
        check_cu("cuMemFree_v2", res)
    }

    pub fn free_device_ptr(&self, dptr: CUdeviceptr) {
        if dptr != 0 {
            let _ = self.ensure_context();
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
        self.ensure_context()?;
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
