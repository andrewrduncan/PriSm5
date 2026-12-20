//! libdrm_amdgpu through dlopen, so the process uses the same library instance (and therefore the
//! same deduplicated amdgpu_device and VM) as RADV.
#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_int, c_void, CStr};

pub type Dev = *mut c_void;
pub type Bo = *mut c_void;
pub type VaHandle = *mut c_void;
pub type Ctx = *mut c_void;

#[repr(C)]
pub struct BoAllocRequest {
    pub alloc_size: u64,
    pub phys_alignment: u64,
    pub preferred_heap: u32,
    pub flags: u64,
}

#[repr(C)]
pub struct BoImportResult {
    pub buf_handle: Bo,
    pub alloc_size: u64,
}

#[repr(C)]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuvmFault {
    pub addr: u64,
    pub status: u32,
    pub vmhub: u32,
}

pub const DOMAIN_GTT: u32 = 0x2;
pub const DOMAIN_VRAM: u32 = 0x4;
pub const CREATE_CPU_ACCESS_REQUIRED: u64 = 1 << 0;
pub const CREATE_NO_CPU_ACCESS: u64 = 1 << 1;
pub const CREATE_CPU_GTT_USWC: u64 = 1 << 2;
pub const CREATE_VM_ALWAYS_VALID: u64 = 1 << 6;
pub const VA_OP_MAP: u32 = 1;
pub const VA_OP_UNMAP: u32 = 2;
pub const VA_OP_CLEAR: u32 = 3;
pub const VA_OP_REPLACE: u32 = 4;
pub const PAGE_READABLE: u64 = 1 << 1;
pub const PAGE_WRITEABLE: u64 = 1 << 2;
pub const PAGE_EXECUTABLE: u64 = 1 << 3;
pub const PAGE_PRT: u64 = 1 << 4;
pub const INFO_GPUVM_FAULT: u32 = 0x23;
pub const HANDLE_DMA_BUF_FD: u32 = 2;
pub const HANDLE_KMS: u32 = 1;

macro_rules! syms {
    ($($name:ident : fn($($arg:ty),*) -> $ret:ty;)*) => {
        pub struct Drm { $(pub $name: unsafe extern "C" fn($($arg),*) -> $ret,)* }
        impl Drm {
            pub fn load() -> Result<Drm, String> {
                unsafe {
                    let lib = libc::dlopen(c"libdrm_amdgpu.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL);
                    if lib.is_null() { return Err(dlerr()); }
                    Ok(Drm { $($name: {
                        let n = concat!(stringify!($name), "\0");
                        let p = libc::dlsym(lib, n.as_ptr() as *const c_char);
                        if p.is_null() { return Err(format!("dlsym {}", stringify!($name))); }
                        std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> $ret>(p)
                    },)* })
                }
            }
        }
    };
}

fn dlerr() -> String {
    unsafe {
        let e = libc::dlerror();
        if e.is_null() { "dlopen failed".into() } else { CStr::from_ptr(e).to_string_lossy().into_owned() }
    }
}

syms! {
    amdgpu_device_initialize: fn(c_int, *mut u32, *mut u32, *mut Dev) -> c_int;
    amdgpu_device_deinitialize: fn(Dev) -> c_int;
    amdgpu_device_get_fd: fn(Dev) -> c_int;
    amdgpu_bo_alloc: fn(Dev, *mut BoAllocRequest, *mut Bo) -> c_int;
    amdgpu_bo_free: fn(Bo) -> c_int;
    amdgpu_bo_cpu_map: fn(Bo, *mut *mut c_void) -> c_int;
    amdgpu_bo_cpu_unmap: fn(Bo) -> c_int;
    amdgpu_bo_va_op_raw: fn(Dev, Bo, u64, u64, u64, u64, u32) -> c_int;
    amdgpu_va_range_alloc: fn(Dev, u32, u64, u64, u64, *mut u64, *mut VaHandle, u64) -> c_int;
    amdgpu_va_range_free: fn(VaHandle) -> c_int;
    amdgpu_bo_import: fn(Dev, u32, u32, *mut BoImportResult) -> c_int;
    amdgpu_bo_export: fn(Bo, u32, *mut u32) -> c_int;
    amdgpu_query_info: fn(Dev, u32, u32, *mut c_void) -> c_int;
    amdgpu_cs_ctx_create2: fn(Dev, u32, *mut Ctx) -> c_int;
    amdgpu_cs_ctx_free: fn(Ctx) -> c_int;
    amdgpu_cs_submit_raw2: fn(Dev, Ctx, u32, c_int, *mut c_void, *mut u64) -> c_int;
    amdgpu_cs_query_fence_status: fn(*mut c_void, u64, u64, *mut u32) -> c_int;
    amdgpu_bo_list_create_raw: fn(Dev, u32, *mut c_void, *mut u32) -> c_int;
    amdgpu_bo_list_destroy_raw: fn(Dev, u32) -> c_int;
}

/// The VM's last recorded GPU page fault (kernel 6.9+), `None` if the query is unsupported.
pub fn last_fault(drm: &Drm, dev: Dev) -> Option<GpuvmFault> {
    let mut f = GpuvmFault::default();
    let r = unsafe {
        (drm.amdgpu_query_info)(dev, INFO_GPUVM_FAULT, std::mem::size_of::<GpuvmFault>() as u32, &mut f as *mut _ as *mut c_void)
    };
    if r == 0 { Some(f) } else { None }
}
