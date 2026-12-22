//! libdrm_amdgpu and libdrm's syncobj calls, through dlopen.
//!
//! The library must be the instance RADV loaded: libdrm_amdgpu deduplicates devices per process,
//! so `amdgpu_device_initialize` on RADV's render node returns RADV's device, with RADV's
//! drm_file and therefore RADV's GPU VM (E1; E-native-amd §2.3 item 1). A second copy of the
//! library (static, or another soname) would make a second VM. `Drm::load` therefore asks for the
//! already-loaded library first (RTLD_NOLOAD) and reports whether it had to load it.

#![allow(non_camel_case_types)]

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

/// `struct drm_amdgpu_info_hw_ip`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HwIpInfo {
    pub version_major: u32,
    pub version_minor: u32,
    pub capabilities: u64,
    pub ib_start_alignment: u32,
    pub ib_size_alignment: u32,
    pub available_rings: u32,
    pub ip_discovery_version: u32,
}

/// `struct drm_amdgpu_info_gpuvm_fault` (kernel 6.9+).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuvmFault {
    pub addr: u64,
    pub status: u32,
    pub vmhub: u32,
}

/// `struct drm_amdgpu_cs_chunk`.
#[repr(C)]
pub struct CsChunk {
    pub chunk_id: u32,
    pub length_dw: u32,
    pub chunk_data: u64,
}

/// `struct drm_amdgpu_cs_chunk_ib`.
#[repr(C)]
#[derive(Default)]
pub struct ChunkIb {
    pub _pad: u32,
    pub flags: u32,
    pub va_start: u64,
    pub ib_bytes: u32,
    pub ip_type: u32,
    pub ip_instance: u32,
    pub ring: u32,
}

/// `struct drm_amdgpu_cs_chunk_syncobj`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ChunkSyncobj {
    pub handle: u32,
    pub flags: u32,
    pub point: u64,
}

/// `struct drm_amdgpu_bo_list_entry`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BoListEntry {
    pub bo_handle: u32,
    pub bo_priority: u32,
}

pub const DOMAIN_GTT: u32 = 0x2;
pub const DOMAIN_VRAM: u32 = 0x4;
pub const CREATE_CPU_ACCESS_REQUIRED: u64 = 1 << 0;
pub const CREATE_NO_CPU_ACCESS: u64 = 1 << 1;
pub const CREATE_CPU_GTT_USWC: u64 = 1 << 2;
pub const CREATE_VM_ALWAYS_VALID: u64 = 1 << 6;
pub const CREATE_EXPLICIT_SYNC: u64 = 1 << 7;
/// Coherent across devices: the GPU maps it MTYPE_UC (no GL2 caching).
pub const CREATE_UNCACHED: u64 = 1 << 14;

pub const VA_OP_MAP: u32 = 1;
pub const VA_OP_UNMAP: u32 = 2;
pub const VA_OP_CLEAR: u32 = 3;
pub const VA_OP_REPLACE: u32 = 4;
pub const PAGE_READABLE: u64 = 1 << 1;
pub const PAGE_WRITEABLE: u64 = 1 << 2;
pub const PAGE_EXECUTABLE: u64 = 1 << 3;
pub const PAGE_PRT: u64 = 1 << 4;
/// `AMDGPU_VM_MTYPE_UC`: uncached in the GPU's caches.
pub const PAGE_MTYPE_UC: u64 = 4 << 5;

/// `amdgpu_gpu_va_range`: the general (low) range; RADV allocates only in the high one.
pub const VA_RANGE_GENERAL: u32 = 0;
pub const VA_RANGE_32_BIT: u32 = 1;
pub const VA_RANGE_HIGH: u32 = 2;

pub const INFO_DEV_INFO: u32 = 0x16;
/// struct drm_amdgpu_info_vram_gtt: vram_size, vram_cpu_accessible_size, gtt_size (u64 each).
pub const INFO_VRAM_GTT: u32 = 0x14;
pub const INFO_GPUVM_FAULT: u32 = 0x23;
pub const HW_IP_GFX: u32 = 0;
pub const HW_IP_COMPUTE: u32 = 1;
pub const HW_IP_DMA: u32 = 2;

pub const HANDLE_KMS: u32 = 1;
pub const HANDLE_DMA_BUF_FD: u32 = 2;

pub const CHUNK_ID_IB: u32 = 0x01;
pub const CHUNK_ID_SYNCOBJ_TIMELINE_WAIT: u32 = 0x08;
pub const CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL: u32 = 0x09;

/// `drmSyncobjTimelineWait` flags.
pub const SYNCOBJ_WAIT_FLAGS_WAIT_ALL: u32 = 1 << 0;
pub const SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT: u32 = 1 << 1;

/// `amdgpu_cs_query_reset_state2` flags.
pub const CTX_QUERY2_FLAGS_RESET: u64 = 1 << 0;
pub const CTX_QUERY2_FLAGS_VRAMLOST: u64 = 1 << 1;
pub const CTX_QUERY2_FLAGS_GUILTY: u64 = 1 << 2;

macro_rules! syms {
    ($lib:literal, $ty:ident { $($name:ident : fn($($arg:ty),*) -> $ret:ty;)* }) => {
        pub struct $ty { $(pub $name: unsafe extern "C" fn($($arg),*) -> $ret,)* }
        impl $ty {
            /// Resolves every symbol; `.1` is true when the library was already loaded.
            fn load() -> Result<($ty, bool), String> {
                let (lib, was_loaded) = open($lib)?;
                // SAFETY: each symbol is the C function the declaration names (libdrm's ABI).
                unsafe {
                    Ok(($ty { $($name: {
                        let p = libc::dlsym(lib, concat!(stringify!($name), "\0").as_ptr() as *const c_char);
                        if p.is_null() {
                            return Err(format!("{}: no symbol {}", $lib, stringify!($name)));
                        }
                        std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> $ret>(p)
                    },)* }, was_loaded))
                }
            }
        }
    };
}

fn dlerr() -> String {
    // SAFETY: dlerror returns null or a thread-local C string.
    unsafe {
        let e = libc::dlerror();
        if e.is_null() { "dlopen failed".into() } else { CStr::from_ptr(e).to_string_lossy().into_owned() }
    }
}

fn open(name: &str) -> Result<(*mut c_void, bool), String> {
    let c = std::ffi::CString::new(name).unwrap();
    // SAFETY: plain dlopen calls with a valid C string.
    unsafe {
        let lib = libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD);
        if !lib.is_null() {
            return Ok((lib, true));
        }
        let lib = libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL);
        if lib.is_null() {
            return Err(format!("{name}: {}", dlerr()));
        }
        Ok((lib, false))
    }
}

syms!("libdrm_amdgpu.so.1", Amdgpu {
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
    amdgpu_bo_query_info: fn(Bo, *mut BoInfo) -> c_int;
    amdgpu_bo_export: fn(Bo, u32, *mut u32) -> c_int;
    amdgpu_create_bo_from_user_mem: fn(Dev, *mut c_void, u64, *mut Bo) -> c_int;
    amdgpu_query_info: fn(Dev, u32, u32, *mut c_void) -> c_int;
    amdgpu_query_hw_ip_info: fn(Dev, u32, u32, *mut HwIpInfo) -> c_int;
    amdgpu_read_mm_registers: fn(Dev, u32, u32, u32, u32, *mut u32) -> c_int;
    amdgpu_cs_ctx_create2: fn(Dev, u32, *mut Ctx) -> c_int;
    amdgpu_cs_ctx_free: fn(Ctx) -> c_int;
    amdgpu_cs_query_reset_state2: fn(Ctx, *mut u64) -> c_int;
    amdgpu_cs_submit_raw2: fn(Dev, Ctx, u32, c_int, *mut CsChunk, *mut u64) -> c_int;
    amdgpu_bo_list_create_raw: fn(Dev, u32, *mut BoListEntry, *mut u32) -> c_int;
    amdgpu_bo_list_destroy_raw: fn(Dev, u32) -> c_int;
    amdgpu_cs_create_syncobj2: fn(Dev, u32, *mut u32) -> c_int;
    amdgpu_cs_destroy_syncobj: fn(Dev, u32) -> c_int;
    amdgpu_cs_syncobj_query: fn(Dev, *mut u32, *mut u64, u32) -> c_int;
    amdgpu_cs_syncobj_timeline_wait: fn(Dev, *mut u32, *mut u64, u32, i64, u32, *mut u32) -> c_int;
    amdgpu_cs_syncobj_timeline_signal: fn(Dev, *const u32, *const u64, u32) -> c_int;
    amdgpu_cs_export_syncobj: fn(Dev, u32, *mut c_int) -> c_int;
    amdgpu_cs_import_syncobj: fn(Dev, c_int, *mut u32) -> c_int;
});

/// libdrm's `amdgpu_bo_info` with its `amdgpu_bo_metadata`: the tiling flags and the UMD metadata
/// the exporter (RADV: `radv_image_bo_set_metadata`) stored on a shared BO.
#[repr(C)]
pub struct BoInfo {
    pub alloc_size: u64,
    pub phys_alignment: u64,
    pub preferred_heap: u32,
    pub alloc_flags: u64,
    pub metadata_flags: u64,
    pub tiling_info: u64,
    pub size_metadata: u32,
    pub umd_metadata: [u32; 64],
}

/// The loaded library and whether RADV (or anyone) had loaded it before us.
pub struct Drm {
    pub f: Amdgpu,
    pub was_loaded: bool,
}

impl Drm {
    pub fn load() -> Result<Drm, String> {
        let (f, was_loaded) = Amdgpu::load()?;
        Ok(Drm { f, was_loaded })
    }
}

/// libdrm's negative errno as text.
pub fn errno_text(r: c_int) -> String {
    format!("{} ({r})", std::io::Error::from_raw_os_error(-r))
}
