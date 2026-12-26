//! Guest memory imported as Metal buffers (macOS, MoltenVK).
//!
//! MoltenVK advertises VK_EXT_external_memory_host but its buffers accept only Metal handles
//! (`vkCreateBuffer`: "Only external memory handle type ..._MTLBUFFER_BIT_EXT and
//! ..._MTLHEAP_BIT_EXT are supported"), so a window of guest memory is wrapped in a no-copy
//! `MTLBuffer` (`newBufferWithBytesNoCopy`: the GPU uses the pages in place; on Apple silicon
//! they are the GPU's memory too) and imported through VK_EXT_external_memory_metal.
//!
//! `DS_MAC_IMPORT=host` turns the backend off (the host-pointer route, which MoltenVK refuses
//! today), for comparison once it does not.
use super::super::{Ctx, FreeTracked, track_mem};
use super::Imported;
use ash::vk;
use std::ffi::{CStr, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

pub const EXTENSION: &CStr = c"VK_EXT_external_memory_metal";

/// VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT.
const MTLBUFFER: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::from_raw(0x0001_0000);
/// VK_STRUCTURE_TYPE_IMPORT_MEMORY_METAL_HANDLE_INFO_EXT.
const IMPORT_INFO: vk::StructureType = vk::StructureType::from_raw(1_000_602_000);
/// VK_STRUCTURE_TYPE_MEMORY_METAL_HANDLE_PROPERTIES_EXT.
const HANDLE_PROPERTIES: vk::StructureType = vk::StructureType::from_raw(1_000_602_001);

#[repr(C)]
struct ImportMemoryMetalHandleInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    handle_type: vk::ExternalMemoryHandleTypeFlags,
    handle: *mut c_void,
}

#[repr(C)]
struct MemoryMetalHandleProperties {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    memory_type_bits: u32,
}

type GetMemoryMetalHandleProperties = unsafe extern "system" fn(vk::Device, vk::ExternalMemoryHandleTypeFlags, *const c_void, *mut MemoryMetalHandleProperties) -> vk::Result;

/// [imports made, failures, bytes imported].
pub static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether the backend is wanted (`DS_MAC_IMPORT`, default on).
pub fn wanted() -> bool {
    std::env::var("DS_MAC_IMPORT").ok().as_deref() != Some("host")
}

// ---- Objective-C and Metal -------------------------------------------------------------------

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> *mut c_void;
}
#[link(name = "objc")]
unsafe extern "C" {
    fn sel_registerName(name: *const std::ffi::c_char) -> *const c_void;
    fn objc_msgSend();
}

/// MTLResourceStorageModeShared | MTLResourceCPUCacheModeDefaultCache.
const STORAGE_SHARED: u64 = 0;

struct Metal {
    device: usize,
    no_copy: usize,
    release: usize,
}

fn metal() -> Option<&'static Metal> {
    static M: OnceLock<Option<Metal>> = OnceLock::new();
    M.get_or_init(|| unsafe {
        let device = MTLCreateSystemDefaultDevice();
        if device.is_null() {
            crate::warn!("metal import: no Metal device");
            return None;
        }
        Some(Metal {
            device: device as usize,
            no_copy: sel_registerName(c"newBufferWithBytesNoCopy:length:options:deallocator:".as_ptr()) as usize,
            release: sel_registerName(c"release".as_ptr()) as usize,
        })
    })
    .as_ref()
}

/// A no-copy shared-storage `MTLBuffer` over [ptr, ptr+size) (+1 retained), or null. Metal
/// needs the range page aligned.
unsafe fn no_copy_buffer(m: &Metal, ptr: u64, size: u64) -> *mut c_void {
    type NoCopy = unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void, u64, u64, *mut c_void) -> *mut c_void;
    let send: NoCopy = unsafe { std::mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    unsafe { send(::platform::guestspace::host(m.device as u64) as *mut c_void, ::platform::guestspace::host(m.no_copy as u64) as *const c_void, ::platform::guestspace::host(ptr as u64) as *mut c_void, size, STORAGE_SHARED, std::ptr::null_mut()) }
}

unsafe fn release(m: &Metal, object: *mut c_void) {
    type Release = unsafe extern "C" fn(*mut c_void, *const c_void);
    let send: Release = unsafe { std::mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    unsafe { send(object, ::platform::guestspace::host(m.release as u64) as *const c_void) }
}

// ---- the import ------------------------------------------------------------------------------

fn handle_properties(c: &Ctx) -> Option<GetMemoryMetalHandleProperties> {
    static F: OnceLock<usize> = OnceLock::new();
    let f = *F.get_or_init(|| unsafe {
        c.instance.get_device_proc_addr(c.device.handle(), c"vkGetMemoryMetalHandlePropertiesEXT".as_ptr()).map_or(0, |f| f as usize)
    });
    (f != 0).then(|| unsafe { std::mem::transmute::<usize, GetMemoryMetalHandleProperties>(f) })
}

/// Imports [ptr, ptr+size) as a Metal buffer (`usage` complete).
#[track_caller]
pub fn import(c: &Ctx, ptr: u64, size: u64, usage: vk::BufferUsageFlags) -> Imported {
    let r = import_inner(c, ptr, size, usage);
    match &r {
        Ok(_) => {
            STATS[0].fetch_add(1, Ordering::Relaxed);
            STATS[2].fetch_add(size, Ordering::Relaxed);
        }
        Err(e) => {
            if STATS[1].fetch_add(1, Ordering::Relaxed) < 8 {
                crate::warn!("metal import of {ptr:#x}+{size:#x} failed: {e}");
            }
        }
    }
    r
}

#[track_caller]
fn import_inner(c: &Ctx, ptr: u64, size: u64, usage: vk::BufferUsageFlags) -> Imported {
    let m = metal().ok_or("no Metal device")?;
    let props_fn = handle_properties(c).ok_or("vkGetMemoryMetalHandlePropertiesEXT not available")?;
    unsafe {
        let mtl = no_copy_buffer(m, ptr, size);
        if mtl.is_null() {
            return Err("newBufferWithBytesNoCopy refused the range".into());
        }
        // MoltenVK retains the buffer it imports; this reference is dropped on every path.
        let result = (|| -> Imported {
            let mut props = MemoryMetalHandleProperties { s_type: HANDLE_PROPERTIES, p_next: std::ptr::null_mut(), memory_type_bits: 0 };
            let r = props_fn(c.device.handle(), MTLBUFFER, mtl, &mut props);
            if r != vk::Result::SUCCESS {
                return Err(format!("vkGetMemoryMetalHandlePropertiesEXT: {r}"));
            }
            let mut ebi = vk::ExternalMemoryBufferCreateInfo::default().handle_types(MTLBUFFER);
            let bi = c.shared(vk::BufferCreateInfo::default().size(size).usage(usage)).push_next(&mut ebi);
            let buf = c.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer: {e}"))?;
            let req = c.device.get_buffer_memory_requirements(buf);
            let bits = req.memory_type_bits & if props.memory_type_bits != 0 { props.memory_type_bits } else { !0 };
            let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let Some(ty) = c.memory_type(bits, hv).or_else(|| c.memory_type(bits, vk::MemoryPropertyFlags::empty())) else {
                c.device.destroy_buffer(buf, None);
                return Err(format!("no memory type for a Metal import (bits {bits:#x})"));
            };
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let imp = ImportMemoryMetalHandleInfo {
                s_type: IMPORT_INFO,
                p_next: if c.device_addresses { (&mut ::platform::guestspace::host(flags as u64) as *mut vk::MemoryAllocateFlagsInfo).cast() } else { std::ptr::null() },
                handle_type: MTLBUFFER,
                handle: mtl,
            };
            let mut ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty);
            ai.p_next = (&imp as *const ImportMemoryMetalHandleInfo).cast();
            let mem = match c.device.allocate_memory(&ai, None) {
                Ok(m) => m,
                Err(e) => {
                    c.device.destroy_buffer(buf, None);
                    return Err(format!("vkAllocateMemory(Metal import {size:#x}): {e}"));
                }
            };
            track_mem(mem, Some("guest memory imports"), std::panic::Location::caller(), size, c.is_local(ty));
            if let Err(e) = c.device.bind_buffer_memory(buf, mem, 0) {
                c.device.destroy_buffer(buf, None);
                c.device.free_tracked(mem, None);
                return Err(format!("bind Metal-imported buffer: {e}"));
            }
            let va = if c.device_addresses { c.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) } else { 0 };
            Ok((buf, mem, va))
        })();
        release(m, mtl);
        result
    }
}
