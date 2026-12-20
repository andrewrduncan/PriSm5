//! The ACO bridge (`libprism_aco.so`, drivers/aco-bridge): loaded with dlopen, gated on its ABI
//! version and a self-lift for the host gfx level (DESIGN.md §4.1). Without a usable bridge the
//! native backend refuses to start (`DS_BACKEND=native`) or `auto` picks Vulkan.

use crate::device::GfxLevel;
use std::ffi::{c_char, c_void, CStr};
use std::sync::OnceLock;

/// Must equal `PRISM_ACO_ABI` in drivers/aco-bridge/prism_aco.h.
pub const ABI: u32 = 1;

pub const COMPUTE_ABI: u32 = 1 << 0;
pub const KEEP_WAITS: u32 = 1 << 1;
pub const NO_DELAY_ALU: u32 = 1 << 2;

#[repr(C)]
struct In {
    abi: u32,
    gfx: u32,
    wave_size: u32,
    flags: u32,
    compute_rsrc2: u32,
    reserved: u32,
    listing: *const c_char,
    listing_len: usize,
}

#[repr(C)]
struct Out {
    code: *mut u32,
    code_dwords: usize,
    vgprs: u32,
    reserved: u32,
    log: *mut c_char,
}

type AbiFn = unsafe extern "C" fn() -> u32;
type IdFn = unsafe extern "C" fn() -> *const c_char;
type LiftFn = unsafe extern "C" fn(*const In, *mut Out) -> i32;
type FreeFn = unsafe extern "C" fn(*mut Out);

pub struct Bridge {
    lift: LiftFn,
    free: FreeFn,
    pub build_id: String,
    pub path: String,
}

/// One lifted program.
#[derive(Clone, Debug)]
pub struct Lifted {
    pub code: Vec<u32>,
    pub vgprs: u32,
    pub log: String,
}

/// The host gfx number the bridge takes.
pub fn gfx_number(g: GfxLevel) -> u32 {
    match g {
        GfxLevel::Gfx10_1 => 1010,
        GfxLevel::Gfx10_3 => 1030,
        GfxLevel::Gfx11 => 1100,
        GfxLevel::Gfx11_5 => 1150,
        GfxLevel::Gfx12 => 1200,
    }
}

/// Where the bridge is: `DS_NATIVE_ACO`, else the build script's default prefix.
pub fn default_path() -> String {
    std::env::var("DS_NATIVE_ACO").unwrap_or_else(|_| {
        let home = std::env::var("HOME").unwrap_or_default();
        format!("{home}/.local/share/prism5/aco-bridge/lib/libprism_aco.so")
    })
}

impl Bridge {
    /// Loads the bridge at `path` and checks its ABI.
    pub fn load(path: &str) -> Result<Bridge, String> {
        let c = std::ffi::CString::new(path).map_err(|_| "bad path")?;
        // SAFETY: dlopen/dlsym with valid strings; symbols are the bridge's C ABI.
        unsafe {
            let lib = libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if lib.is_null() {
                let e = libc::dlerror();
                return Err(format!("ACO bridge {path}: {}", if e.is_null() { "dlopen failed".into() } else { CStr::from_ptr(e).to_string_lossy() }));
            }
            let sym = |n: &CStr| {
                let p = libc::dlsym(lib, n.as_ptr());
                if p.is_null() { Err(format!("ACO bridge {path}: no symbol {}", n.to_string_lossy())) } else { Ok(p) }
            };
            let abi: AbiFn = std::mem::transmute::<*mut c_void, AbiFn>(sym(c"prism_aco_abi_version")?);
            let have = abi();
            if have != ABI {
                return Err(format!("ACO bridge {path}: ABI {have}, this build needs {ABI} (rebuild drivers/aco-bridge)"));
            }
            let id: IdFn = std::mem::transmute::<*mut c_void, IdFn>(sym(c"prism_aco_build_id")?);
            let build_id = CStr::from_ptr(id()).to_string_lossy().into_owned();
            Ok(Bridge {
                lift: std::mem::transmute::<*mut c_void, LiftFn>(sym(c"prism_aco_lift")?),
                free: std::mem::transmute::<*mut c_void, FreeFn>(sym(c"prism_aco_free")?),
                build_id,
                path: path.into(),
            })
        }
    }

    /// Lifts a re-encoded guest program (llvm-mc RDNA text) for host `gfx`.
    pub fn lift(&self, gfx: GfxLevel, listing: &str, compute_rsrc2: Option<u32>, flags: u32) -> Result<Lifted, String> {
        self.lift_wave(gfx, 64, listing, compute_rsrc2, flags)
    }

    /// Lift for the guest's actual execution mode.
    pub fn lift_wave(&self, gfx: GfxLevel, wave: u8, listing: &str, compute_rsrc2: Option<u32>, flags: u32) -> Result<Lifted, String> {
        if !matches!(wave, 32 | 64) {
            return Err(format!("unsupported wave size {wave}"));
        }
        let inp = In {
            abi: ABI,
            gfx: gfx_number(gfx),
            wave_size: u32::from(wave),
            flags: flags | if compute_rsrc2.is_some() { COMPUTE_ABI } else { 0 },
            compute_rsrc2: compute_rsrc2.unwrap_or(0),
            reserved: 0,
            listing: listing.as_ptr() as *const c_char,
            listing_len: listing.len(),
        };
        let mut out = Out { code: std::ptr::null_mut(), code_dwords: 0, vgprs: 0, reserved: 0, log: std::ptr::null_mut() };
        // SAFETY: valid in/out structs; the bridge allocates what prism_aco_free frees.
        let rc = unsafe { (self.lift)(&inp, &mut out) };
        let log = if out.log.is_null() { String::new() } else { unsafe { CStr::from_ptr(out.log) }.to_string_lossy().into_owned() };
        let code = if rc == 0 && !out.code.is_null() { unsafe { std::slice::from_raw_parts(out.code, out.code_dwords) }.to_vec() } else { Vec::new() };
        let vgprs = out.vgprs;
        unsafe { (self.free)(&mut out) };
        if rc != 0 {
            return Err(format!("lift refused ({rc}): {}", log.trim()));
        }
        Ok(Lifted { code, vgprs, log })
    }

    /// The version gate's last step: a trivial program lifts for this host.
    pub fn self_test(&self, gfx: GfxLevel) -> Result<(), String> {
        let l = self.lift(gfx, "s_mov_b32 s0, 1\ns_endpgm\n", None, 0)?;
        if l.code.is_empty() {
            return Err("self-lift produced no code".into());
        }
        Ok(())
    }
}

/// The process's bridge, loaded once (the error is kept, so a missing bridge is reported once).
pub fn bridge() -> Result<&'static Bridge, &'static str> {
    static B: OnceLock<Result<Bridge, String>> = OnceLock::new();
    B.get_or_init(|| Bridge::load(&default_path())).as_ref().map_err(|e| e.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_bridge_is_refused() {
        let e = Bridge::load("/nonexistent/libprism_aco.so").err().unwrap();
        assert!(e.contains("ACO bridge"), "{e}");
    }

    /// Runs where a bridge was built (DS_NATIVE_ACO set): lifts for every admitted level.
    #[test]
    fn bridge_lifts_when_present() {
        let Ok(path) = std::env::var("DS_NATIVE_ACO") else { return };
        let b = Bridge::load(&path).unwrap();
        for g in [GfxLevel::Gfx11, GfxLevel::Gfx11_5, GfxLevel::Gfx12] {
            b.self_test(g).unwrap();
        }
        let bad = b.lift(GfxLevel::Gfx11_5, "v_bogus_op v0, v1\n", None, 0);
        assert!(bad.is_err(), "an unknown instruction must be refused, not crash the process");
    }
}
