//! The ACO bridge (`libprism_aco.so`, drivers/aco-bridge): loaded with dlopen, gated on its ABI
//! version and a self-lift for the host gfx level (DESIGN.md §4.1). Without a usable bridge the
//! native backend refuses to start (`DS_BACKEND=native`) or `auto` picks Vulkan.

pub use super::{AttributeRing, Lifted};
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

#[repr(C)]
struct GraphicsIn {
    base: In,
    stage: u32,
    ngg_user_sgprs: u32,
}

#[repr(C)]
struct GraphicsOut {
    base: Out,
    attr_ring_user_sgpr: u32,
    host_user_sgprs: u32,
    param_exports: u32,
}

type AbiFn = unsafe extern "C" fn() -> u32;
type IdFn = unsafe extern "C" fn() -> *const c_char;
type LiftFn = unsafe extern "C" fn(*const In, *mut Out) -> i32;
type GraphicsLiftFn = unsafe extern "C" fn(*const GraphicsIn, *mut GraphicsOut) -> i32;
type FreeFn = unsafe extern "C" fn(*mut Out);

pub struct Bridge {
    lift: LiftFn,
    lift_graphics: Option<GraphicsLiftFn>,
    free: FreeFn,
    /// Source build id and SHA-256 of the bridge binary, shared by the
    /// program store and runtime refusal cache.
    pub build_id: String,
    pub path: String,
}

/// The two hardware graphics stages supported by the post-RA lift.
#[derive(Clone, Copy, Debug)]
pub enum GraphicsStage {
    Pixel,
    Primitive { guest_user_sgprs: u8 },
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

fn bridge_identity(source_id: &str, binary: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{source_id}+sha256:{:x}", Sha256::digest(binary))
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
            // Resolve the actual loaded path even when DS_NATIVE_ACO is a
            // bare soname. The bridge build id alone omits compiler options
            // and library changes. Hash once at load, never per shader.
            let mut info = std::mem::MaybeUninit::<libc::Dl_info>::uninit();
            if libc::dladdr(id as *const libc::c_void, info.as_mut_ptr()) == 0 {
                return Err(format!("ACO bridge {path}: cannot locate loaded library"));
            }
            let filename = info.assume_init().dli_fname;
            if filename.is_null() {
                return Err(format!("ACO bridge {path}: missing library filename"));
            }
            use std::os::unix::ffi::OsStrExt;
            let resolved = std::ffi::OsStr::from_bytes(CStr::from_ptr(filename).to_bytes());
            let binary = std::fs::read(resolved).map_err(|e| format!("ACO bridge {resolved:?}: {e}"))?;
            let build_id = bridge_identity(&CStr::from_ptr(id()).to_string_lossy(), &binary);
            Ok(Bridge {
                lift: std::mem::transmute::<*mut c_void, LiftFn>(sym(c"prism_aco_lift")?),
                lift_graphics: sym(c"prism_aco_lift_graphics_v1").ok().map(|p|
                    std::mem::transmute::<*mut c_void, GraphicsLiftFn>(p)),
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
        self.finish_lift(rc, &mut out)
    }

    /// Lift a graphics listing. Older bridges continue to support compute and
    /// report a refusal here until rebuilt with the graphics extension.
    pub fn lift_graphics(&self, gfx: GfxLevel, wave: u8, stage: GraphicsStage, listing: &str, flags: u32) -> Result<Lifted, String> {
        if !matches!(wave, 32 | 64) || flags & COMPUTE_ABI != 0 {
            return Err("unsupported graphics wave or lift flags".into());
        }
        let lift = self.lift_graphics.ok_or("ACO bridge has no graphics extension")?;
        let (stage, user) = match stage {
            GraphicsStage::Pixel => (1, 0),
            GraphicsStage::Primitive { guest_user_sgprs } => (2, u32::from(guest_user_sgprs)),
        };
        if user > 32 {
            return Err("NGG user SGPR count exceeds hardware allocation".into());
        }
        let inp = GraphicsIn {
            base: In { abi: ABI, gfx: gfx_number(gfx), wave_size: u32::from(wave), flags,
                compute_rsrc2: 0, reserved: 0, listing: listing.as_ptr().cast(), listing_len: listing.len() },
            stage, ngg_user_sgprs: user,
        };
        let mut out = GraphicsOut {
            base: Out { code: std::ptr::null_mut(), code_dwords: 0, vgprs: 0, reserved: 0, log: std::ptr::null_mut() },
            attr_ring_user_sgpr: u32::MAX, host_user_sgprs: 0, param_exports: 0,
        };
        // SAFETY: the versioned symbol takes the matching C representation;
        // the embedded output is released by the same compute free function.
        let rc = unsafe { lift(&inp, &mut out) };
        let mut program = self.finish_lift(rc, &mut out.base)?;
        if out.attr_ring_user_sgpr == u32::MAX {
            if out.host_user_sgprs != 0 || out.param_exports != 0 {
                return Err("inconsistent graphics attribute-ring metadata".into());
            }
        } else {
            let slot = user.next_multiple_of(4);
            if stage != 2 || out.attr_ring_user_sgpr != slot || slot + 4 > 32 ||
                out.host_user_sgprs != slot + 4 || !(1..=32).contains(&out.param_exports) {
                return Err("inconsistent graphics attribute-ring metadata".into());
            }
            program.attribute_ring = Some(AttributeRing {
                user_sgpr: slot, host_user_sgprs: out.host_user_sgprs, param_exports: out.param_exports,
            });
        }
        Ok(program)
    }

    fn finish_lift(&self, rc: i32, out: &mut Out) -> Result<Lifted, String> {
        let log = if out.log.is_null() { String::new() } else { unsafe { CStr::from_ptr(out.log) }.to_string_lossy().into_owned() };
        let code = if rc == 0 && !out.code.is_null() { unsafe { std::slice::from_raw_parts(out.code, out.code_dwords) }.to_vec() } else { Vec::new() };
        let vgprs = out.vgprs;
        unsafe { (self.free)(out) };
        if rc != 0 {
            return Err(format!("lift refused ({rc}): {}", log.trim()));
        }
        Ok(Lifted { code, vgprs, log, attribute_ring: None })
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
    fn bridge_cache_identity_includes_binary_and_source() {
        let id = bridge_identity("mesa", b"abc");
        assert_eq!(id, "mesa+sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_ne!(id, bridge_identity("mesa", b"abd"));
        assert_ne!(id, bridge_identity("other", b"abc"));
    }

    #[test]
    fn missing_bridge_is_refused() {
        let e = Bridge::load("/nonexistent/libprism_aco.so").err().unwrap();
        assert!(e.contains("ACO bridge"), "{e}");
    }

    #[test]
    fn graphics_bridge_metadata_when_present() {
        let Ok(path) = std::env::var("DS_NATIVE_ACO") else { return };
        let bridge = Bridge::load(&path).unwrap();
        let pixel = "v_mov_b32_e32 v0, 0\nexp mrt0 v0, v0, v0, v0 done\ns_endpgm\n";
        if bridge.lift_graphics.is_none() {
            assert!(bridge.lift_graphics(GfxLevel::Gfx11_5, 64, GraphicsStage::Pixel, pixel, 0).is_err());
            return;
        }
        let ps = bridge.lift_graphics(GfxLevel::Gfx11_5, 64, GraphicsStage::Pixel, pixel, 0).unwrap();
        assert!(!ps.code.is_empty());
        assert_eq!(ps.attribute_ring, None);
        let primitive = "exp prim v0, off, off, off done\nexp pos0 v1, v2, v3, v4 done\nexp param0 v5, v6, v7, v8\ns_endpgm\n";
        let ngg = bridge.lift_graphics(GfxLevel::Gfx11_5, 64, GraphicsStage::Primitive { guest_user_sgprs: 3 }, primitive, 0).unwrap();
        assert!(!ngg.code.is_empty());
        assert_eq!(ngg.attribute_ring, Some(AttributeRing { user_sgpr: 4, host_user_sgprs: 8, param_exports: 1 }));
        assert!(bridge.lift_graphics(GfxLevel::Gfx11_5, 32, GraphicsStage::Primitive { guest_user_sgprs: 33 }, primitive, 0).is_err());
    }

    #[test]
    fn packed_bridge_default_high_selectors_when_present() {
        let Ok(path) = std::env::var("DS_NATIVE_ACO") else { return };
        let bridge = Bridge::load(&path).unwrap();
        let listing = "v_pk_add_f16 v0, v1, v2\nv_pk_add_f16 v3, v1, v2 op_sel_hi:[0,1]\nv_fma_mix_f32 v4, v1, v2, v3\nv_dot2_f32_f16 v5, v1, v2, v3\ns_endpgm\n";
        for gfx in [GfxLevel::Gfx11_5, GfxLevel::Gfx12] {
            let lifted = bridge.lift_wave(gfx, 64, listing, None, 0).unwrap();
            let select = |opcode: u32, destination: u32| {
                let words = lifted.code.windows(2).find(|w| w[0] & 0xffff00ff == opcode | destination).unwrap();
                ((words[0] >> 14) & 1) << 2 | ((words[1] >> 27) & 3)
            };
            assert_eq!(select(0xcc0f0000, 0) & 3, 3);
            assert_eq!(select(0xcc0f0000, 3) & 3, 2);
            assert_eq!(select(0xcc200000, 4), 0);
            assert_eq!(select(0xcc130000, 5), 7);
        }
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
