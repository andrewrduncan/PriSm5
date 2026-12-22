//! An AMD render node and its GPU VM. The standalone backend owns its DRM client.

use crate::drm::{self, Dev, Drm};
use std::{ffi::c_void, fs::OpenOptions, os::fd::AsRawFd};

/// Host graphics levels the native backend knows. Only `admitted()` ones run guest code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GfxLevel {
    Gfx10_1,
    Gfx10_3,
    Gfx11,
    Gfx11_5,
    Gfx12,
}

impl GfxLevel {
    /// From the kernel's family id and external revision (as Mesa's ac_gpu_info does).
    pub fn from_family(family: u32, external_rev: u32) -> Option<GfxLevel> {
        Some(match family {
            143 if external_rev >= 0x28 => GfxLevel::Gfx10_3, // AMDGPU_FAMILY_NV: Sienna Cichlid on
            143 => GfxLevel::Gfx10_1,
            144 | 146 | 149 | 151 => GfxLevel::Gfx10_3, // VGH, YC, GC_10_3_6, GC_10_3_7
            145 | 148 => GfxLevel::Gfx11,                // GC_11_0_0, GC_11_0_1
            150 => GfxLevel::Gfx11_5,                    // GC_11_5_0 (Strix, Strix Halo: gfx1150/1151)
            152 => GfxLevel::Gfx12,                      // GC_12_0_0 (RX 9000: gfx1200/1201)
            _ => return None,
        })
    }

    /// Proved on hardware by E1-E3 (gfx1151 on the EVO, gfx1201 on the rig). gfx10.3 lifts
    /// offline but has not run; gfx10.1 has no ray tracing and is not a target.
    pub fn admitted(self) -> bool {
        matches!(self, GfxLevel::Gfx11 | GfxLevel::Gfx11_5 | GfxLevel::Gfx12)
    }

    pub fn is_gfx12(self) -> bool {
        self == GfxLevel::Gfx12
    }
}

/// An APU whose VRAM carve-out holds at least this much: GPU-only memory goes there, out of the
/// system memory the guest and the host share (MAIN 09:01Z: the evo's 96 GB carve-out).
pub const APU_VRAM_MIN: u64 = 8 << 30;

/// Whether an APU's carve-out takes GPU-only memory (`DS_NATIVE_APU_VRAM=0`: never).
pub fn apu_vram_for(dedicated: bool, cpu_visible: u64, setting: Option<&str>) -> bool {
    !dedicated && cpu_visible >= APU_VRAM_MIN && setting != Some("0")
}

impl Info {
    /// An APU with a large carve-out (`apu_vram_for`).
    pub fn apu_vram(&self) -> bool {
        static SETTING: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        apu_vram_for(self.has_dedicated_vram, self.vram_cpu_visible, SETTING.get_or_init(|| std::env::var("DS_NATIVE_APU_VRAM").ok()).as_deref())
    }

    /// GPU-read data belongs in VRAM: a discrete card, or an APU with a large carve-out.
    pub fn prefers_vram(&self) -> bool {
        self.has_dedicated_vram || self.apu_vram()
    }
}

#[test]
fn a_large_apu_carve_out_takes_gpu_memory_and_a_small_one_does_not() {
    assert!(apu_vram_for(false, 96 << 30, None), "the evo: 96 GB carve-out");
    assert!(!apu_vram_for(false, 512 << 20, None), "a 512 MiB carve-out stays in GTT");
    assert!(!apu_vram_for(false, 96 << 30, Some("0")), "switched off");
    assert!(!apu_vram_for(true, 16 << 30, None), "a discrete card is not an APU (its own rules)");
}

/// What the device is.
#[derive(Clone, Debug)]
pub struct Info {
    pub device_id: u32,
    pub family: u32,
    pub external_rev: u32,
    pub gfx: Option<GfxLevel>,
    /// Kernel AMDGPU_IDS_FLAGS_FUSION clear: dedicated VRAM rather than APU UMA.
    pub has_dedicated_vram: bool,
    /// CPU-visible VRAM bytes (AMDGPU_INFO_VRAM_GTT; an APU's carve-out is all of it).
    pub vram_cpu_visible: u64,
    pub compute_rings: u32,
    pub gfx_rings: u32,
    /// drm_amdgpu_info_device.num_shader_engines (Mesa's max_se): per-SE rings scale with it.
    pub num_se: u32,
    pub ib_start_alignment: u32,
    pub ib_size_alignment: u32,
    /// The DRM client id shared with RADV, when the kernel reports it.
    pub client: Option<u64>,
    /// GB_ADDR_CONFIG (the host's pipe and packer counts, its own swizzle equations), when the
    /// kernel lets it be read (libdrm reads it the same way for Mesa).
    pub gb_addr_config: Option<u32>,
}

pub struct Device {
    pub drm: Drm,
    pub dev: Dev,
    pub info: Info,
    fault0: Option<drm::GpuvmFault>,
}

// SAFETY: libdrm_amdgpu's device handle is thread-safe (it locks internally, as RADV relies on).
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

/// The DRM client id of an open DRM fd (/proc/self/fdinfo, kernel 5.19+).
fn drm_client(fd: i32) -> Option<u64> {
    let info = std::fs::read_to_string(format!("/proc/self/fdinfo/{fd}")).ok()?;
    info.lines().find_map(|l| l.strip_prefix("drm-client-id:").and_then(|v| v.trim().parse().ok()))
}

/// Client ids of this process's open fds on `node`.
fn clients_on(node: &str) -> Vec<u64> {
    let Ok(fds) = std::fs::read_dir("/proc/self/fd") else { return Vec::new() };
    fds.flatten()
        .filter_map(|e| {
            if std::fs::read_link(e.path()).ok()?.as_os_str() != std::ffi::OsStr::new(node) {
                return None;
            }
            drm_client(e.file_name().to_str()?.parse().ok()?)
        })
        .collect()
}

impl Device {
    /// Opens the render node of the Vulkan device RADV already created and initialises
    /// libdrm_amdgpu on it. Refuses unless libdrm deduplicated to RADV's device: the DRM client
    /// id of libdrm's fd must be one RADV's fds have.
    pub fn open(render_minor: i64) -> Result<Device, String> {
        let drm = Drm::load()?;
        if !drm.was_loaded {
            return Err("libdrm_amdgpu was not loaded before the native backend: RADV must create its device first (a second library instance would make a second GPU VM)".into());
        }
        let node = format!("/dev/dri/renderD{render_minor}");
        let before = clients_on(&node);
        if before.is_empty() {
            return Err(format!("no open fd on {node}: the Vulkan device is not on this render node"));
        }
        Self::open_client(drm, &node, |_, client| {
            if client.is_some_and(|c| before.contains(&c)) {
                return Ok(());
            }
            Err(match client {
                Some(c) => format!("libdrm's device (DRM client {c}) is not RADV's ({before:?}): the GPU VM would not be shared"),
                None => "the kernel reports no DRM client ids (fdinfo): the shared GPU VM cannot be verified".into(),
            })
        })
    }

    /// Opens the standalone GPU VM. Start this before creating any presenter
    /// on the same node, as libdrm can deduplicate devices opened in-process.
    pub fn open_owned(render_minor: i64) -> Result<Device, String> {
        let node = format!("/dev/dri/renderD{render_minor}");
        Self::open_client(Drm::load()?, &node, |opened, client| match (opened, client) {
            (Some(opened), Some(client)) if opened == client => Ok(()),
            (Some(opened), Some(client)) => Err(format!("libdrm reused DRM client {client} instead of the native client {opened}")),
            _ => Err("the kernel reports no DRM client ids (fdinfo): the native GPU VM cannot be verified".into()),
        })
    }

    fn open_client(
        drm: Drm,
        node: &str,
        check: impl FnOnce(Option<u64>, Option<u64>) -> Result<(), String>,
    ) -> Result<Device, String> {
        let file = OpenOptions::new().read(true).write(true).open(node)
            .map_err(|error| format!("open {node}: {error}"))?;
        let fd = file.as_raw_fd();
        let (mut maj, mut min, mut dev) = (0u32, 0u32, std::ptr::null_mut());
        // SAFETY: the file and out pointers are live through initialization.
        let r = unsafe { (drm.f.amdgpu_device_initialize)(fd, &mut maj, &mut min, &mut dev) };
        if r != 0 {
            return Err(format!("amdgpu_device_initialize: {}", drm::errno_text(r)));
        }
        // SAFETY: successful initialization produced a valid device handle.
        let devfd = unsafe { (drm.f.amdgpu_device_get_fd)(dev) };
        let client = drm_client(devfd);
        // libdrm duplicates the fd for a new device and retains its existing fd
        // when reusing one. DRM client identity is the VM identity in both cases.
        let info = match check(drm_client(fd), client).and_then(|()| query(&drm, dev, client)) {
            Ok(info) => info,
            Err(error) => {
                // SAFETY: release the reference from successful initialization.
                unsafe { (drm.f.amdgpu_device_deinitialize)(dev) };
                return Err(error);
            }
        };
        let mut d = Device { drm, dev, info, fault0: None };
        d.fault0 = d.fault();
        Ok(d)
    }

    /// The VM's last recorded GPU page fault (kernel 6.9+), None if unsupported.
    pub fn fault(&self) -> Option<drm::GpuvmFault> {
        let mut f = drm::GpuvmFault::default();
        // SAFETY: the buffer is the struct the query fills.
        let r = unsafe {
            (self.drm.f.amdgpu_query_info)(self.dev, drm::INFO_GPUVM_FAULT, std::mem::size_of::<drm::GpuvmFault>() as u32, (&mut f as *mut drm::GpuvmFault).cast())
        };
        (r == 0).then_some(f)
    }

    /// A fault recorded since the device was opened (or since `fault_seen`).
    pub fn new_fault(&self) -> Option<drm::GpuvmFault> {
        self.fault().filter(|f| Some(*f) != self.fault0 && f.addr != 0)
    }

    pub fn fault_seen(&mut self) {
        self.fault0 = self.fault();
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: releases the reference acquired during initialization.
        unsafe { (self.drm.f.amdgpu_device_deinitialize)(self.dev) };
    }
}

fn query(drm: &Drm, dev: Dev, client: Option<u64>) -> Result<Info, String> {
    // struct drm_amdgpu_info_device: device_id, chip_rev, external_rev, pci_rev, family, ...
    let mut buf = [0u32; 128];
    // SAFETY: the buffer is larger than the struct; the kernel copies at most the size given.
    let r = unsafe { (drm.f.amdgpu_query_info)(dev, drm::INFO_DEV_INFO, std::mem::size_of_val(&buf) as u32, buf.as_mut_ptr() as *mut c_void) };
    if r != 0 {
        return Err(format!("AMDGPU_INFO_DEV_INFO: {}", drm::errno_text(r)));
    }
    let ip = |ty: u32| {
        let mut i = drm::HwIpInfo::default();
        // SAFETY: valid out pointer.
        let r = unsafe { (drm.f.amdgpu_query_hw_ip_info)(dev, ty, 0, &mut i) };
        if r == 0 { i } else { drm::HwIpInfo::default() }
    };
    let (comp, gfx) = (ip(drm::HW_IP_COMPUTE), ip(drm::HW_IP_GFX));
    let mut gb_addr_config = 0u32;
    // SAFETY: one register into a valid out pointer (mmGB_ADDR_CONFIG, every SE/SH instance).
    let gb = unsafe { (drm.f.amdgpu_read_mm_registers)(dev, 0x263e, 1, 0xffff_ffff, 0, &mut gb_addr_config) };
    Ok(Info {
        device_id: buf[0],
        external_rev: buf[2],
        family: buf[4],
        gfx: GfxLevel::from_family(buf[4], buf[2]),
        // drm_amdgpu_info_device.ids_flags is a u64 at byte 136.
        // AMDGPU_IDS_FLAGS_FUSION is bit 0 (Mesa uses the same test).
        has_dedicated_vram: buf[34] & 1 == 0,
        vram_cpu_visible: {
            let mut v = [0u64; 3];
            // SAFETY: the buffer is the struct the query fills.
            let r = unsafe { (drm.f.amdgpu_query_info)(dev, drm::INFO_VRAM_GTT, std::mem::size_of_val(&v) as u32, v.as_mut_ptr() as *mut c_void) };
            if r == 0 { v[1] } else { 0 }
        },
        compute_rings: comp.available_rings.count_ones(),
        gfx_rings: gfx.available_rings.count_ones(),
        num_se: buf[5].max(1),
        ib_start_alignment: comp.ib_start_alignment.max(gfx.ib_start_alignment).max(256),
        ib_size_alignment: comp.ib_size_alignment.max(gfx.ib_size_alignment).max(4),
        client,
        gb_addr_config: (gb == 0).then_some(gb_addr_config),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn families() {
        assert_eq!(GfxLevel::from_family(150, 0), Some(GfxLevel::Gfx11_5));
        assert_eq!(GfxLevel::from_family(152, 0), Some(GfxLevel::Gfx12));
        assert_eq!(GfxLevel::from_family(143, 0x28), Some(GfxLevel::Gfx10_3));
        assert_eq!(GfxLevel::from_family(143, 0x01), Some(GfxLevel::Gfx10_1));
        assert!(!GfxLevel::Gfx10_1.admitted() && !GfxLevel::Gfx10_3.admitted());
        assert!(GfxLevel::Gfx11_5.admitted() && GfxLevel::Gfx12.admitted());
        assert_eq!(GfxLevel::from_family(141, 0), None);
    }
}
