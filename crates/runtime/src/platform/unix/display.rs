//! Linux never changes desktop modes. HDR has no per-monitor query through the window system
//! here: the kernel's display connectors tell it (`drm_hdr`), as the compositor (KWin,
//! gamescope) drives the screen, and the window's surface whether an HDR10 swapchain can be
//! made (`display::surface_hdr10`).
use super::Mode;
pub fn set_mode(_device: &str, _mode: Mode) -> bool { false }
pub fn restore() {}
pub fn restore_on_exit() {}
pub fn hdr_now(_device: &str) -> Option<f32> { None }

/// Whether the compositor drives a screen in HDR: a connector of a DRM card whose
/// HDR_OUTPUT_METADATA blob names the ST 2084 (PQ) transfer function, as KWin with HDR on and
/// gamescope with HDR on (SteamOS Gaming Mode) set it; with HDR off the blob is 0. Read-only
/// queries of /dev/dri/card*, which the seat's user may open (no DRM master). None: no card
/// could be read (then nothing says the OS shows HDR).
#[cfg(target_os = "linux")]
pub fn drm_hdr() -> Option<bool> {
    let mut read_any = false;
    let dir = std::fs::read_dir("/dev/dri").ok()?;
    for e in dir.flatten() {
        let name = e.file_name();
        if !name.to_string_lossy().starts_with("card") {
            continue;
        }
        match drm::card_hdr(&e.path()) {
            Some(true) => return Some(true),
            Some(false) => read_any = true,
            None => {}
        }
    }
    read_any.then_some(false)
}

#[cfg(not(target_os = "linux"))]
pub fn drm_hdr() -> Option<bool> {
    None
}

/// The kernel's mode-setting queries (`drm_mode.h`) that `drm_hdr` needs, without libdrm.
#[cfg(target_os = "linux")]
mod drm {
    use std::os::fd::AsRawFd;

    const fn iowr(nr: u64, size: usize) -> u64 {
        (3 << 30) | ((size as u64) << 16) | (0x64 << 8) | nr
    }

    #[repr(C)]
    #[derive(Default)]
    struct CardRes {
        fb_id_ptr: u64,
        crtc_id_ptr: u64,
        connector_id_ptr: u64,
        encoder_id_ptr: u64,
        count_fbs: u32,
        count_crtcs: u32,
        count_connectors: u32,
        count_encoders: u32,
        min_width: u32,
        max_width: u32,
        min_height: u32,
        max_height: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ObjGetProperties {
        props_ptr: u64,
        prop_values_ptr: u64,
        count_props: u32,
        obj_id: u32,
        obj_type: u32,
        pad: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct GetProperty {
        values_ptr: u64,
        enum_blob_ptr: u64,
        prop_id: u32,
        flags: u32,
        name: [u8; 32],
        count_values: u32,
        count_enum_blobs: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct GetBlob {
        blob_id: u32,
        length: u32,
        data: u64,
    }

    const GETRESOURCES: u64 = iowr(0xA0, size_of::<CardRes>());
    const GETPROPERTY: u64 = iowr(0xAA, size_of::<GetProperty>());
    const GETPROPBLOB: u64 = iowr(0xAC, size_of::<GetBlob>());
    const OBJ_GETPROPERTIES: u64 = iowr(0xB9, size_of::<ObjGetProperties>());
    const OBJECT_CONNECTOR: u32 = 0xc0c0_c0c0;
    /// `hdr_output_metadata`: a u32 type, then the infoframe, whose first byte is the EOTF.
    const EOTF_AT: usize = 4;
    const EOTF_ST2084: u8 = 2;

    fn ioctl<T>(fd: i32, req: u64, arg: &mut T) -> bool {
        unsafe { libc::ioctl(fd, req as _, ::platform::guestspace::host(arg as u64) as *mut T) == 0 }
    }

    /// Whether a connector of the card at `path` carries PQ HDR metadata (None: unreadable).
    pub(super) fn card_hdr(path: &std::path::Path) -> Option<bool> {
        let f = std::fs::OpenOptions::new().read(true).write(true).open(path).ok()?;
        let fd = f.as_raw_fd();
        let mut res = CardRes::default();
        if !ioctl(fd, GETRESOURCES, &mut res) {
            return None;
        }
        let mut conns = vec![0u32; res.count_connectors as usize];
        let n = conns.len() as u32;
        res = CardRes { connector_id_ptr: conns.as_mut_ptr() as u64, count_connectors: n, ..Default::default() };
        if !ioctl(fd, GETRESOURCES, &mut res) {
            return None;
        }
        conns.truncate(res.count_connectors.min(n) as usize);
        for c in conns {
            let mut q = ObjGetProperties { obj_id: c, obj_type: OBJECT_CONNECTOR, ..Default::default() };
            if !ioctl(fd, OBJ_GETPROPERTIES, &mut q) || q.count_props == 0 {
                continue;
            }
            let (mut ids, mut vals) = (vec![0u32; q.count_props as usize], vec![0u64; q.count_props as usize]);
            let m = ids.len() as u32;
            q = ObjGetProperties { props_ptr: ids.as_mut_ptr() as u64, prop_values_ptr: vals.as_mut_ptr() as u64, count_props: m, obj_id: c, obj_type: OBJECT_CONNECTOR, pad: 0 };
            if !ioctl(fd, OBJ_GETPROPERTIES, &mut q) {
                continue;
            }
            for (&id, &v) in ids.iter().zip(&vals).take(q.count_props.min(m) as usize) {
                if v == 0 {
                    continue;
                }
                let mut p = GetProperty { prop_id: id, ..Default::default() };
                if !ioctl(fd, GETPROPERTY, &mut p) || !p.name.starts_with(b"HDR_OUTPUT_METADATA\0") {
                    continue;
                }
                let mut b = GetBlob { blob_id: v as u32, ..Default::default() };
                if !ioctl(fd, GETPROPBLOB, &mut b) || (b.length as usize) <= EOTF_AT {
                    continue;
                }
                let mut data = vec![0u8; b.length as usize];
                b.data = data.as_mut_ptr() as u64;
                if ioctl(fd, GETPROPBLOB, &mut b) && data[EOTF_AT] == EOTF_ST2084 {
                    return Some(true);
                }
            }
        }
        Some(false)
    }
}
