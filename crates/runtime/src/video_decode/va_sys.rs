//! libva 2.x ABI subset used by the Linux AVC decoder.
//!
//! Layouts and field values follow libva 2.22 va/va.h and va/va_drm.h.
//! The H.264 bitfield words are assembled explicitly on little-endian hosts.

use libloading::Library;
use std::ffi::{CStr, c_char, c_int, c_void};

pub(super) type Display = *mut c_void;
type Status = c_int;
type Id = u32;

pub(super) const INVALID_ID: Id = u32::MAX;
pub(super) const SHORT_TERM: u32 = 8;
pub(super) const LONG_TERM: u32 = 16;
pub(super) const YUV420: u32 = 1;
pub(super) const NV12: u32 = u32::from_le_bytes(*b"NV12");
pub(super) const ENTRYPOINT_VLD: c_int = 1;
pub(super) const PROGRESSIVE: c_int = 1;
pub(super) const PICTURE_PARAMETER: c_int = 0;
pub(super) const IQ_MATRIX: c_int = 1;
pub(super) const SLICE_PARAMETER: c_int = 4;
pub(super) const SLICE_DATA: c_int = 5;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct H264Picture {
    pub surface: Id,
    pub frame_index: u32,
    pub flags: u32,
    pub top_poc: i32,
    pub bottom_poc: i32,
    pub reserved: [u32; 4],
}

impl H264Picture {
    pub const INVALID: Self = Self {
        surface: INVALID_ID,
        frame_index: 0,
        flags: 1,
        top_poc: 0,
        bottom_poc: 0,
        reserved: [0; 4],
    };
}

#[repr(C)]
pub(super) struct H264Parameters {
    pub current: H264Picture,
    pub references: [H264Picture; 16],
    pub width_in_mbs_minus1: u16,
    pub height_in_mbs_minus1: u16,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub num_ref_frames: u8,
    pub sequence_fields: u32,
    pub num_slice_groups_minus1: u8,
    pub slice_group_map_type: u8,
    pub slice_group_change_rate_minus1: u16,
    pub pic_init_qp_minus26: i8,
    pub pic_init_qs_minus26: i8,
    pub chroma_qp_index_offset: i8,
    pub second_chroma_qp_index_offset: i8,
    pub picture_fields: u32,
    pub frame_num: u16,
    pub reserved: [u32; 8],
}

#[repr(C)]
pub(super) struct H264Matrix {
    pub lists_4x4: [[u8; 16]; 6],
    pub lists_8x8: [[u8; 64]; 2],
    pub reserved: [u32; 4],
}

#[repr(C)]
pub(super) struct H264Slice {
    pub data_size: u32,
    pub data_offset: u32,
    pub data_flag: u32,
    pub data_bit_offset: u16,
    pub first_mb: u16,
    pub slice_type: u8,
    pub direct_spatial_mv_pred: u8,
    pub active_l0_minus1: u8,
    pub active_l1_minus1: u8,
    pub cabac_init_idc: u8,
    pub qp_delta: i8,
    pub disable_deblocking_idc: u8,
    pub alpha_offset_div2: i8,
    pub beta_offset_div2: i8,
    pub list0: [H264Picture; 32],
    pub list1: [H264Picture; 32],
    pub luma_denom: u8,
    pub chroma_denom: u8,
    pub luma_l0_flag: u8,
    pub luma_l0_weights: [i16; 32],
    pub luma_l0_offsets: [i16; 32],
    pub chroma_l0_flag: u8,
    pub chroma_l0_weights: [[i16; 2]; 32],
    pub chroma_l0_offsets: [[i16; 2]; 32],
    pub luma_l1_flag: u8,
    pub luma_l1_weights: [i16; 32],
    pub luma_l1_offsets: [i16; 32],
    pub chroma_l1_flag: u8,
    pub chroma_l1_weights: [[i16; 2]; 32],
    pub chroma_l1_offsets: [[i16; 2]; 32],
    pub reserved: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct ImageFormat {
    pub fourcc: u32,
    byte_order: u32,
    bits_per_pixel: u32,
    depth: u32,
    red_mask: u32,
    green_mask: u32,
    blue_mask: u32,
    alpha_mask: u32,
    reserved: [u32; 4],
}

#[repr(C)]
#[derive(Default)]
pub(super) struct Image {
    pub image_id: Id,
    pub format: ImageFormat,
    pub buffer: Id,
    pub width: u16,
    pub height: u16,
    pub data_size: u32,
    pub num_planes: u32,
    pub pitches: [u32; 3],
    pub offsets: [u32; 3],
    palette_entries: i32,
    entry_bytes: i32,
    component_order: [i8; 4],
    reserved: [u32; 4],
}

#[repr(C)]
pub(super) struct ConfigAttribute {
    pub kind: c_int,
    pub value: u32,
}

macro_rules! va_api {
    ($($field:ident: [$symbol:literal] fn($($arg:ty),*) -> $ret:ty,)+) => {
        pub(super) struct Api {
            _va: Library,
            _drm: Library,
            pub get_display: unsafe extern "C" fn(c_int) -> Display,
            $(pub $field: unsafe extern "C" fn($($arg),*) -> $ret,)+
        }

        impl Api {
            pub fn load() -> Result<Self, String> {
                // Both libraries stay alive until all function calls have finished.
                unsafe {
                    let va = Library::new("libva.so.2").map_err(|err| err.to_string())?;
                    let drm = Library::new("libva-drm.so.2").map_err(|err| err.to_string())?;
                    Ok(Self {
                        get_display: *drm.get(b"vaGetDisplayDRM\0").map_err(|err| err.to_string())?,
                        $($field: *va.get(concat!($symbol, "\0").as_bytes()).map_err(|err| err.to_string())?,)+
                        _va: va,
                        _drm: drm,
                    })
                }
            }
        }
    };
}

va_api! {
    initialize: ["vaInitialize"] fn(Display, *mut c_int, *mut c_int) -> Status,
    terminate: ["vaTerminate"] fn(Display) -> Status,
    error_string: ["vaErrorStr"] fn(Status) -> *const c_char,
    create_config: ["vaCreateConfig"] fn(Display, c_int, c_int, *mut ConfigAttribute, c_int, *mut Id) -> Status,
    destroy_config: ["vaDestroyConfig"] fn(Display, Id) -> Status,
    create_surfaces: ["vaCreateSurfaces"] fn(Display, u32, u32, u32, *mut Id, u32, *mut c_void, u32) -> Status,
    destroy_surfaces: ["vaDestroySurfaces"] fn(Display, *mut Id, c_int) -> Status,
    create_context: ["vaCreateContext"] fn(Display, Id, c_int, c_int, c_int, *mut Id, c_int, *mut Id) -> Status,
    destroy_context: ["vaDestroyContext"] fn(Display, Id) -> Status,
    create_buffer: ["vaCreateBuffer"] fn(Display, Id, c_int, u32, u32, *mut c_void, *mut Id) -> Status,
    destroy_buffer: ["vaDestroyBuffer"] fn(Display, Id) -> Status,
    begin_picture: ["vaBeginPicture"] fn(Display, Id, Id) -> Status,
    render_picture: ["vaRenderPicture"] fn(Display, Id, *mut Id, c_int) -> Status,
    end_picture: ["vaEndPicture"] fn(Display, Id) -> Status,
    sync_surface: ["vaSyncSurface"] fn(Display, Id) -> Status,
    max_image_formats: ["vaMaxNumImageFormats"] fn(Display) -> c_int,
    query_image_formats: ["vaQueryImageFormats"] fn(Display, *mut ImageFormat, *mut c_int) -> Status,
    create_image: ["vaCreateImage"] fn(Display, *mut ImageFormat, c_int, c_int, *mut Image) -> Status,
    destroy_image: ["vaDestroyImage"] fn(Display, Id) -> Status,
    get_image: ["vaGetImage"] fn(Display, Id, c_int, c_int, u32, u32, Id) -> Status,
    map_buffer: ["vaMapBuffer"] fn(Display, Id, *mut *mut c_void) -> Status,
    unmap_buffer: ["vaUnmapBuffer"] fn(Display, Id) -> Status,
}

impl Api {
    pub fn check(&self, operation: &str, status: Status) -> Result<(), String> {
        if status == 0 {
            return Ok(());
        }
        // libva owns the error string and keeps it valid.
        let message = unsafe { CStr::from_ptr((self.error_string)(status)) };
        Err(format!(
            "{operation}: {} ({status:#x})",
            message.to_string_lossy()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn structures_match_the_libva_c_abi() {
        assert_eq!(size_of::<H264Picture>(), 36);
        assert_eq!(size_of::<H264Parameters>(), 672);
        assert_eq!(offset_of!(H264Parameters, sequence_fields), 620);
        assert_eq!(offset_of!(H264Parameters, picture_fields), 632);
        assert_eq!(size_of::<H264Matrix>(), 240);
        assert_eq!(offset_of!(H264Slice, list0), 28);
        assert_eq!(offset_of!(H264Slice, list1), 1180);
        assert_eq!(offset_of!(H264Slice, luma_denom), 2332);
        assert_eq!(size_of::<Image>(), 120);
    }
}
