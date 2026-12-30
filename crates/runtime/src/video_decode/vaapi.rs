//! Linux VA-API AVC decoder. Libva and its driver are opened only when a
//! decoder is created. No graphics backend or window system is involved.

use super::h264::{self, Dpb, Frame, ListModification, PocState, Pps, SliceHeader, Sps};
use super::va_sys::{self as va, H264Picture, H264Slice};
use super::{HardwareDecoder, HardwarePicture, Layout, Picture};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::path::Path;
use std::ptr;

const SURFACES: usize = 17;

// Weighted High-profile AVC with 16 references decodes to wrong pixels from about picture 31
// on both AMD cards tested, of two generations (RX 9070 XT 1002:7550 and Strix Halo 1002:1586,
// the driver reporting success); the 15-reference weighted and 16-reference unweighted controls
// decode correctly on both. Being in both generations, it is taken as the AMD VA-API decoder's
// (R3's C4): the guard is keyed on the vendor, so other AMD cards (an RX 7800 XT, a Steam Deck)
// are covered too, and never on one device ID.
fn has_weighted_avc_quirk(uevent: &str) -> bool {
    uevent.lines().any(|line| {
        line.strip_prefix("PCI_ID=").and_then(|id| id.split_once(':')).is_some_and(|(vendor, device)| {
            vendor.eq_ignore_ascii_case("1002") && device.len() == 4 && device.bytes().all(|b| b.is_ascii_hexdigit())
        })
    })
}

// AvPlayer caps level_idc for OpenH264, so check the actual reference
// requirements of the stream. Not tied to 3840x2160: the fault was found at 4K, and no smaller
// weighted 16-reference stream has been decoded as a control, so every size is guarded.
pub(super) fn corrupt_reference_path(affected_radeon: bool, sps: &Sps, pps: &Pps) -> bool {
    affected_radeon
        && sps.profile_idc == 100
        && sps.max_num_ref_frames == 16
        && pps.weighted_pred
        && pps.num_ref_idx_l0_default_minus1 == 15
}

struct Device {
    api: va::Api,
    display: va::Display,
    _render_node: File,
    affected_radeon: bool,
}

// The display owns its DRM file, and the decoder exclusively uses its
// contexts and surfaces. libva supports calls across threads.
unsafe impl Send for Device {}
// Only the display and immutable function table are shared. Each decoder
// still has exclusive access to its own session and mapped images.
unsafe impl Sync for Device {}

impl Device {
    fn open(api: va::Api, path: &Path) -> Result<Self, String> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|err| err.to_string())?;
        // The descriptor remains open through vaTerminate.
        let display = unsafe { (api.get_display)(file.as_raw_fd()) };
        if display.is_null() {
            return Err("vaGetDisplayDRM returned no display".into());
        }
        let affected_radeon = path
            .file_name()
            .and_then(|node| {
                let path = Path::new("/sys/class/drm").join(node).join("device/uevent");
                std::fs::read_to_string(path).ok()
            })
            .as_deref()
            .is_some_and(has_weighted_avc_quirk);
        // Own the display before initialization so an error also terminates it.
        let device = Self {
            api,
            display,
            _render_node: file,
            affected_radeon,
        };
        let mut major = 0;
        let mut minor = 0;
        device.api.check("vaInitialize", unsafe {
            (device.api.initialize)(display, &mut major, &mut minor)
        })?;
        Ok(device)
    }

    fn shared() -> Result<&'static Self, String> {
        // A loop or guest reset should not reload the driver or retry a
        // failed probe. Keep the DRM descriptor alive for the process.
        static DEVICE: std::sync::OnceLock<Result<Device, String>> = std::sync::OnceLock::new();
        DEVICE
            .get_or_init(Self::discover)
            .as_ref()
            .map_err(Clone::clone)
    }

    fn discover() -> Result<Self, String> {
        let mut nodes = std::fs::read_dir("/dev/dri")
            .map_err(|err| err.to_string())?
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().starts_with("renderD"))
            .map(|entry| entry.path())
            .collect::<Vec<_>>();
        nodes.sort_unstable();
        let mut reason = "no AMD or Intel DRM render node".to_string();
        for node in nodes {
            let vendor_path = Path::new("/sys/class/drm")
                .join(node.file_name().unwrap())
                .join("device/vendor");
            if let Ok(vendor) = std::fs::read_to_string(vendor_path) {
                if !matches!(vendor.trim(), "0x1002" | "0x8086") {
                    continue;
                }
            }
            let api = va::Api::load()?;
            match Self::open(api, &node) {
                Ok(device) => return Ok(device),
                Err(err) => reason = format!("{}: {err}", node.display()),
            }
        }
        Err(reason)
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // All contexts, images and buffers have been destroyed.
        unsafe { (self.api.terminate)(self.display) };
    }
}

struct Session {
    device: &'static Device,
    profile: i32,
    width: u32,
    height: u32,
    config: u32,
    context: u32,
    surfaces: Vec<u32>,
    image: Option<va::Image>,
}

impl Session {
    fn create(
        device: &'static Device,
        profile: i32,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let mut session = Self {
            device,
            profile,
            width,
            height,
            config: va::INVALID_ID,
            context: va::INVALID_ID,
            surfaces: Vec::new(),
            image: None,
        };
        let api = &session.device.api;
        let display = session.device.display;
        let mut attr = va::ConfigAttribute {
            kind: 0,
            value: va::YUV420,
        };
        api.check("vaCreateConfig", unsafe {
            (api.create_config)(
                display,
                profile,
                va::ENTRYPOINT_VLD,
                &mut attr,
                1,
                &mut session.config,
            )
        })?;
        let mut surfaces = vec![va::INVALID_ID; SURFACES];
        api.check("vaCreateSurfaces", unsafe {
            (api.create_surfaces)(
                display,
                va::YUV420,
                width,
                height,
                surfaces.as_mut_ptr(),
                SURFACES as u32,
                ptr::null_mut(),
                0,
            )
        })?;
        session.surfaces = surfaces;
        api.check("vaCreateContext", unsafe {
            (api.create_context)(
                display,
                session.config,
                width as i32,
                height as i32,
                va::PROGRESSIVE,
                session.surfaces.as_mut_ptr(),
                SURFACES as i32,
                &mut session.context,
            )
        })?;
        let max = unsafe { (api.max_image_formats)(display) };
        if !(1..=4096).contains(&max) {
            return Err("invalid number of VA-API image formats".into());
        }
        let mut formats = vec![va::ImageFormat::default(); max as usize];
        let mut count = max;
        api.check("vaQueryImageFormats", unsafe {
            (api.query_image_formats)(display, formats.as_mut_ptr(), &mut count)
        })?;
        if !(0..=max).contains(&count) {
            return Err("invalid number of returned VA-API image formats".into());
        }
        let mut format = formats[..count as usize]
            .iter()
            .find(|f| f.fourcc == va::NV12)
            .copied()
            .ok_or("VA-API driver has no NV12 image format")?;
        let mut image = va::Image::default();
        api.check("vaCreateImage", unsafe {
            (api.create_image)(
                display,
                &mut format,
                width as i32,
                height as i32,
                &mut image,
            )
        })?;
        session.image = Some(image);
        Ok(session)
    }

    fn submit(
        &self,
        surface: u32,
        picture: &mut va::H264Parameters,
        matrix: &mut va::H264Matrix,
        slices: &mut [(H264Slice, &[u8])],
    ) -> Result<(), String> {
        let api = &self.device.api;
        let display = self.device.display;
        let mut buffers = Buffers {
            device: self.device,
            ids: Vec::new(),
            context: self.context,
        };
        buffers.add(va::PICTURE_PARAMETER, std::slice::from_mut(picture))?;
        buffers.add(va::IQ_MATRIX, std::slice::from_mut(matrix))?;
        for (parameters, bytes) in slices {
            buffers.add(va::SLICE_PARAMETER, std::slice::from_mut(parameters))?;
            buffers.add_bytes(va::SLICE_DATA, bytes)?;
        }
        api.check("vaBeginPicture", unsafe {
            (api.begin_picture)(display, self.context, surface)
        })?;
        let render = unsafe {
            (api.render_picture)(
                display,
                self.context,
                buffers.ids.as_mut_ptr(),
                buffers.ids.len() as i32,
            )
        };
        // A successful begin has exactly one matching end, including on error.
        let end = unsafe { (api.end_picture)(display, self.context) };
        api.check("vaRenderPicture", render)?;
        api.check("vaEndPicture", end)
    }

    fn read_picture(
        &self,
        surface: u32,
        crop: (u32, u32, u32, u32),
        layout: Layout,
    ) -> Result<Picture, String> {
        let api = &self.device.api;
        let display = self.device.display;
        let image = self.image.as_ref().ok_or("missing VA-API image")?;
        api.check("vaSyncSurface", unsafe {
            (api.sync_surface)(display, surface)
        })?;
        // The render surface might be tiled or compressed. vaGetImage writes
        // linear NV12 into the independently allocated image buffer.
        api.check("vaGetImage", unsafe {
            (api.get_image)(
                display,
                surface,
                0,
                0,
                self.width,
                self.height,
                image.image_id,
            )
        })?;
        let mut data = ptr::null_mut();
        api.check("vaMapBuffer", unsafe {
            (api.map_buffer)(display, image.buffer, &mut data)
        })?;
        let result = if data.is_null() {
            Err("VA-API returned an empty image mapping".into())
        } else {
            let bytes =
                unsafe { std::slice::from_raw_parts(data.cast::<u8>(), image.data_size as usize) };
            copy_image(bytes, image, crop, layout)
        };
        api.check("vaUnmapBuffer", unsafe {
            (api.unmap_buffer)(display, image.buffer)
        })?;
        result
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let api = &self.device.api;
        let display = self.device.display;
        unsafe {
            if self.context != va::INVALID_ID {
                (api.destroy_context)(display, self.context);
            }
            if let Some(image) = &self.image {
                (api.destroy_image)(display, image.image_id);
            }
            if !self.surfaces.is_empty() {
                (api.destroy_surfaces)(
                    display,
                    self.surfaces.as_mut_ptr(),
                    self.surfaces.len() as i32,
                );
            }
            if self.config != va::INVALID_ID {
                (api.destroy_config)(display, self.config);
            }
        }
    }
}

struct Buffers<'a> {
    device: &'a Device,
    ids: Vec<u32>,
    context: u32,
}

impl Buffers<'_> {
    fn add<T>(&mut self, kind: i32, data: &mut [T]) -> Result<(), String> {
        self.create(kind, std::mem::size_of_val(data), data.as_mut_ptr().cast())
    }

    fn add_bytes(&mut self, kind: i32, data: &[u8]) -> Result<(), String> {
        // vaCreateBuffer copies the initial data and does not write to it.
        self.create(kind, data.len(), data.as_ptr().cast_mut().cast())
    }

    fn create(
        &mut self,
        kind: i32,
        bytes: usize,
        data: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        let mut id = va::INVALID_ID;
        let bytes = u32::try_from(bytes).map_err(|_| "VA-API buffer size out of range")?;
        let api = &self.device.api;
        api.check("vaCreateBuffer", unsafe {
            (api.create_buffer)(
                self.device.display,
                self.context,
                kind,
                bytes,
                1,
                data,
                &mut id,
            )
        })?;
        self.ids.push(id);
        Ok(())
    }
}

impl Drop for Buffers<'_> {
    fn drop(&mut self) {
        for &id in &self.ids {
            unsafe { (self.device.api.destroy_buffer)(self.device.display, id) };
        }
    }
}

fn copy_image(
    bytes: &[u8],
    image: &va::Image,
    crop: (u32, u32, u32, u32),
    layout: Layout,
) -> Result<Picture, String> {
    let (left, top, width, height) = crop;
    if image.format.fourcc != va::NV12
        || image.num_planes != 2
        || left + width > u32::from(image.width)
        || top + height > u32::from(image.height)
        || left % 2 != 0
        || top % 2 != 0
    {
        return Err("VA-API produced an incompatible NV12 image".into());
    }
    let (copy_width, pitch, rows) = layout.dimensions(width, height);
    let (pitch, rows) = (pitch as usize, rows as usize);
    let width_to_copy = (width.min(copy_width) as usize).min(pitch);
    let height_to_copy = (height as usize).min(rows);
    let luma_size = pitch * rows;
    let mut nv12 = vec![16; luma_size];
    nv12.resize(luma_size * 3 / 2, 128);
    let (y, uv) = nv12.split_at_mut(luma_size);
    for (plane, dst, start_row, copy_rows, copy_bytes) in [
        (0, y, top as usize, height_to_copy, width_to_copy),
        (
            1,
            uv,
            top as usize / 2,
            height_to_copy.div_ceil(2),
            width_to_copy.next_multiple_of(2),
        ),
    ] {
        let source_pitch = image.pitches[plane] as usize;
        let left = left as usize;
        if left + copy_bytes > source_pitch || copy_bytes > pitch {
            return Err("VA-API NV12 plane pitch is too small".into());
        }
        let start = (image.offsets[plane] as usize)
            .checked_add(start_row * source_pitch + left)
            .ok_or("VA-API plane offset overflow")?;
        for (row, dst) in dst.chunks_exact_mut(pitch).take(copy_rows).enumerate() {
            let src = start
                .checked_add(row * source_pitch)
                .ok_or("VA-API row offset overflow")?;
            let end = src
                .checked_add(copy_bytes)
                .ok_or("VA-API row length overflow")?;
            dst[..copy_bytes]
                .copy_from_slice(bytes.get(src..end).ok_or("VA-API image is truncated")?);
        }
    }
    Ok(Picture {
        tag: 0,
        width,
        height,
        nv12,
    })
}

pub(super) struct Decoder {
    layout: Layout,
    device: &'static Device,
    session: Option<Session>,
    sps: HashMap<u8, Sps>,
    pps: HashMap<u8, Pps>,
    poc: PocState,
    dpb: Dpb<HardwarePicture>,
    reference_surfaces: HashMap<u64, u32>,
}

impl Decoder {
    pub fn new(layout: Layout) -> Result<Self, String> {
        Ok(Self {
            layout,
            device: Device::shared()?,
            session: None,
            sps: HashMap::new(),
            pps: HashMap::new(),
            poc: PocState::default(),
            dpb: Dpb::default(),
            reference_surfaces: HashMap::new(),
        })
    }

    fn decode_unit(&mut self, unit: &[u8], gop: u64, tag: u64) -> Result<Vec<HardwarePicture>, String> {
        let mut slices = Vec::new();
        for nal in h264::nal_units(unit) {
            if nal[0] & 0x80 != 0 {
                return Err("H.264 NAL header has its forbidden bit set".into());
            }
            match nal[0] & 0x1f {
                h264::nal::SPS => {
                    let sps = Sps::parse(nal)?;
                    self.sps.insert(sps.id, sps);
                }
                h264::nal::PPS => {
                    let pps = Pps::parse(nal, &self.sps)?;
                    self.pps.insert(pps.id, pps);
                }
                h264::nal::SLICE | h264::nal::IDR => {
                    let header = SliceHeader::parse(nal, &self.sps, &self.pps)?;
                    slices.push((header, nal));
                }
                2..=4 | 19..=21 => return Err("unsupported H.264 slice coding".into()),
                _ => {}
            }
        }
        if slices.is_empty() {
            return Ok(Vec::new());
        }
        self.decode_picture(&slices, gop, tag)
    }

    fn decode_picture(
        &mut self,
        slices: &[(SliceHeader, &[u8])],
        gop: u64,
        tag: u64,
    ) -> Result<Vec<HardwarePicture>, String> {
        let sh = &slices[0].0;
        let pps = self.pps.get(&sh.pps_id).ok_or("missing H.264 PPS")?;
        let sps = self.sps.get(&pps.sps_id).ok_or("missing H.264 SPS")?;
        if corrupt_reference_path(self.device.affected_radeon, sps, pps) {
            return Err("unreliable 16-reference weighted AVC on the AMD VA-API decoder".into());
        }
        let profile = match sps.profile_idc {
            66 if sps.constraints & 2 != 0 => 13, // VAProfileH264ConstrainedBaseline
            66 => 5,                              // VAProfileH264Baseline
            77 => 6,                              // VAProfileH264Main
            100 => 7,                             // VAProfileH264High
            _ => {
                return Err(format!(
                    "unsupported VA-API H.264 profile {}",
                    sps.profile_idc
                ));
            }
        };
        if !sps.frame_mbs_only
            || sps.chroma_array_type() != 1
            || sps.bit_depth_luma_minus8 != 0
            || sps.bit_depth_chroma_minus8 != 0
            || sps.qpprime_y_zero_transform_bypass
        {
            return Err("VA-API AVC requires progressive 8-bit 4:2:0 video".into());
        }
        let (width, height) = sps.coded_size();
        let crop = sps.visible();
        if width == 0 || height == 0 || width > 8192 || height > 8192 || crop.2 == 0 || crop.3 == 0
        {
            return Err("invalid VA-API H.264 dimensions".into());
        }
        if sh.first_mb != 0
            || slices.iter().any(|(other, _)| {
                other.pps_id != sh.pps_id
                    || other.frame_num != sh.frame_num
                    || other.idr != sh.idr
                    || other.idr_pic_id != sh.idr_pic_id
                    || other.nal_ref_idc != sh.nal_ref_idc
                    || other.poc_lsb != sh.poc_lsb
                    || other.delta_poc != sh.delta_poc
                    || other.delta_poc_bottom != sh.delta_poc_bottom
                    || other.first_mb >= sps.width_mbs() * sps.height_mbs()
            })
        {
            return Err("H.264 access unit does not describe one complete frame".into());
        }
        let mut output = Vec::new();
        if self
            .session
            .as_ref()
            .is_none_or(|s| (s.profile, s.width, s.height) != (profile, width, height))
        {
            if !sh.idr {
                return Err("VA-API H.264 format change without an IDR picture".into());
            }
            output.extend(self.dpb.flush());
            self.poc = PocState::default();
            self.reference_surfaces.clear();
            self.session = None;
            self.session = Some(Session::create(self.device, profile, width, height)?);
            crate::info!(
                "video decode: VA-API H.264 profile {} at {width}x{height}",
                sps.profile_idc
            );
        }
        let session = self.session.as_ref().unwrap();
        let start = self.dpb.start(sps, sh);
        if !start.inferred.is_empty() {
            return Err("H.264 reference picture gap".into());
        }
        let poc = self.poc.next(sps, sh);
        let references = if sh.idr {
            Vec::new()
        } else {
            self.dpb.references().collect::<Vec<_>>()
        };
        if references.len() > 16 {
            return Err("too many H.264 reference frames".into());
        }
        // Pick a surface other than the references used by this picture. A
        // frame's CPU copy has already been made, so pending output does not
        // hold any extra VA surfaces alive.
        let surface = *session
            .surfaces
            .iter()
            .find(|id| {
                !references
                    .iter()
                    .any(|f| self.reference_surfaces.get(&f.id) == Some(*id))
            })
            .ok_or("no free VA-API decode surface")?;
        let mut params = picture_parameters(surface, sps, pps, sh, poc);
        for (i, frame) in references.iter().enumerate() {
            params.references[i] = va_reference(frame, &self.reference_surfaces)?;
        }
        let mut matrix = matrices(pps.scaling.as_ref().or(sps.scaling.as_ref()));
        let mut va_slices = Vec::with_capacity(slices.len());
        for (header, nal) in slices {
            let (list0, list1) = reference_lists(&references, sps, header, poc)?;
            let mut slice = slice_parameters(header, nal.len())?;
            for (dst, frame) in slice.list0.iter_mut().zip(list0) {
                *dst = va_reference(frame, &self.reference_surfaces)?;
            }
            for (dst, frame) in slice.list1.iter_mut().zip(list1) {
                *dst = va_reference(frame, &self.reference_surfaces)?;
            }
            va_slices.push((slice, *nal));
        }
        session.submit(surface, &mut params, &mut matrix, &mut va_slices)?;
        let mut picture = session.read_picture(surface, crop, self.layout)?;
        picture.tag = tag;
        self.reference_surfaces.insert(start.id, surface);
        output.extend(
            self.dpb
                .finish(sps, sh, start.id, poc, HardwarePicture { picture, gop }),
        );
        self.reference_surfaces
            .retain(|id, _| self.dpb.references().any(|f| f.id == *id));
        Ok(output)
    }

    fn drain_pictures(&mut self) -> Vec<HardwarePicture> {
        self.reference_surfaces.clear();
        self.poc = PocState::default();
        self.dpb.flush()
    }
}

impl HardwareDecoder for Decoder {
    fn decode(&mut self, unit: &[u8], gop: u64, tag: u64) -> Result<Vec<HardwarePicture>, String> {
        self.decode_unit(unit, gop, tag)
    }

    fn drain(&mut self) -> Vec<HardwarePicture> {
        self.drain_pictures()
    }
}

fn va_reference(
    frame: &Frame<HardwarePicture>,
    surfaces: &HashMap<u64, u32>,
) -> Result<H264Picture, String> {
    let surface = surfaces
        .get(&frame.id)
        .ok_or("H.264 reference is missing its VA surface")?;
    Ok(H264Picture {
        surface: *surface,
        frame_index: frame.long_term.unwrap_or(frame.frame_num),
        flags: if frame.long_term.is_some() {
            va::LONG_TERM
        } else {
            va::SHORT_TERM
        },
        top_poc: frame.poc[0],
        bottom_poc: frame.poc[1],
        reserved: [0; 4],
    })
}

fn picture_parameters(
    surface: u32,
    sps: &Sps,
    pps: &Pps,
    sh: &SliceHeader,
    poc: [i32; 2],
) -> va::H264Parameters {
    let b = u32::from;
    va::H264Parameters {
        current: H264Picture {
            surface,
            frame_index: sh.frame_num,
            flags: 0,
            top_poc: poc[0],
            bottom_poc: poc[1],
            reserved: [0; 4],
        },
        references: [H264Picture::INVALID; 16],
        width_in_mbs_minus1: sps.pic_width_in_mbs_minus1 as u16,
        height_in_mbs_minus1: (sps.height_mbs() - 1) as u16,
        bit_depth_luma_minus8: sps.bit_depth_luma_minus8,
        bit_depth_chroma_minus8: sps.bit_depth_chroma_minus8,
        num_ref_frames: sps.max_num_ref_frames,
        sequence_fields: u32::from(sps.chroma_format_idc)
            | b(sps.separate_colour_plane) << 2
            | b(sps.gaps_allowed) << 3
            | b(sps.frame_mbs_only) << 4
            | b(sps.mb_adaptive_frame_field) << 5
            | b(sps.direct_8x8_inference) << 6
            | b(sps.level_idc >= 31) << 7
            | u32::from(sps.log2_max_frame_num_minus4) << 8
            | u32::from(sps.poc_type) << 12
            | u32::from(sps.log2_max_poc_lsb_minus4) << 14
            | b(sps.delta_pic_order_always_zero) << 18,
        num_slice_groups_minus1: 0,
        slice_group_map_type: 0,
        slice_group_change_rate_minus1: 0,
        pic_init_qp_minus26: pps.pic_init_qp_minus26,
        pic_init_qs_minus26: pps.pic_init_qs_minus26,
        chroma_qp_index_offset: pps.chroma_qp_index_offset,
        second_chroma_qp_index_offset: pps.second_chroma_qp_index_offset,
        picture_fields: b(pps.entropy_coding_mode)
            | b(pps.weighted_pred) << 1
            | u32::from(pps.weighted_bipred_idc) << 2
            | b(pps.transform_8x8_mode) << 4
            | b(pps.constrained_intra_pred) << 6
            | b(pps.bottom_field_pic_order_in_frame_present) << 7
            | b(pps.deblocking_filter_control_present) << 8
            | b(pps.redundant_pic_cnt_present) << 9
            | b(sh.nal_ref_idc != 0) << 10,
        frame_num: sh.frame_num as u16,
        reserved: [0; 8],
    }
}

fn matrices(lists: Option<&h264::ScalingLists>) -> va::H264Matrix {
    const ZIGZAG_4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
    const ZIGZAG_8: [usize; 64] = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
        20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];
    let mut matrix = va::H264Matrix {
        lists_4x4: [[16; 16]; 6],
        lists_8x8: [[16; 64]; 2],
        reserved: [0; 4],
    };
    if let Some(lists) = lists {
        for (src, dst) in lists.l4.iter().zip(&mut matrix.lists_4x4) {
            for (&idx, &value) in ZIGZAG_4.iter().zip(src) {
                dst[idx] = value;
            }
        }
        for (src, dst) in lists.l8.iter().zip(&mut matrix.lists_8x8) {
            for (&idx, &value) in ZIGZAG_8.iter().zip(src) {
                dst[idx] = value;
            }
        }
    }
    matrix
}

type References<'a> = Vec<&'a Frame<HardwarePicture>>;

fn reference_lists<'a>(
    references: &[&'a Frame<HardwarePicture>],
    sps: &Sps,
    sh: &SliceHeader,
    poc: [i32; 2],
) -> Result<(References<'a>, References<'a>), String> {
    if sh.slice_type == 2 {
        return Ok((Vec::new(), Vec::new()));
    }
    let max = i64::from(sps.max_frame_num());
    let current = i64::from(sh.frame_num);
    let pic_num = |frame: &Frame<HardwarePicture>| {
        let number = i64::from(frame.frame_num);
        if number > current {
            number - max
        } else {
            number
        }
    };
    let (mut short, mut long): (References<'a>, References<'a>) = references
        .iter()
        .copied()
        .partition(|frame| frame.long_term.is_none());
    long.sort_by_key(|frame| frame.long_term);
    let (mut list0, mut list1) = if sh.slice_type == 1 {
        let order = |frame: &Frame<HardwarePicture>| frame.poc[0].min(frame.poc[1]);
        let current = poc[0].min(poc[1]);
        let (mut earlier, mut later): (References<'a>, References<'a>) =
            short.into_iter().partition(|frame| order(frame) < current);
        earlier.sort_by_key(|frame| std::cmp::Reverse(order(frame)));
        later.sort_by_key(|frame| order(frame));
        let list0 = earlier
            .iter()
            .chain(&later)
            .chain(&long)
            .copied()
            .collect::<Vec<_>>();
        let mut list1 = later
            .iter()
            .chain(&earlier)
            .chain(&long)
            .copied()
            .collect::<Vec<_>>();
        if list1.len() > 1 && list0.iter().zip(&list1).all(|(a, b)| a.id == b.id) {
            list1.swap(0, 1);
        }
        (list0, list1)
    } else {
        short.sort_by_key(|frame| std::cmp::Reverse(pic_num(frame)));
        short.extend(long);
        (short, Vec::new())
    };
    for (list_index, list) in [(0, &mut list0), (1, &mut list1)] {
        if list_index == 1 && sh.slice_type != 1 {
            break;
        }
        let count = usize::from(sh.data.ref_count_minus1[list_index]) + 1;
        let mut pred = current;
        for (index, change) in sh.data.list_modifications[list_index].iter().enumerate() {
            if index >= count || index > list.len() {
                return Err("invalid H.264 reference list modification position".into());
            }
            let frame = match *change {
                ListModification::Long(num) => {
                    references.iter().find(|frame| frame.long_term == Some(num))
                }
                ListModification::ShortSubtract(delta) | ListModification::ShortAdd(delta) => {
                    let delta = i64::from(delta) + 1;
                    if delta > max {
                        return Err("invalid H.264 reference list delta".into());
                    }
                    pred = match change {
                        ListModification::ShortSubtract(_) => (pred - delta).rem_euclid(max),
                        _ => (pred + delta).rem_euclid(max),
                    };
                    let wanted = if pred > current { pred - max } else { pred };
                    references
                        .iter()
                        .find(|frame| frame.short_term && pic_num(frame) == wanted)
                }
            }
            .copied()
            .ok_or("H.264 reference list points to an unavailable frame")?;
            list.insert(index, frame);
            let mut keep = 0;
            list.retain(|entry| {
                let retained = keep <= index || entry.id != frame.id;
                keep += 1;
                retained
            });
        }
        if list.len() < count {
            return Err("H.264 has fewer references than the active slice list".into());
        }
        list.truncate(count);
    }
    Ok((list0, list1))
}

fn slice_parameters(header: &SliceHeader, bytes: usize) -> Result<H264Slice, String> {
    let data = &header.data;
    // Every field is an integer. Reserved VA fields must be zero.
    let mut slice: H264Slice = unsafe { std::mem::zeroed() };
    slice.data_size = bytes
        .try_into()
        .map_err(|_| "H.264 slice size out of range")?;
    slice.data_bit_offset = data.bit_offset;
    slice.first_mb = header
        .first_mb
        .try_into()
        .map_err(|_| "H.264 first macroblock out of range")?;
    slice.slice_type = header.slice_type;
    slice.direct_spatial_mv_pred = u8::from(data.direct_spatial_mv_pred);
    [slice.active_l0_minus1, slice.active_l1_minus1] = data.ref_count_minus1;
    slice.cabac_init_idc = data.cabac_init_idc;
    slice.qp_delta = data.qp_delta;
    slice.disable_deblocking_idc = data.disable_deblocking_idc;
    slice.alpha_offset_div2 = data.alpha_offset_div2;
    slice.beta_offset_div2 = data.beta_offset_div2;
    slice.list0.fill(H264Picture::INVALID);
    slice.list1.fill(H264Picture::INVALID);
    [slice.luma_denom, slice.chroma_denom] = data.weight_denom;
    let luma_default = 1i16 << slice.luma_denom;
    let chroma_default = 1i16 << slice.chroma_denom;
    for (list, weights) in data.weights.iter().enumerate() {
        let luma_flag = u8::from(weights.iter().any(|w| w.luma.is_some()));
        let chroma_flag = u8::from(weights.iter().any(|w| w.chroma.is_some()));
        if list == 0 {
            slice.luma_l0_flag = luma_flag;
            slice.chroma_l0_flag = chroma_flag;
        } else {
            slice.luma_l1_flag = luma_flag;
            slice.chroma_l1_flag = chroma_flag;
        }
        for (i, weight) in weights.iter().enumerate() {
            let [yw, yo] = weight.luma.unwrap_or([luma_default, 0]);
            let [[uw, uo], [vw, vo]] = weight.chroma.unwrap_or([[chroma_default, 0]; 2]);
            if list == 0 {
                slice.luma_l0_weights[i] = yw;
                slice.luma_l0_offsets[i] = yo;
                slice.chroma_l0_weights[i] = [uw, vw];
                slice.chroma_l0_offsets[i] = [uo, vo];
            } else {
                slice.luma_l1_weights[i] = yw;
                slice.luma_l1_offsets[i] = yo;
                slice.chroma_l1_weights[i] = [uw, vw];
                slice.chroma_l1_offsets[i] = [uo, vo];
            }
        }
    }
    Ok(slice)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_avc_guard_matches_every_amd_device_and_no_other_vendor() {
        // The two tested cards, other AMD cards of other generations (RX 7800 XT, RX 6700 XT, the
        // Steam Deck's APU) and the hex digits in either case.
        for id in ["1002:1586", "1002:7550", "1002:747e", "1002:73DF", "1002:163f"] {
            let info = format!("DRIVER=amdgpu\nPCI_ID={id}\nPCI_SLOT_NAME=0000:01:00.0\n");
            assert!(has_weighted_avc_quirk(&info), "{id}");
        }
        for info in [
            "",
            "DRIVER=amdgpu",
            "PCI_ID=8086:7550",
            "PCI_ID=10de:2684",
            "PCI_ID=1002:75500",
            "PCI_ID=1002:75g0",
            "PCI_ID=10020:7550",
            "SUBPCI_ID=1002:1586",
        ] {
            assert!(!has_weighted_avc_quirk(info), "{info:?}");
        }
    }

    #[test]
    fn copies_cropped_nv12_planes_with_independent_source_strides() {
        let mut image = va::Image::default();
        image.width = 8;
        image.height = 8;
        image.num_planes = 2;
        image.pitches = [12, 16, 0];
        image.offsets = [3, 110, 0];
        image.format.fourcc = va::NV12;
        let data = (0..174).map(|n| n as u8).collect::<Vec<_>>();
        let layout = Layout::AvPlayer {
            width: 4,
            pitch: 6,
            rows: 4,
        };
        let crop = (2, 2, 4, 2);
        let frame = copy_image(&data, &image, crop, layout).unwrap();
        assert_eq!((frame.width, frame.height), (4, 2));
        assert_eq!(
            &frame.nv12[..12],
            &[29, 30, 31, 32, 16, 16, 41, 42, 43, 44, 16, 16]
        );
        assert_eq!(&frame.nv12[12..24], &[16; 12]);
        assert_eq!(&frame.nv12[24..30], &[128, 129, 130, 131, 128, 128]);
        assert_eq!(&frame.nv12[30..], &[128; 6]);
        assert!(copy_image(&data[..131], &image, crop, layout).is_err());
    }
}
