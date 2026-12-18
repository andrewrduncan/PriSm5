//! Hardware H.264 decoding through Vulkan Video (VK_KHR_video_queue, VK_KHR_video_decode_queue,
//! VK_KHR_video_decode_h264), for the movie player (`hle::libs::avplayer`).
//!
//! A PS5 title plays its movies through libSceAvPlayer, which decodes on the console's video
//! block; the game waits for the frame matching its clock. Decoding 4K60 H.264 on the CPU
//! (OpenH264, one thread) takes 25-30 ms a frame, so such a movie stalls the title for its whole
//! length. The PC's GPU has the same kind of fixed-function decoder, reached through Vulkan
//! Video; this module drives it and hands back the same NV12 frames, in the same (display)
//! order, as the software path, so the player above does not change.
//!
//! Division of work: Vulkan Video decodes slice data, everything above it is the
//! application's. [`h264`] parses the parameter sets and slice headers, computes picture order
//! counts, marks references and decides output order; this module turns that into Vulkan
//! commands: session parameters from the parsed SPS/PPS, one `vkCmdDecodeVideoKHR` per
//! picture with its reference pictures as DPB slots, and a copy of each decoded picture into a
//! host buffer laid out exactly as the player's NV12 frames (`pitch`-wide rows, luma then
//! interleaved chroma, black outside the picture).
//!
//! Design: a device of its own. Decoding runs on a small `VkDevice` created here on a
//! physical device with an H.264 decode queue, not on the renderer's device:
//! - the frames go to host memory anyway (the player hands the title NV12 bytes in guest
//!   memory), so nothing needs sharing with the renderer's device;
//! - the renderer's device creation stays as it is (its queue and extension choices are tuned
//!   per vendor), and a device without video decode is not touched at all;
//! - the decoder thread starts and stops with each movie, independent of the renderer's
//!   lifetime and of its submission thread; a fault in one device does not take the other down;
//! - the cost is one more device (a few MB), created once per process ([`Gpu::get`]).
//!
//! Two queues are used: the decode queue (video decode only, on AMD) and a queue that can copy
//! (compute or transfer) for the read back. Each picture: decode (signals a semaphore) ->
//! copy to the host buffer (waits on it; signals another the next decode waits on, since the
//! DPB image's layout goes to TRANSFER_SRC and back) -> fence -> the bytes. Pictures are
//! decoded one at a time; at 4K the GPU decodes a frame in a few milliseconds.
//!
//! Selection and fallback: the player tries this first unless `DS_VIDEO_HW=0`; a device
//! without H.264 decode, an unsupported stream (field pictures, 4:2:2, 10-bit, slice groups,
//! a size beyond the decoder's) or any decode error makes it fall back to OpenH264 for that
//! stream, with one log line saying why.
//!
//! Checked (2026-12-18, Radeon 8060S, RADV, Mesa 26.2.4): a 4K Main-profile movie with B-frames
//! decodes bit-exact to OpenH264 and ffmpeg (all 1081 frames). A 4K High-profile one (16
//! reference frames, weighted prediction, long modified reference lists) decodes with errors in
//! about 40% of its frames, small after some IDR pictures and plainly visible in others;
//! ffmpeg's own Vulkan decoder on the same driver gives the same pixels, so this is the
//! driver's or the firmware's, not this translation's. The decoder reports no error for those
//! pictures (no fallback is triggered). Check another driver with `tests::matches_openh264`
//! (`DS_TEST_H264_HASH` for whole movies) or ffmpeg `-hwaccel vulkan ... -f framemd5`.

// (The unsafe functions here are thin sequences of Vulkan calls.)
#![allow(unsafe_op_in_unsafe_fn)]

pub mod h264;

use ash::vk;
use h264::{Pps, SliceHeader, Sps};
use std::collections::HashMap;
use std::ffi::{CStr, c_void};
use std::sync::{Arc, Mutex, OnceLock};

/// The process-wide decode device.
pub struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    pdev: vk::PhysicalDevice,
    device: ash::Device,
    vq_i: ash::khr::video_queue::Instance,
    vq: ash::khr::video_queue::Device,
    vdq: ash::khr::video_decode_queue::Device,
    decode_family: u32,
    copy_family: u32,
    /// The (decode, copy) queues, one lock for both (they are the same queue when the decode
    /// family can copy).
    queues: Mutex<(vk::Queue, vk::Queue)>,
    /// The decode family reports decode status through queries.
    status_queries: bool,
    mem: vk::PhysicalDeviceMemoryProperties,
    pub name: String,
}

static GPU: OnceLock<Result<Arc<Gpu>, String>> = OnceLock::new();

/// Hardware decoding is wanted (`DS_VIDEO_HW=0` turns it off: OpenH264 for every movie).
pub fn enabled() -> bool {
    std::env::var("DS_VIDEO_HW").map_or(true, |v| v != "0")
}

fn vkerr(what: &'static str) -> impl Fn(vk::Result) -> String {
    move |e| format!("{what}: {e}")
}

impl Gpu {
    /// The decode device, created on first use; Err (kept) when no device decodes H.264.
    pub fn get() -> Result<Arc<Gpu>, String> {
        GPU.get_or_init(|| unsafe { Gpu::create() }.map(Arc::new)).clone()
    }

    unsafe fn create() -> Result<Gpu, String> {
        let entry = ash::Entry::load().map_err(|e| format!("loading Vulkan: {e}"))?;
        let app = vk::ApplicationInfo::default().application_name(c"prism5-video").engine_name(c"prism5").api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).map_err(vkerr("instance"))?;
        match Self::open(entry.clone(), instance.clone()) {
            Ok(g) => Ok(g),
            Err(e) => {
                instance.destroy_instance(None);
                Err(e)
            }
        }
    }

    /// Picks the physical device (a discrete one first) with an H.264 decode queue and makes
    /// the device.
    unsafe fn open(entry: ash::Entry, instance: ash::Instance) -> Result<Gpu, String> {
        let mut best: Option<(i32, vk::PhysicalDevice, u32, u32, bool, String)> = None;
        let mut seen = Vec::new();
        for pd in instance.enumerate_physical_devices().map_err(vkerr("devices"))? {
            let props = instance.get_physical_device_properties(pd);
            let name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
            if vk::api_version_major(props.api_version) == 1 && vk::api_version_minor(props.api_version) < 3 {
                seen.push(format!("{name}: Vulkan 1.{}", vk::api_version_minor(props.api_version)));
                continue;
            }
            let exts = instance.enumerate_device_extension_properties(pd).unwrap_or_default();
            let has = |n: &CStr| exts.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == n);
            if ![ash::khr::video_queue::NAME, ash::khr::video_decode_queue::NAME, ash::khr::video_decode_h264::NAME].iter().all(|n| has(n)) {
                seen.push(format!("{name}: no H.264 decode extensions"));
                continue;
            }
            let n = instance.get_physical_device_queue_family_properties2_len(pd);
            let mut video = vec![vk::QueueFamilyVideoPropertiesKHR::default(); n];
            let mut status = vec![vk::QueueFamilyQueryResultStatusPropertiesKHR::default(); n];
            let mut fams: Vec<vk::QueueFamilyProperties2> = video.iter_mut().zip(status.iter_mut()).map(|(v, s)| vk::QueueFamilyProperties2::default().push_next(v).push_next(s)).collect();
            instance.get_physical_device_queue_family_properties2(pd, &mut fams);
            let flags: Vec<(vk::QueueFlags, vk::Extent3D)> = fams.iter().map(|f| (f.queue_family_properties.queue_flags, f.queue_family_properties.min_image_transfer_granularity)).collect();
            drop(fams);
            let Some(dec) = (0..n).find(|&i| flags[i].0.contains(vk::QueueFlags::VIDEO_DECODE_KHR) && video[i].video_codec_operations.contains(vk::VideoCodecOperationFlagsKHR::DECODE_H264)) else {
                seen.push(format!("{name}: no H.264 decode queue"));
                continue;
            };
            // The copy queue: the decode family itself when it can copy, else a compute-only
            // family, a transfer-only one with whole-texel granularity, then graphics.
            let whole = |g: vk::Extent3D| (g.width, g.height, g.depth) == (1, 1, 1);
            let copy = if flags[dec].0.contains(vk::QueueFlags::TRANSFER) && whole(flags[dec].1) {
                Some(dec)
            } else {
                (0..n)
                    .find(|&i| flags[i].0.contains(vk::QueueFlags::COMPUTE) && !flags[i].0.contains(vk::QueueFlags::GRAPHICS))
                    .or_else(|| (0..n).find(|&i| flags[i].0.contains(vk::QueueFlags::TRANSFER) && !flags[i].0.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE) && whole(flags[i].1)))
                    .or_else(|| (0..n).find(|&i| flags[i].0.contains(vk::QueueFlags::GRAPHICS)))
            };
            let Some(copy) = copy else {
                seen.push(format!("{name}: no queue to copy with"));
                continue;
            };
            let rank = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
                _ => 0,
            };
            seen.push(format!("{name}: H.264 decode"));
            if best.as_ref().map_or(true, |b| rank > b.0) {
                best = Some((rank, pd, dec as u32, copy as u32, status[dec].query_result_status_support == vk::TRUE, name));
            }
        }
        let (_, pdev, decode_family, copy_family, status_queries, name) = best.ok_or_else(|| format!("no Vulkan device decodes H.264 ({})", seen.join("; ")))?;
        let prio = [1.0f32];
        let mut qci = vec![vk::DeviceQueueCreateInfo::default().queue_family_index(decode_family).queue_priorities(&prio)];
        if copy_family != decode_family {
            qci.push(vk::DeviceQueueCreateInfo::default().queue_family_index(copy_family).queue_priorities(&prio));
        }
        let exts = [ash::khr::video_queue::NAME.as_ptr(), ash::khr::video_decode_queue::NAME.as_ptr(), ash::khr::video_decode_h264::NAME.as_ptr()];
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&exts).push_next(&mut f13);
        let device = instance.create_device(pdev, &info, None).map_err(vkerr("device"))?;
        let decode_queue = device.get_device_queue(decode_family, 0);
        let copy_queue = device.get_device_queue(copy_family, 0);
        Ok(Gpu {
            vq_i: ash::khr::video_queue::Instance::new(&entry, &instance),
            vq: ash::khr::video_queue::Device::new(&instance, &device),
            vdq: ash::khr::video_decode_queue::Device::new(&instance, &device),
            mem: instance.get_physical_device_memory_properties(pdev),
            _entry: entry,
            instance,
            pdev,
            device,
            decode_family,
            copy_family,
            queues: Mutex::new((decode_queue, copy_queue)),
            status_queries,
            name,
        })
    }

    /// A memory type among `bits` with `need`, preferring one with `want` too.
    fn memory_type(&self, bits: u32, need: vk::MemoryPropertyFlags, want: vk::MemoryPropertyFlags) -> Option<u32> {
        let types = &self.mem.memory_types[..self.mem.memory_type_count as usize];
        let ok = |i: usize, f: vk::MemoryPropertyFlags| bits & (1 << i) != 0 && types[i].property_flags.contains(f);
        (0..types.len()).find(|&i| ok(i, need | want)).or_else(|| (0..types.len()).find(|&i| ok(i, need))).map(|i| i as u32)
    }

    unsafe fn allocate(&self, req: vk::MemoryRequirements, need: vk::MemoryPropertyFlags, want: vk::MemoryPropertyFlags) -> Result<(vk::DeviceMemory, vk::MemoryPropertyFlags), String> {
        let t = self.memory_type(req.memory_type_bits, need, want).ok_or("no suitable memory type")?;
        let mem = self.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(t), None).map_err(vkerr("allocate"))?;
        Ok((mem, self.mem.memory_types[t as usize].property_flags))
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// A host-visible buffer, mapped for its lifetime.
struct HostBuffer {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    size: u64,
    coherent: bool,
}

/// An all-zero Std structure (bindgen's bit-field structs have no Default; zero is each
/// flag's "off").
fn zeroed<T: Copy>() -> T {
    // SAFETY: only used for plain-data Std structures, valid as all zeros.
    unsafe { std::mem::zeroed() }
}

/// The H.264 level_idc as the Std enum (STD_VIDEO_H264_LEVEL_IDC_*).
fn std_level(level_idc: u8) -> vk::native::StdVideoH264LevelIdc {
    const LEVELS: [u8; 19] = [10, 11, 12, 13, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52, 60, 61, 62];
    let level_idc = if level_idc == 9 { 11 } else { level_idc }; // 1b: as 1.1
    LEVELS.iter().rposition(|&l| l <= level_idc).unwrap_or(0) as u32
}

/// The Std structures for one set of parameter sets, with the storage their pointers name.
struct StdSets {
    sps: Vec<vk::native::StdVideoH264SequenceParameterSet>,
    pps: Vec<vk::native::StdVideoH264PictureParameterSet>,
    _lists: Vec<Box<vk::native::StdVideoH264ScalingLists>>,
    _offsets: Vec<Vec<i32>>,
}

fn std_lists(l: &h264::ScalingLists) -> Box<vk::native::StdVideoH264ScalingLists> {
    // (Every list given, already through the fall-back rules: no driver-side inference.)
    Box::new(vk::native::StdVideoH264ScalingLists { scaling_list_present_mask: 0x0fff, use_default_scaling_matrix_mask: 0, ScalingList4x4: l.l4, ScalingList8x8: l.l8 })
}

impl StdSets {
    fn new(sps: &HashMap<u8, Sps>, pps: &HashMap<u8, Pps>, max_level: vk::native::StdVideoH264LevelIdc) -> StdSets {
        let mut out = StdSets { sps: Vec::new(), pps: Vec::new(), _lists: Vec::new(), _offsets: Vec::new() };
        for s in sps.values() {
            let mut f = zeroed::<vk::native::StdVideoH264SpsFlags>();
            for i in 0..6 {
                let v = u32::from(s.constraints >> i & 1);
                match i {
                    0 => f.set_constraint_set0_flag(v),
                    1 => f.set_constraint_set1_flag(v),
                    2 => f.set_constraint_set2_flag(v),
                    3 => f.set_constraint_set3_flag(v),
                    4 => f.set_constraint_set4_flag(v),
                    _ => f.set_constraint_set5_flag(v),
                }
            }
            f.set_direct_8x8_inference_flag(s.direct_8x8_inference.into());
            f.set_mb_adaptive_frame_field_flag(s.mb_adaptive_frame_field.into());
            f.set_frame_mbs_only_flag(s.frame_mbs_only.into());
            f.set_delta_pic_order_always_zero_flag(s.delta_pic_order_always_zero.into());
            f.set_separate_colour_plane_flag(s.separate_colour_plane.into());
            f.set_gaps_in_frame_num_value_allowed_flag(s.gaps_allowed.into());
            f.set_qpprime_y_zero_transform_bypass_flag(s.qpprime_y_zero_transform_bypass.into());
            f.set_frame_cropping_flag(s.crop.is_some().into());
            f.set_seq_scaling_matrix_present_flag(s.scaling.is_some().into());
            // (No VUI: nothing in it changes how pictures decode.)
            f.set_vui_parameters_present_flag(0);
            let lists = s.scaling.as_ref().map(std_lists);
            let offsets = s.offset_for_ref_frame.clone();
            let crop = s.crop.unwrap_or_default();
            out.sps.push(vk::native::StdVideoH264SequenceParameterSet {
                flags: f,
                profile_idc: u32::from(s.profile_idc),
                level_idc: std_level(s.level_idc).min(max_level),
                chroma_format_idc: u32::from(s.chroma_format_idc),
                seq_parameter_set_id: s.id,
                bit_depth_luma_minus8: s.bit_depth_luma_minus8,
                bit_depth_chroma_minus8: s.bit_depth_chroma_minus8,
                log2_max_frame_num_minus4: s.log2_max_frame_num_minus4,
                pic_order_cnt_type: u32::from(s.poc_type),
                offset_for_non_ref_pic: s.offset_for_non_ref_pic,
                offset_for_top_to_bottom_field: s.offset_for_top_to_bottom_field,
                log2_max_pic_order_cnt_lsb_minus4: s.log2_max_poc_lsb_minus4,
                num_ref_frames_in_pic_order_cnt_cycle: offsets.len() as u8,
                max_num_ref_frames: s.max_num_ref_frames,
                reserved1: 0,
                pic_width_in_mbs_minus1: s.pic_width_in_mbs_minus1,
                pic_height_in_map_units_minus1: s.pic_height_in_map_units_minus1,
                frame_crop_left_offset: crop[0],
                frame_crop_right_offset: crop[1],
                frame_crop_top_offset: crop[2],
                frame_crop_bottom_offset: crop[3],
                reserved2: 0,
                pOffsetForRefFrame: if offsets.is_empty() { std::ptr::null() } else { offsets.as_ptr() },
                pScalingLists: lists.as_deref().map_or(std::ptr::null(), |l| l as *const _),
                pSequenceParameterSetVui: std::ptr::null(),
            });
            out._lists.extend(lists);
            out._offsets.push(offsets);
        }
        for p in pps.values() {
            let mut f = zeroed::<vk::native::StdVideoH264PpsFlags>();
            f.set_transform_8x8_mode_flag(p.transform_8x8_mode.into());
            f.set_redundant_pic_cnt_present_flag(p.redundant_pic_cnt_present.into());
            f.set_constrained_intra_pred_flag(p.constrained_intra_pred.into());
            f.set_deblocking_filter_control_present_flag(p.deblocking_filter_control_present.into());
            f.set_weighted_pred_flag(p.weighted_pred.into());
            f.set_bottom_field_pic_order_in_frame_present_flag(p.bottom_field_pic_order_in_frame_present.into());
            f.set_entropy_coding_mode_flag(p.entropy_coding_mode.into());
            f.set_pic_scaling_matrix_present_flag(p.scaling.is_some().into());
            let lists = p.scaling.as_ref().map(std_lists);
            out.pps.push(vk::native::StdVideoH264PictureParameterSet {
                flags: f,
                seq_parameter_set_id: p.sps_id,
                pic_parameter_set_id: p.id,
                num_ref_idx_l0_default_active_minus1: p.num_ref_idx_l0_default_minus1,
                num_ref_idx_l1_default_active_minus1: p.num_ref_idx_l1_default_minus1,
                weighted_bipred_idc: u32::from(p.weighted_bipred_idc),
                pic_init_qp_minus26: p.pic_init_qp_minus26,
                pic_init_qs_minus26: p.pic_init_qs_minus26,
                chroma_qp_index_offset: p.chroma_qp_index_offset,
                second_chroma_qp_index_offset: p.second_chroma_qp_index_offset,
                pScalingLists: lists.as_deref().map_or(std::ptr::null(), |l| l as *const _),
            });
            out._lists.extend(lists);
        }
        out
    }
}

/// One stream's decoder: a video session sized for the stream's SPS, its DPB image, and the
/// H.264 state ([`h264::PocState`], [`h264::Dpb`]) that drives it.
pub struct Decoder {
    gpu: Arc<Gpu>,
    // The profile chain (boxed: the create infos point into it).
    _h264_profile: Box<vk::VideoDecodeH264ProfileInfoKHR<'static>>,
    profile: Box<vk::VideoProfileInfoKHR<'static>>,
    profile_list: Box<vk::VideoProfileListInfoKHR<'static>>,
    bs_size_align: u64,
    max_level: vk::native::StdVideoH264LevelIdc,
    session: vk::VideoSessionKHR,
    session_mem: Vec<vk::DeviceMemory>,
    params: vk::VideoSessionParametersKHR,
    /// The DPB: one array layer per slot, a view on each.
    dpb_image: vk::Image,
    dpb_mem: vk::DeviceMemory,
    dpb_views: Vec<vk::ImageView>,
    /// The output picture when the implementation keeps it apart from the DPB
    /// (VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_DISTINCT_BIT_KHR without COINCIDE).
    out: Option<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    bitstream: HostBuffer,
    readback: HostBuffer,
    decode_pool: vk::CommandPool,
    copy_pool: vk::CommandPool,
    decode_cmd: vk::CommandBuffer,
    copy_cmd: vk::CommandBuffer,
    decoded: vk::Semaphore,
    copied: vk::Semaphore,
    fence: vk::Fence,
    status: Option<vk::QueryPool>,
    /// The `copied` semaphore is signalled and not yet waited on.
    copied_pending: bool,
    /// The DPB image is still in its initial (undefined) layout.
    layout_pending: bool,
    /// A session reset (vkCmdControlVideoCodingKHR) is due before the next decode.
    reset_pending: bool,
    /// The coded size, in luma samples.
    coded: vk::Extent2D,
    /// The copied region: (left, top, width, height).
    region: (u32, u32, u32, u32),
    pitch: u32,
    height: u32,
    // H.264 state.
    sps: HashMap<u8, Sps>,
    pps: HashMap<u8, Pps>,
    raw_sps: HashMap<u8, Vec<u8>>,
    raw_pps: HashMap<u8, Vec<u8>>,
    params_dirty: bool,
    poc: h264::PocState,
    dpb: h264::Dpb<Vec<u8>>,
    /// Each DPB slot's picture id ([`h264::Frame::id`]), when it holds one.
    slots: Vec<Option<u64>>,
}

// (The raw pointers in the boxed profile chain and the mapped buffers are owned by the decoder
// and used only from the thread that holds it.)
unsafe impl Send for Decoder {}

const NV12: vk::Format = vk::Format::G8_B8R8_2PLANE_420_UNORM;

impl Decoder {
    /// A decoder for the stream whose SPS/PPS are `headers` (Annex-B), writing NV12 frames of
    /// `pitch` x `height` luma rows with the picture's first `width` columns.
    pub fn new(headers: &[u8], width: u32, pitch: u32, height: u32) -> Result<Decoder, String> {
        let gpu = Gpu::get()?;
        let (mut sps, mut pps, mut raw_sps, mut raw_pps) = (HashMap::new(), HashMap::new(), HashMap::new(), HashMap::new());
        for nal in h264::nal_units(headers) {
            match nal[0] & 0x1f {
                h264::nal::SPS => {
                    let s = Sps::parse(nal)?;
                    raw_sps.insert(s.id, nal.to_vec());
                    sps.insert(s.id, s);
                }
                h264::nal::PPS => {
                    let p = Pps::parse(nal, &sps)?;
                    raw_pps.insert(p.id, nal.to_vec());
                    pps.insert(p.id, p);
                }
                _ => {}
            }
        }
        let first = pps.values().next().and_then(|p| sps.get(&p.sps_id)).or_else(|| sps.values().next()).ok_or("no sequence parameter set")?.clone();
        Self::check(&first)?;
        unsafe { Self::create(gpu, first, sps, pps, raw_sps, raw_pps, width, pitch, height) }
    }

    /// What this decoder takes: progressive 8-bit 4:2:0.
    fn check(s: &Sps) -> Result<(), String> {
        if s.chroma_format_idc != 1 || s.bit_depth_luma_minus8 != 0 || s.bit_depth_chroma_minus8 != 0 {
            return Err(format!("profile {} with chroma format {} at {} bits: only 8-bit 4:2:0 is decoded in hardware", s.profile_idc, s.chroma_format_idc, 8 + s.bit_depth_luma_minus8));
        }
        if !s.frame_mbs_only {
            return Err("interlaced coding: only progressive streams are decoded in hardware".into());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn create(gpu: Arc<Gpu>, s: Sps, sps: HashMap<u8, Sps>, pps: HashMap<u8, Pps>, raw_sps: HashMap<u8, Vec<u8>>, raw_pps: HashMap<u8, Vec<u8>>, width: u32, pitch: u32, height: u32) -> Result<Decoder, String> {
        let d = &gpu.device;
        let h264_profile = Box::new(vk::VideoDecodeH264ProfileInfoKHR::default().std_profile_idc(u32::from(s.profile_idc)).picture_layout(vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE));
        let mut profile = Box::new(
            vk::VideoProfileInfoKHR::default()
                .video_codec_operation(vk::VideoCodecOperationFlagsKHR::DECODE_H264)
                .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
                .luma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
                .chroma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8),
        );
        profile.p_next = &*h264_profile as *const _ as *const c_void;
        let mut profile_list = Box::new(vk::VideoProfileListInfoKHR::default());
        profile_list.profile_count = 1;
        profile_list.p_profiles = &*profile;

        // Capabilities for this profile.
        let mut h264_caps = vk::VideoDecodeH264CapabilitiesKHR::default();
        let mut dec_caps = vk::VideoDecodeCapabilitiesKHR::default();
        let mut caps = vk::VideoCapabilitiesKHR::default().push_next(&mut dec_caps).push_next(&mut h264_caps);
        (gpu.vq_i.fp().get_physical_device_video_capabilities_khr)(gpu.pdev, &*profile, &mut caps).result().map_err(|e| format!("profile {} not decoded by {}: {e}", s.profile_idc, gpu.name))?;
        let (bs_size_align, gran, min_ext, max_ext, max_slots, max_active, std_header) = (
            caps.min_bitstream_buffer_size_alignment.max(1),
            caps.picture_access_granularity,
            caps.min_coded_extent,
            caps.max_coded_extent,
            caps.max_dpb_slots,
            caps.max_active_reference_pictures,
            caps.std_header_version,
        );
        let max_level = h264_caps.max_level_idc;
        let coincide = dec_caps.flags.contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_COINCIDE);
        if !coincide && !dec_caps.flags.contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_DISTINCT) {
            return Err("decoder reports neither DPB/output mode".into());
        }
        let (cw, ch) = s.coded_size();
        if cw > max_ext.width || ch > max_ext.height || cw < min_ext.width || ch < min_ext.height {
            return Err(format!("{cw}x{ch} outside the decoder's {}x{} .. {}x{}", min_ext.width, min_ext.height, max_ext.width, max_ext.height));
        }
        let refs = u32::from(s.max_num_ref_frames);
        let slots = refs + 1;
        if slots > max_slots || refs > max_active {
            return Err(format!("{refs} reference frames, the decoder holds {max_active} ({max_slots} slots)"));
        }
        if std_level(s.level_idc) > max_level {
            crate::info!("video: level {}.{} above the decoder's highest; the session is told its highest (the level only bounds buffer sizes and rates)", s.level_idc / 10, s.level_idc % 10);
        }

        // Picture formats.
        let format_for = |usage: vk::ImageUsageFlags| -> Result<(vk::Format, vk::ImageUsageFlags, vk::ImageTiling, vk::ImageCreateFlags), String> {
            let mut list = *profile_list;
            list.p_next = std::ptr::null_mut();
            let mut info = vk::PhysicalDeviceVideoFormatInfoKHR::default().image_usage(usage);
            info.p_next = &list as *const _ as *const c_void;
            let f = gpu.vq_i.fp().get_physical_device_video_format_properties_khr;
            let mut n = 0u32;
            f(gpu.pdev, &info, &mut n, std::ptr::null_mut()).result().map_err(vkerr("video formats"))?;
            let mut props = vec![vk::VideoFormatPropertiesKHR::default(); n as usize];
            f(gpu.pdev, &info, &mut n, props.as_mut_ptr()).result().map_err(vkerr("video formats"))?;
            props.iter().find(|p| p.format == NV12).map(|p| (p.format, p.image_usage_flags, p.image_tiling, p.image_create_flags)).ok_or_else(|| format!("no NV12 pictures for {usage:?}"))
        };
        let copy_usage = vk::ImageUsageFlags::TRANSFER_SRC;
        let dpb_usage = if coincide { vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR | vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR } else { vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR };
        let dpb_format = format_for(dpb_usage)?;
        // (Coinciding output must also be copyable; else the output goes to its own image.)
        let coincide = coincide && dpb_format.1.contains(copy_usage);
        let dpb_format = if coincide { dpb_format } else { format_for(vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR)? };
        let out_format = if coincide { None } else { Some(format_for(vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR)?) };
        if !coincide && !dec_caps.flags.contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_DISTINCT) {
            return Err("decoded pictures cannot be copied out of the DPB, and no separate output".into());
        }

        // The session.
        let mut dec = Decoder {
            gpu: gpu.clone(),
            _h264_profile: h264_profile,
            profile,
            profile_list,
            bs_size_align,
            max_level,
            session: vk::VideoSessionKHR::null(),
            session_mem: Vec::new(),
            params: vk::VideoSessionParametersKHR::null(),
            dpb_image: vk::Image::null(),
            dpb_mem: vk::DeviceMemory::null(),
            dpb_views: Vec::new(),
            out: None,
            bitstream: HostBuffer { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut(), size: 0, coherent: true },
            readback: HostBuffer { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut(), size: 0, coherent: true },
            decode_pool: vk::CommandPool::null(),
            copy_pool: vk::CommandPool::null(),
            decode_cmd: vk::CommandBuffer::null(),
            copy_cmd: vk::CommandBuffer::null(),
            decoded: vk::Semaphore::null(),
            copied: vk::Semaphore::null(),
            fence: vk::Fence::null(),
            status: None,
            copied_pending: false,
            layout_pending: true,
            reset_pending: true,
            coded: vk::Extent2D { width: cw, height: ch },
            region: (0, 0, 0, 0),
            pitch,
            height,
            sps,
            pps,
            raw_sps,
            raw_pps,
            params_dirty: true,
            poc: h264::PocState::default(),
            dpb: h264::Dpb::default(),
            slots: vec![None; slots as usize],
        };
        // (The bitstream is always read from offset 0, aligned for any minBitstreamBufferOffsetAlignment.)
        // (From here on `dec`'s Drop frees whatever was made, on any error.)
        let session_info = vk::VideoSessionCreateInfoKHR::default()
            .queue_family_index(gpu.decode_family)
            .video_profile(&dec.profile)
            .picture_format(out_format.map_or(dpb_format.0, |f| f.0))
            .max_coded_extent(vk::Extent2D { width: cw, height: ch })
            .reference_picture_format(dpb_format.0)
            .max_dpb_slots(slots)
            .max_active_reference_pictures(refs)
            .std_header_version(&std_header);
        (gpu.vq.fp().create_video_session_khr)(d.handle(), &session_info, std::ptr::null(), &mut dec.session).result().map_err(vkerr("video session"))?;
        let mut n = 0u32;
        (gpu.vq.fp().get_video_session_memory_requirements_khr)(d.handle(), dec.session, &mut n, std::ptr::null_mut()).result().map_err(vkerr("session memory"))?;
        let mut reqs = vec![vk::VideoSessionMemoryRequirementsKHR::default(); n as usize];
        (gpu.vq.fp().get_video_session_memory_requirements_khr)(d.handle(), dec.session, &mut n, reqs.as_mut_ptr()).result().map_err(vkerr("session memory"))?;
        let mut binds = Vec::new();
        for r in &reqs {
            let (mem, _) = gpu.allocate(r.memory_requirements, vk::MemoryPropertyFlags::empty(), vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            dec.session_mem.push(mem);
            binds.push(vk::BindVideoSessionMemoryInfoKHR::default().memory_bind_index(r.memory_bind_index).memory(mem).memory_size(r.memory_requirements.size));
        }
        if !binds.is_empty() {
            (gpu.vq.fp().bind_video_session_memory_khr)(d.handle(), dec.session, binds.len() as u32, binds.as_ptr()).result().map_err(vkerr("bind session memory"))?;
        }

        // Pictures: the DPB (and output) images, shared with the copy queue.
        let families = [gpu.decode_family, gpu.copy_family];
        let ext = vk::Extent3D { width: cw.next_multiple_of(gran.width.max(1)), height: ch.next_multiple_of(gran.height.max(1)), depth: 1 };
        let plist = *dec.profile_list;
        let image = |format: (vk::Format, vk::ImageUsageFlags, vk::ImageTiling, vk::ImageCreateFlags), usage: vk::ImageUsageFlags, layers: u32| -> Result<(vk::Image, vk::DeviceMemory), String> {
            let mut list = plist;
            list.p_next = std::ptr::null_mut();
            // (No create flags: those the format query lists are allowed, none is needed.)
            let mut info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format.0)
                .extent(ext)
                .mip_levels(1)
                .array_layers(layers)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(format.2)
                .usage(usage)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            info = if families[0] != families[1] { info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&families) } else { info.sharing_mode(vk::SharingMode::EXCLUSIVE) };
            info.p_next = &list as *const _ as *const c_void;
            let img = d.create_image(&info, None).map_err(vkerr("picture image"))?;
            let alloc = gpu.allocate(d.get_image_memory_requirements(img), vk::MemoryPropertyFlags::empty(), vk::MemoryPropertyFlags::DEVICE_LOCAL);
            let mem = match alloc {
                Ok((m, _)) => m,
                Err(e) => {
                    d.destroy_image(img, None);
                    return Err(e);
                }
            };
            if let Err(e) = d.bind_image_memory(img, mem, 0) {
                d.destroy_image(img, None);
                d.free_memory(mem, None);
                return Err(format!("bind picture memory: {e}"));
            }
            Ok((img, mem))
        };
        let view = |img: vk::Image, layer: u32, usage: vk::ImageUsageFlags, format: vk::Format| {
            let mut u = vk::ImageViewUsageCreateInfo::default().usage(usage);
            let info = vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: layer, layer_count: 1 })
                .push_next(&mut u);
            d.create_image_view(&info, None).map_err(vkerr("picture view"))
        };
        let dpb_image_usage = if coincide { dpb_usage | copy_usage } else { dpb_usage };
        (dec.dpb_image, dec.dpb_mem) = image(dpb_format, dpb_image_usage, slots)?;
        for i in 0..slots {
            let v = view(dec.dpb_image, i, dpb_usage, dpb_format.0)?;
            dec.dpb_views.push(v);
        }
        if let Some(of) = out_format {
            let (img, mem) = image(of, vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR | copy_usage, 1)?;
            dec.out = Some((img, mem, vk::ImageView::null()));
            let v = view(img, 0, vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR, of.0)?;
            dec.out = Some((img, mem, v));
        }

        // The read-back buffer: the player's NV12 layout, black where no picture lands.
        let size = u64::from(pitch) * u64::from(height) * 3 / 2;
        dec.readback = dec.host_buffer(size, vk::BufferUsageFlags::TRANSFER_DST, false, vk::MemoryPropertyFlags::HOST_CACHED)?;
        let rb = std::slice::from_raw_parts_mut(dec.readback.ptr, size as usize);
        let luma = (u64::from(pitch) * u64::from(height)) as usize;
        rb[..luma].fill(16);
        rb[luma..].fill(128);
        dec.flush_host(&dec.readback)?;
        let (l, t, vw, vh) = s.visible();
        dec.region = (l, t, vw.min(width).min(pitch), vh.min(height));
        dec.bitstream = dec.host_buffer(4 << 20, vk::BufferUsageFlags::VIDEO_DECODE_SRC_KHR, true, vk::MemoryPropertyFlags::empty())?;

        // Commands and synchronization.
        let pool = |family| d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(vkerr("command pool"));
        dec.decode_pool = pool(gpu.decode_family)?;
        dec.copy_pool = pool(gpu.copy_family)?;
        let cmd = |pool| d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)).map(|v| v[0]).map_err(vkerr("command buffer"));
        dec.decode_cmd = cmd(dec.decode_pool)?;
        dec.copy_cmd = cmd(dec.copy_pool)?;
        dec.decoded = d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(vkerr("semaphore"))?;
        dec.copied = d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(vkerr("semaphore"))?;
        dec.fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(vkerr("fence"))?;
        if gpu.status_queries {
            let mut info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::RESULT_STATUS_ONLY_KHR).query_count(1);
            let mut p = *dec.profile;
            p.p_next = &*dec._h264_profile as *const _ as *const c_void;
            info.p_next = &p as *const _ as *const c_void;
            dec.status = d.create_query_pool(&info, None).ok();
        }
        dec.rebuild_params()?;
        crate::info!(
            "video: H.264 in hardware on {} (profile {}, level {}.{}, {cw}x{ch}, {refs} reference frames, {} slots, output {})",
            gpu.name,
            s.profile_idc,
            s.level_idc / 10,
            s.level_idc % 10,
            slots,
            if coincide { "in the DPB" } else { "apart from the DPB" }
        );
        Ok(dec)
    }

    unsafe fn host_buffer(&self, size: u64, usage: vk::BufferUsageFlags, video: bool, want: vk::MemoryPropertyFlags) -> Result<HostBuffer, String> {
        let d = &self.gpu.device;
        let size = size.next_multiple_of(self.bs_size_align.max(1));
        let mut list = *self.profile_list;
        list.p_next = std::ptr::null_mut();
        let mut info = vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
        if video {
            info.p_next = &list as *const _ as *const c_void;
        }
        let buf = d.create_buffer(&info, None).map_err(vkerr("buffer"))?;
        let (mem, flags) = match self.gpu.allocate(d.get_buffer_memory_requirements(buf), vk::MemoryPropertyFlags::HOST_VISIBLE, want) {
            Ok(m) => m,
            Err(e) => {
                d.destroy_buffer(buf, None);
                return Err(e);
            }
        };
        let bound = d.bind_buffer_memory(buf, mem, 0).and_then(|_| d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()));
        match bound {
            Ok(ptr) => Ok(HostBuffer { buf, mem, ptr: ptr as *mut u8, size, coherent: flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT) }),
            Err(e) => {
                d.destroy_buffer(buf, None);
                d.free_memory(mem, None);
                Err(format!("map buffer: {e}"))
            }
        }
    }

    unsafe fn free_buffer(&self, b: &HostBuffer) {
        let d = &self.gpu.device;
        if b.buf != vk::Buffer::null() {
            d.destroy_buffer(b.buf, None);
            d.free_memory(b.mem, None);
        }
    }

    unsafe fn flush_host(&self, b: &HostBuffer) -> Result<(), String> {
        if !b.coherent {
            self.gpu.device.flush_mapped_memory_ranges(&[vk::MappedMemoryRange::default().memory(b.mem).size(vk::WHOLE_SIZE)]).map_err(vkerr("flush"))?;
        }
        Ok(())
    }

    /// Session parameters from every SPS/PPS seen (made again when one changes).
    unsafe fn rebuild_params(&mut self) -> Result<(), String> {
        let gpu = &self.gpu;
        let d = gpu.device.handle();
        if self.params != vk::VideoSessionParametersKHR::null() {
            (gpu.vq.fp().destroy_video_session_parameters_khr)(d, self.params, std::ptr::null());
            self.params = vk::VideoSessionParametersKHR::null();
        }
        let sets = StdSets::new(&self.sps, &self.pps, self.max_level);
        let add = vk::VideoDecodeH264SessionParametersAddInfoKHR::default().std_sp_ss(&sets.sps).std_pp_ss(&sets.pps);
        let mut h = vk::VideoDecodeH264SessionParametersCreateInfoKHR::default().max_std_sps_count(32).max_std_pps_count(256).parameters_add_info(&add);
        let info = vk::VideoSessionParametersCreateInfoKHR::default().video_session(self.session).push_next(&mut h);
        (gpu.vq.fp().create_video_session_parameters_khr)(d, &info, std::ptr::null(), &mut self.params).result().map_err(vkerr("session parameters"))?;
        self.params_dirty = false;
        Ok(())
    }

    /// A parameter set from the stream; a changed one re-parses the PPSs and remakes the
    /// session parameters before the next picture.
    fn parameter_set(&mut self, nal: &[u8]) -> Result<(), String> {
        if nal[0] & 0x1f == h264::nal::SPS {
            let s = Sps::parse(nal)?;
            if self.raw_sps.get(&s.id).is_some_and(|r| r == nal) {
                return Ok(());
            }
            Self::check(&s)?;
            self.raw_sps.insert(s.id, nal.to_vec());
            self.sps.insert(s.id, s);
            let raw: Vec<Vec<u8>> = self.raw_pps.values().cloned().collect();
            for r in raw {
                if let Ok(p) = Pps::parse(&r, &self.sps) {
                    self.pps.insert(p.id, p);
                }
            }
        } else {
            let p = Pps::parse(nal, &self.sps)?;
            if self.raw_pps.get(&p.id).is_some_and(|r| r == nal) {
                return Ok(());
            }
            self.raw_pps.insert(p.id, nal.to_vec());
            self.pps.insert(p.id, p);
        }
        self.params_dirty = true;
        Ok(())
    }

    /// Decodes one access unit (Annex-B: start codes, any parameter sets and SEI with it) and
    /// returns the frames now due for display, in display order (none while pictures are
    /// held for reordering).
    pub fn decode(&mut self, access_unit: &[u8]) -> Result<Vec<Vec<u8>>, String> {
        let mut out = Vec::new();
        let mut picture: Vec<(&[u8], SliceHeader)> = Vec::new();
        for nal in h264::nal_units(access_unit) {
            match nal[0] & 0x1f {
                h264::nal::SPS | h264::nal::PPS => {
                    if !picture.is_empty() {
                        out.extend(self.picture(&std::mem::take(&mut picture))?);
                    }
                    self.parameter_set(nal)?;
                }
                h264::nal::SLICE | h264::nal::IDR => {
                    let sh = SliceHeader::parse(nal, &self.sps, &self.pps)?;
                    // (A slice starting at macroblock 0 starts the next picture.)
                    if sh.first_mb == 0 && !picture.is_empty() {
                        out.extend(self.picture(&std::mem::take(&mut picture))?);
                    }
                    picture.push((nal, sh));
                }
                2..=4 => return Err("data partitioning (Extended profile)".into()),
                _ => {}
            }
        }
        if !picture.is_empty() {
            out.extend(self.picture(&picture)?);
        }
        Ok(out)
    }

    /// The end of the stream: the pictures still held, in display order; the decoder is then
    /// ready for the stream from its start (an IDR picture).
    pub fn flush(&mut self) -> Vec<Vec<u8>> {
        let out = self.dpb.flush();
        self.reset();
        out
    }

    /// Forgets every picture (a jump in the stream); the next one must be an IDR picture.
    pub fn reset(&mut self) {
        self.dpb = h264::Dpb::default();
        self.poc = h264::PocState::default();
        self.slots.iter_mut().for_each(|s| *s = None);
        self.reset_pending = true;
    }

    /// Decodes one picture (its slices) and returns the frames due for output.
    fn picture(&mut self, slices: &[(&[u8], SliceHeader)]) -> Result<Vec<Vec<u8>>, String> {
        let sh = &slices[0].1;
        let pps = self.pps.get(&sh.pps_id).ok_or("slice without its PPS")?.clone();
        let sps = self.sps.get(&pps.sps_id).ok_or("PPS without its SPS")?.clone();
        if sps.coded_size() != (self.coded.width, self.coded.height) {
            return Err(format!("picture size changed to {:?}", sps.coded_size()));
        }
        if usize::from(sps.max_num_ref_frames) + 1 > self.slots.len() {
            return Err("more reference frames than the session holds".into());
        }
        if self.params_dirty {
            unsafe { self.rebuild_params()? };
        }
        let start = self.dpb.start(&sps, sh);
        let poc = self.poc.next(&sps, sh);
        // Slots held by frames no longer referenced are free.
        let live: Vec<u64> = self.dpb.references().filter(|f| !f.non_existing).map(|f| f.id).collect();
        for s in self.slots.iter_mut() {
            if s.is_some_and(|id| !live.contains(&id)) {
                *s = None;
            }
        }
        let slot = self.slots.iter().position(|s| s.is_none()).ok_or("no free DPB slot")?;
        // The bitstream: each slice with a start code, the range padded to the alignment.
        let mut offsets = Vec::with_capacity(slices.len());
        let len: usize = slices.iter().map(|(n, _)| n.len() + 3).sum();
        let range = (len as u64).next_multiple_of(self.bs_size_align);
        if range > self.bitstream.size {
            unsafe {
                self.free_buffer(&self.bitstream);
                self.bitstream = HostBuffer { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut(), size: 0, coherent: true };
                self.bitstream = self.host_buffer(range.next_power_of_two(), vk::BufferUsageFlags::VIDEO_DECODE_SRC_KHR, true, vk::MemoryPropertyFlags::empty())?;
            }
        }
        let bs = unsafe { std::slice::from_raw_parts_mut(self.bitstream.ptr, range as usize) };
        let mut o = 0;
        for (nal, _) in slices {
            offsets.push(o as u32);
            bs[o..o + 3].copy_from_slice(&[0, 0, 1]);
            bs[o + 3..o + 3 + nal.len()].copy_from_slice(nal);
            o += nal.len() + 3;
        }
        bs[o..].fill(0);
        unsafe { self.flush_host(&self.bitstream)? };

        // The picture and its references.
        let mut flags = zeroed::<vk::native::StdVideoDecodeH264PictureInfoFlags>();
        flags.set_IdrPicFlag(sh.idr.into());
        flags.set_is_reference((sh.nal_ref_idc != 0).into());
        flags.set_is_intra(slices.iter().all(|(_, s)| s.slice_type == 2 || s.slice_type == 4).into());
        let pic = vk::native::StdVideoDecodeH264PictureInfo {
            flags,
            seq_parameter_set_id: sps.id,
            pic_parameter_set_id: pps.id,
            reserved1: 0,
            reserved2: 0,
            frame_num: sh.frame_num as u16,
            idr_pic_id: sh.idr_pic_id as u16,
            PicOrderCnt: poc,
        };
        let mut refs: Vec<(usize, vk::native::StdVideoDecodeH264ReferenceInfo)> = Vec::new();
        for f in self.dpb.references().filter(|f| !f.non_existing) {
            let Some(s) = self.slots.iter().position(|s| *s == Some(f.id)) else { continue };
            let mut rf = zeroed::<vk::native::StdVideoDecodeH264ReferenceInfoFlags>();
            rf.set_used_for_long_term_reference(f.long_term.is_some().into());
            refs.push((s, vk::native::StdVideoDecodeH264ReferenceInfo { flags: rf, FrameNum: f.long_term.unwrap_or(f.frame_num) as u16, reserved: 0, PicOrderCnt: f.poc }));
        }
        let cur_ref = vk::native::StdVideoDecodeH264ReferenceInfo { flags: zeroed(), FrameNum: sh.frame_num as u16, reserved: 0, PicOrderCnt: poc };
        let pixels = unsafe { self.submit(slot, &pic, &cur_ref, &refs, &offsets, range)? };
        self.slots[slot] = Some(start.id);
        Ok(self.dpb.finish(&sps, sh, start.id, poc, pixels))
    }

    fn resource(&self, view: vk::ImageView) -> vk::VideoPictureResourceInfoKHR<'static> {
        vk::VideoPictureResourceInfoKHR::default().coded_extent(self.coded).image_view_binding(view)
    }

    /// Records and runs one picture's decode and read back; returns its NV12 frame.
    unsafe fn submit(
        &mut self,
        slot: usize,
        pic: &vk::native::StdVideoDecodeH264PictureInfo,
        cur_ref: &vk::native::StdVideoDecodeH264ReferenceInfo,
        refs: &[(usize, vk::native::StdVideoDecodeH264ReferenceInfo)],
        offsets: &[u32],
        range: u64,
    ) -> Result<Vec<u8>, String> {
        let gpu = self.gpu.clone();
        let d = &gpu.device;
        // Slot descriptions: the references, then the picture being decoded.
        let resources: Vec<vk::VideoPictureResourceInfoKHR> = refs.iter().map(|(s, _)| self.resource(self.dpb_views[*s])).collect();
        let mut ref_infos: Vec<vk::VideoDecodeH264DpbSlotInfoKHR> = refs.iter().map(|(_, r)| vk::VideoDecodeH264DpbSlotInfoKHR::default().std_reference_info(r)).collect();
        let ref_slots: Vec<vk::VideoReferenceSlotInfoKHR> = ref_infos.iter_mut().zip(&resources).zip(refs).map(|((info, res), (s, _))| vk::VideoReferenceSlotInfoKHR::default().slot_index(*s as i32).picture_resource(res).push_next(info)).collect();
        let setup_res = self.resource(self.dpb_views[slot]);
        let mut setup_info = vk::VideoDecodeH264DpbSlotInfoKHR::default().std_reference_info(cur_ref);
        let setup = vk::VideoReferenceSlotInfoKHR::default().slot_index(slot as i32).picture_resource(&setup_res).push_next(&mut setup_info);
        // (Begin coding names the slot being set up too, not yet active: index -1.)
        let mut begin_slots = ref_slots.clone();
        begin_slots.push(vk::VideoReferenceSlotInfoKHR::default().slot_index(-1).picture_resource(&setup_res));
        let dst_res = match self.out {
            Some((_, _, v)) => self.resource(v),
            None => setup_res,
        };
        let mut h264_pic = vk::VideoDecodeH264PictureInfoKHR::default().std_picture_info(pic).slice_offsets(offsets);

        let cb = self.decode_cmd;
        d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).map_err(vkerr("reset"))?;
        d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vkerr("begin"))?;
        let mut barriers = Vec::new();
        if self.layout_pending {
            barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::VIDEO_DECODE_KHR)
                    .dst_access_mask(vk::AccessFlags2::VIDEO_DECODE_READ_KHR | vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::VIDEO_DECODE_DPB_KHR)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(self.dpb_image)
                    .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS }),
            );
        }
        if let Some((img, _, _)) = self.out {
            // (The output's earlier content is not needed: from undefined each time.)
            barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::VIDEO_DECODE_KHR)
                    .dst_access_mask(vk::AccessFlags2::VIDEO_DECODE_WRITE_KHR)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::VIDEO_DECODE_DST_KHR)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(img)
                    .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }),
            );
        }
        if !barriers.is_empty() {
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
        }
        if let Some(q) = self.status {
            d.cmd_reset_query_pool(cb, q, 0, 1);
        }
        let begin = vk::VideoBeginCodingInfoKHR::default().video_session(self.session).video_session_parameters(self.params).reference_slots(&begin_slots);
        (gpu.vq.fp().cmd_begin_video_coding_khr)(cb, &begin);
        if self.reset_pending {
            (gpu.vq.fp().cmd_control_video_coding_khr)(cb, &vk::VideoCodingControlInfoKHR::default().flags(vk::VideoCodingControlFlagsKHR::RESET));
        }
        if let Some(q) = self.status {
            d.cmd_begin_query(cb, q, 0, vk::QueryControlFlags::empty());
        }
        let info = vk::VideoDecodeInfoKHR::default()
            .src_buffer(self.bitstream.buf)
            .src_buffer_offset(0)
            .src_buffer_range(range)
            .dst_picture_resource(dst_res)
            .setup_reference_slot(&setup)
            .reference_slots(&ref_slots)
            .push_next(&mut h264_pic);
        (gpu.vdq.fp().cmd_decode_video_khr)(cb, &info);
        if let Some(q) = self.status {
            d.cmd_end_query(cb, q, 0);
        }
        (gpu.vq.fp().cmd_end_video_coding_khr)(cb, &vk::VideoEndCodingInfoKHR::default());
        d.end_command_buffer(cb).map_err(vkerr("end"))?;

        // The read back: picture to the buffer, in the player's layout.
        let (src_img, layer, layout) = match self.out {
            Some((img, _, _)) => (img, 0, vk::ImageLayout::VIDEO_DECODE_DST_KHR),
            None => (self.dpb_image, slot as u32, vk::ImageLayout::VIDEO_DECODE_DPB_KHR),
        };
        let range_of = |layer| vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: layer, layer_count: 1 };
        let ccb = self.copy_cmd;
        d.reset_command_buffer(ccb, vk::CommandBufferResetFlags::empty()).map_err(vkerr("reset"))?;
        d.begin_command_buffer(ccb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vkerr("begin"))?;
        let to_src = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(layout)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(src_img)
            .subresource_range(range_of(layer))];
        d.cmd_pipeline_barrier2(ccb, &vk::DependencyInfo::default().image_memory_barriers(&to_src));
        let (l, t, w, h) = self.region;
        let plane = |aspect, x, y, w, h, offset, row| vk::BufferImageCopy {
            buffer_offset: offset,
            buffer_row_length: row,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: layer, layer_count: 1 },
            image_offset: vk::Offset3D { x, y, z: 0 },
            image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
        };
        let regions = [
            plane(vk::ImageAspectFlags::PLANE_0, l as i32, t as i32, w, h, 0, self.pitch),
            plane(vk::ImageAspectFlags::PLANE_1, (l / 2) as i32, (t / 2) as i32, w.div_ceil(2), h.div_ceil(2), u64::from(self.pitch) * u64::from(self.height), self.pitch / 2),
        ];
        d.cmd_copy_image_to_buffer(ccb, src_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, self.readback.buf, &regions);
        let mut back = Vec::new();
        if self.out.is_none() {
            // (Back to the DPB layout for later pictures to predict from.)
            back.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .new_layout(vk::ImageLayout::VIDEO_DECODE_DPB_KHR)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(src_img)
                    .subresource_range(range_of(layer)),
            );
        }
        let host = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(self.readback.buf)
            .size(vk::WHOLE_SIZE)];
        d.cmd_pipeline_barrier2(ccb, &vk::DependencyInfo::default().image_memory_barriers(&back).buffer_memory_barriers(&host));
        d.end_command_buffer(ccb).map_err(vkerr("end"))?;

        // Decode, then copy; the next decode waits for this copy (the layout goes back).
        let wait_copied = [vk::SemaphoreSubmitInfo::default().semaphore(self.copied).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let sig_decoded = [vk::SemaphoreSubmitInfo::default().semaphore(self.decoded).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
        let mut submit = vk::SubmitInfo2::default().command_buffer_infos(&cbs).signal_semaphore_infos(&sig_decoded);
        if self.copied_pending {
            submit = submit.wait_semaphore_infos(&wait_copied);
        }
        {
            let q = gpu.queues.lock().unwrap();
            d.queue_submit2(q.0, &[submit], vk::Fence::null()).map_err(vkerr("decode submit"))?;
        }
        self.copied_pending = false;
        self.layout_pending = false;
        self.reset_pending = false;
        let wait_decoded = [vk::SemaphoreSubmitInfo::default().semaphore(self.decoded).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let sig_copied = [vk::SemaphoreSubmitInfo::default().semaphore(self.copied).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let ccbs = [vk::CommandBufferSubmitInfo::default().command_buffer(ccb)];
        let csubmit = vk::SubmitInfo2::default().wait_semaphore_infos(&wait_decoded).command_buffer_infos(&ccbs).signal_semaphore_infos(&sig_copied);
        {
            let q = gpu.queues.lock().unwrap();
            d.queue_submit2(q.1, &[csubmit], self.fence).map_err(vkerr("copy submit"))?;
        }
        self.copied_pending = true;
        d.wait_for_fences(&[self.fence], true, 5_000_000_000).map_err(vkerr("waiting for the decoded picture"))?;
        d.reset_fences(&[self.fence]).map_err(vkerr("fence"))?;
        if let Some(q) = self.status {
            let mut r = [0i32; 1];
            if d.get_query_pool_results(q, 0, &mut r, vk::QueryResultFlags::WITH_STATUS_KHR).is_ok() && r[0] < 0 {
                return Err(format!("the decoder reported an error ({})", r[0]));
            }
        }
        if !self.readback.coherent {
            d.invalidate_mapped_memory_ranges(&[vk::MappedMemoryRange::default().memory(self.readback.mem).size(vk::WHOLE_SIZE)]).map_err(vkerr("invalidate"))?;
        }
        let size = u64::from(self.pitch) * u64::from(self.height) * 3 / 2;
        Ok(std::slice::from_raw_parts(self.readback.ptr, size as usize).to_vec())
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        unsafe {
            let gpu = self.gpu.clone();
            let d = &gpu.device;
            if self.fence != vk::Fence::null() {
                // (Nothing is left in flight: each picture is waited for. A failed wait leaves
                // the copy possibly running; idle the device then.)
                let _ = d.device_wait_idle();
            }
            if let Some(q) = self.status {
                d.destroy_query_pool(q, None);
            }
            for s in [self.decoded, self.copied] {
                if s != vk::Semaphore::null() {
                    d.destroy_semaphore(s, None);
                }
            }
            if self.fence != vk::Fence::null() {
                d.destroy_fence(self.fence, None);
            }
            for p in [self.decode_pool, self.copy_pool] {
                if p != vk::CommandPool::null() {
                    d.destroy_command_pool(p, None);
                }
            }
            self.free_buffer(&self.bitstream);
            self.free_buffer(&self.readback);
            if let Some((img, mem, view)) = self.out.take() {
                if view != vk::ImageView::null() {
                    d.destroy_image_view(view, None);
                }
                d.destroy_image(img, None);
                d.free_memory(mem, None);
            }
            for &v in &self.dpb_views {
                d.destroy_image_view(v, None);
            }
            if self.dpb_image != vk::Image::null() {
                d.destroy_image(self.dpb_image, None);
                d.free_memory(self.dpb_mem, None);
            }
            if self.params != vk::VideoSessionParametersKHR::null() {
                (gpu.vq.fp().destroy_video_session_parameters_khr)(d.handle(), self.params, std::ptr::null());
            }
            if self.session != vk::VideoSessionKHR::null() {
                (gpu.vq.fp().destroy_video_session_khr)(d.handle(), self.session, std::ptr::null());
            }
            for &m in &self.session_mem {
                d.free_memory(m, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::h264;
    use crate::hle::libs::avplayer::decode::{cap_level, nv12};

    /// An Annex-B elementary stream cut into access units: a new one at a parameter set, SEI or
    /// delimiter after slices, or at a slice starting at macroblock 0.
    fn access_units(stream: &[u8]) -> Vec<Vec<u8>> {
        let mut out: Vec<Vec<u8>> = Vec::new();
        let mut cur = Vec::new();
        let mut has_slice = false;
        for nal in h264::nal_units(stream) {
            let t = nal[0] & 0x1f;
            let first_mb_zero = matches!(t, 1 | 5) && h264::Bits::new(&h264::rbsp(&nal[1..nal.len().min(8)])).ue() == Ok(0);
            if has_slice && (matches!(t, 6..=9) || first_mb_zero) {
                out.push(std::mem::take(&mut cur));
                has_slice = false;
            }
            cur.extend_from_slice(&[0, 0, 0, 1]);
            cur.extend_from_slice(nal);
            has_slice |= matches!(t, 1 | 5);
        }
        if has_slice {
            out.push(cur);
        }
        out
    }

    /// Luma PSNR and mean absolute difference (all planes) of two NV12 frames.
    fn compare(a: &[u8], b: &[u8], luma: usize) -> (f64, f64) {
        let sq: f64 = a[..luma].iter().zip(&b[..luma]).map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2)).sum::<f64>() / luma as f64;
        let mad = a.iter().zip(b).map(|(&x, &y)| f64::from(x.abs_diff(y))).sum::<f64>() / a.len() as f64;
        (if sq == 0.0 { f64::INFINITY } else { 10.0 * (255.0f64 * 255.0 / sq).log10() }, mad)
    }

    /// `DS_TEST_H264=<file.h264> cargo test --release ... matches_openh264 -- --ignored --nocapture`:
    /// decodes an Annex-B H.264 stream on the GPU (Vulkan Video) and with OpenH264, compares
    /// every frame (same count, same order, near-identical pixels), and reports ms per frame.
    /// `DS_TEST_H264_SHOT=<out.pgm>`: the GPU's frame 30, luma, as a picture.
    #[test]
    #[ignore]
    fn matches_openh264() {
        let path = std::env::var("DS_TEST_H264").expect("DS_TEST_H264");
        let stream = std::fs::read(&path).unwrap();
        let aus = access_units(&stream);
        let headers: Vec<u8> = h264::nal_units(&stream).iter().filter(|n| matches!(n[0] & 0x1f, 7 | 8)).take(2).flat_map(|n| [&[0u8, 0, 0, 1][..], n].concat()).collect();
        let sps = h264::Sps::parse(&h264::nal_units(&headers)[0]).unwrap();
        let (_, _, w, h) = sps.visible();
        let (pitch, height) = (w.next_multiple_of(256), h.next_multiple_of(16));
        let luma = (pitch * height) as usize;

        // `DS_TEST_H264_HASH=<file>`: each frame's Adler-32 against ffmpeg's
        // `-f framehash -hash adler32 -pix_fmt nv12` of the same stream (a width equal to the
        // pitch), in place of OpenH264; frames are not kept (long movies).
        if let Ok(f) = std::env::var("DS_TEST_H264_HASH") {
            let adler = |d: &[u8]| {
                let (mut a, mut b) = (1u32, 0u32);
                for c in d.chunks(4096) {
                    for &x in c {
                        a += u32::from(x);
                        b += a;
                    }
                    (a, b) = (a % 65521, b % 65521);
                }
                format!("{:08x}", b << 16 | a)
            };
            let want: Vec<String> = std::fs::read_to_string(f).unwrap().lines().filter(|l| !l.starts_with('#')).map(|l| l.rsplit(',').next().unwrap().trim().trim_start_matches("adler32=").to_string()).collect();
            let mut hw = super::Decoder::new(&headers, w, pitch, height).expect("hardware decoder");
            let (mut k, mut bad) = (0usize, Vec::new());
            let t = std::time::Instant::now();
            for au in &aus {
                for f in hw.decode(au).unwrap() {
                    if want.get(k).is_none_or(|w| *w != adler(&f)) {
                        bad.push(k);
                    }
                    k += 1;
                }
            }
            for f in hw.flush() {
                if want.get(k).is_none_or(|w| *w != adler(&f)) {
                    bad.push(k);
                }
                k += 1;
            }
            let ms = t.elapsed().as_secs_f64() * 1e3 / k.max(1) as f64;
            eprintln!("{path}: {k} frames ({ms:.2} ms each, hashing included), {} expected; {} differ: {:?}", want.len(), bad.len(), &bad[..bad.len().min(400)]);
            assert!(bad.is_empty() && k == want.len());
            return;
        }

        let t = std::time::Instant::now();
        let mut hw = super::Decoder::new(&headers, w, pitch, height).expect("hardware decoder");
        let init = t.elapsed();
        let t = std::time::Instant::now();
        let mut hard = Vec::new();
        for au in &aus {
            hard.extend(hw.decode(au).unwrap());
        }
        hard.extend(hw.flush());
        let hw_ms = t.elapsed().as_secs_f64() * 1e3 / hard.len().max(1) as f64;

        use openh264::decoder::{Decoder, DecoderConfig, Flush};
        let mut sw = Decoder::with_api_config(openh264::OpenH264API::from_source(), DecoderConfig::new().flush_after_decode(Flush::NoFlush)).unwrap();
        let t = std::time::Instant::now();
        let mut soft = Vec::new();
        for au in &aus {
            let mut au = au.clone();
            cap_level(&mut au);
            if let Ok(Some(yuv)) = sw.decode(&au) {
                soft.push(nv12(&yuv, w, pitch, height));
            }
        }
        for yuv in sw.flush_remaining().unwrap() {
            soft.push(nv12(&yuv, w, pitch, height));
        }
        let sw_ms = t.elapsed().as_secs_f64() * 1e3 / soft.len().max(1) as f64;

        eprintln!("{path}: {}x{}, {} access units; hardware ({}): {} frames, {hw_ms:.2} ms each (+{:.0} ms setup); OpenH264: {} frames, {sw_ms:.2} ms each", w, h, aus.len(), hw.gpu.name, hard.len(), init.as_secs_f64() * 1e3, soft.len());
        if let Ok(out) = std::env::var("DS_TEST_H264_SHOT") {
            let mut pgm = format!("P5 {pitch} {height} 255\n").into_bytes();
            pgm.extend_from_slice(&hard[30.min(hard.len() - 1)][..luma]);
            std::fs::write(out, pgm).unwrap();
        }
        assert_eq!(hard.len(), soft.len(), "frame counts");
        let (mut worst_psnr, mut worst_mad) = (f64::INFINITY, 0.0f64);
        for (i, (a, b)) in hard.iter().zip(&soft).enumerate() {
            let (psnr, mad) = compare(a, b, luma);
            if i < 3 || psnr < 45.0 {
                eprintln!("  frame {i}: PSNR {psnr:.1} dB, mean abs diff {mad:.4}");
            }
            worst_psnr = worst_psnr.min(psnr);
            worst_mad = worst_mad.max(mad);
        }
        eprintln!("  worst: PSNR {worst_psnr:.1} dB, mean abs diff {worst_mad:.4}");
        // A third decoder's frames as the referee where the two differ
        // (`DS_TEST_H264_REF=<frames.nv12>`, e.g. ffmpeg's `-f rawvideo -pix_fmt nv12`, at a
        // width equal to the pitch).
        if let Ok(r) = std::env::var("DS_TEST_H264_REF") {
            use std::io::Read;
            let mut f = std::fs::File::open(r).unwrap();
            let mut frame = vec![0u8; hard[0].len()];
            for (i, (a, b)) in hard.iter().zip(&soft).enumerate() {
                if f.read_exact(&mut frame).is_err() {
                    break;
                }
                let ((ph, mh), (ps, ms)) = (compare(a, &frame, luma), compare(b, &frame, luma));
                if ph < 45.0 || ps < 45.0 {
                    eprintln!("  frame {i} against the reference: hardware PSNR {ph:.1} dB ({mh:.4}), OpenH264 PSNR {ps:.1} dB ({ms:.4})");
                }
            }
        }
        // (Both decoders are bit-exact by the standard: anything but tiny differences is a bug.)
        assert!(worst_psnr > 45.0 && worst_mad < 0.1, "frames differ");
    }
}
