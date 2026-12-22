//! Full, contiguous texture uploads and write-backs. Layout::offset already accounts for the
//! guest or host pipe equation. Factor it into small axis lookup tables rather
//! than reading one guest element per output texel on the CPU.
use super::{GuestLayout, LinearImagePlan};
use crate::{
    device::{Device, GfxLevel},
    pm4::{Dispatch, Ib},
    program::aco,
    queue::{Engine, GpuBuf, Queue},
    sync::QueueId,
    vm::VmManager,
};
use std::sync::Arc;

// s0:1 source, s2:3 destination, s4:5 tables, s6 width, s7 row bytes,
// s8 block mask, s9:10 Y/Z table byte offsets, s11 host slice stride,
// s12:14 workgroup X/Y/Z. Z addresses array slices, never volume depth.
const RSRC2: u32 = (12 << 1) | (7 << 7);
const TABLE_BYTES: u64 = (2 * 16384 + 8192) * 4;

fn shader(shift: u32, reverse: bool) -> String {
    // v0 holds the host linear offset, v1 the selected tiled offset.
    let (read, write) = if reverse { ("v0", "v1") } else { ("v1", "v0") };
    let (load, store, v) = match shift {
        0 => ("ubyte", "byte", "v4"),
        1 => ("ushort", "short", "v4"),
        2 => ("dword", "dword", "v4"),
        3 => ("dwordx2", "dwordx2", "v[4:5]"),
        4 => ("dwordx4", "dwordx4", "v[4:7]"),
        _ => unreachable!(),
    };
    format!("\
s_lshl_b32 s15, s12, 6
v_add_nc_u32 v0, s15, v0
v_cmpx_gt_u32_e32 s6, v0
s_lshl_b32 s15, s13, 2
s_add_u32 s15, s15, s9
v_mov_b32_e32 v1, s15
s_lshl_b32 s15, s14, 2
s_add_u32 s15, s15, s10
v_mov_b32_e32 v4, s15
v_lshlrev_b32 v2, 2, v0
global_load_dword v1, v1, s[4:5]
global_load_dword v2, v2, s[4:5]
global_load_dword v4, v4, s[4:5]
s_mul_i32 s15, s13, s7
s_mul_i32 s16, s14, s11
s_add_u32 s15, s15, s16
v_lshlrev_b32 v0, {shift}, v0
v_add_nc_u32 v0, s15, v0
s_waitcnt vmcnt(0)
v_xor_b32 v3, v1, v2
v_xor_b32 v3, v3, v4
v_and_b32 v1, s8, v1
v_and_b32 v2, s8, v2
v_and_b32 v4, s8, v4
s_not_b32 s15, s8
v_and_b32 v3, s15, v3
v_add_nc_u32 v1, v1, v2
v_add_nc_u32 v1, v1, v4
v_or_b32 v1, v1, v3
global_load_{load} {v}, {read}, s[0:1]
s_waitcnt vmcnt(0)
global_store_{store} {write}, {v}, s[2:3]
s_endpgm
")
}

pub(super) struct Axes {
    width: u32,
    height: u32,
    pitch: u32,
    layers: u32,
    stride: u32,
    shift: u32,
    mask: u32,
    offsets: Vec<u32>,
}

impl Axes {
    pub(super) fn new(plan: &LinearImagePlan) -> Option<Self> {
        Self::for_surface(plan, &plan.guest)
    }

    pub(super) fn write_back(plan: &LinearImagePlan, for_cpu: bool) -> Option<Self> {
        let target = plan.write_back_as.as_ref().filter(|_| !for_cpu).unwrap_or(&plan.guest);
        Self::for_surface(plan, target)
    }

    fn for_surface(plan: &LinearImagePlan, target: &super::GuestSurface) -> Option<Self> {
        let GuestLayout::Planes(layout, layers) = &target.layout else { return None };
        let [m] = layout.mips.as_slice() else { return None };
        let (width, height, layers) = (m.width, m.height, *layers);
        let stride = u32::try_from(plan.layout.slice_size).ok()?;
        let pitch = u32::try_from(plan.host.row_pitch).ok()?;
        let shift = plan.guest.element_bytes.trailing_zeros();
        if (width, height) != (plan.host.width, plan.host.height)
            || target.element_bytes != plan.guest.element_bytes || target.range() != plan.guest_range()
            || plan.bc.is_some() || m.tail.is_some() || m.offset != 0 || layers != plan.layers
            || !(1..=8192).contains(&layers)
            || width == 0 || height == 0 || width > 16384 || height > 16384
            || plan.size() > u32::MAX.into() || layout.size(layers) > u32::MAX.into()
            || pitch < width << shift || u64::from(pitch) * u64::from(height) > u64::from(stride)
        {
            return None;
        }
        // Block indices add (including non-power-of-two pitches). Within
        // each block the X, Y and slice bit contributions combine by XOR.
        let mask = u32::MAX << layout.block_log2;
        if layout.slice_size & u64::from(!mask) != 0 {
            return None;
        }
        let offsets = (0..width).map(|x| layout.offset(0, 0, x, 0) as u32)
            .chain((0..height).map(|y| layout.offset(0, 0, 0, y) as u32))
            .chain((0..layers).map(|z| layout.offset(0, z, 0, 0) as u32)).collect();
        Some(Self { width, height, pitch, layers, stride, shift, mask, offsets })
    }
}

pub(super) struct Converter {
    queue: Queue,
    reverse: bool,
    tables: GpuBuf,
    code: GpuBuf,
    vgprs: [u32; 5],
}

impl Converter {
    pub(super) fn new(dev: &Arc<Device>) -> Result<Self, String> {
        Self::create(dev, false)
    }

    pub(super) fn create(dev: &Arc<Device>, reverse: bool) -> Result<Self, String> {
        let gfx = dev.info.gfx.ok_or("unknown detile GPU")?;
        let bridge = aco::bridge()?;
        let code = GpuBuf::shader_data(dev, 5 * 4096, true)?;
        let mut vgprs = [0; 5];
        for (i, n) in vgprs.iter_mut().enumerate() {
            let program = bridge.lift(gfx, &shader(i as u32, reverse), Some(RSRC2), 0)?;
            let bytes: Vec<_> = program.code.iter().flat_map(|w| w.to_le_bytes()).collect();
            if bytes.is_empty() || bytes.len() > 4096 {
                return Err("invalid native detile program length".into());
            }
            code.write(i as u64 * 4096, &bytes);
            *n = (program.vgprs.max(1) - 1) / 4;
        }
        Ok(Self {
            reverse,
            queue: Queue::new(dev, QueueId(if reverse { 12 } else { 15 }), Engine::Compute { ring: 0 })?,
            tables: GpuBuf::new(dev, TABLE_BYTES + 8, false, false)?,
            code, vgprs,
        })
    }

    // Private queue, synchronously drained while the caller still holds the
    // guest mapping guard. No internal ticket is published as a guest ticket.
    pub(super) fn run(&mut self, gfx: GfxLevel, axes: &Axes, src: u64, buffer: &GpuBuf, vm: Option<(&VmManager, u64)>) -> Result<bool, String> {
        let a = axes;
        let dst = buffer.va;
        if !self.reverse {
            // The shader only touches logical texels. Keep the CPU path's zero
            // padding, including GFX12's final slice alignment.
            let used = (a.width << a.shift) as usize;
            let pitch = a.pitch as usize;
            let height = a.height as usize;
            // SAFETY: fresh output allocation, before submission, sized by the plan.
            let out = unsafe { std::slice::from_raw_parts_mut(buffer.cpu, buffer.size as usize) };
            let stride = a.stride as usize;
            let slices = stride * a.layers as usize;
            for slice in out[..slices].chunks_exact_mut(stride) {
                if used < pitch {
                    for row in slice[..pitch * height].chunks_exact_mut(pitch) {
                        row[used..].fill(0);
                    }
                }
                slice[pitch * height..].fill(0);
            }
            out[slices..].fill(0);
        }
        let offsets: Vec<_> = a.offsets.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.tables.write(0, &offsets);
        let table = self.tables.va;
        let mut ib = Ib::for_ring(gfx.is_gfx12(), true);
        ib.acquire_inv();
        ib.dispatch(&Dispatch {
            code_va: self.code.va + u64::from(a.shift) * 4096,
            rsrc1: self.vgprs[a.shift as usize] | (0xc0 << 12) | (1 << 25),
            rsrc2: RSRC2, rsrc3: 0, tmpring: 0, initiator: 1,
            threads: [64, 1, 1], groups: [a.width.div_ceil(64), a.height, a.layers],
            user: vec![src as u32, (src >> 32) as u32, dst as u32, (dst >> 32) as u32,
                table as u32, (table >> 32) as u32, a.width, a.pitch, a.mask, a.width * 4, (a.width + a.height) * 4, a.stride],
        });
        ib.release(table + TABLE_BYTES, Some(1), false, true);
        let reserved = self.queue.reserve(&mut ib).map_err(|e| format!("detile reserve: {e:?}"))?;
        let submit = |list| self.queue.submit_reserved(reserved, &[], list);
        let result = match vm {
            Some((vm, len)) => match vm.with_live_bo_list(&[(src, len)], || {}, submit) {
                Ok(result) => result,
                Err(_) => return Ok(false),
            },
            // Fixtures and write-backs use only VM_ALWAYS_VALID buffers.
            None => submit(0),
        };
        let ticket = result.map_err(|e| format!("detile submit: {e:?}"))?;
        self.queue.wait_private(ticket.seq);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_images::{GuestTexture, Gfx11Swizzle};

    fn plan(gfx: GfxLevel, format: u32, sw: u32, host: bool, layers: u32) -> LinearImagePlan {
        sized_plan(gfx, format, sw, host, layers, 513, 277)
    }

    fn sized_plan(gfx: GfxLevel, format: u32, sw: u32, host: bool, layers: u32, w: u32, h: u32) -> LinearImagePlan {
        let words = [0x0400_0000, (format << 20) | ((w - 1) << 30),
            ((w - 1) >> 2) | ((h - 1) << 14), (if layers == 1 { 9 } else { 13 } << 28) | (sw << 20) | 0xfac, layers - 1, 0, 0, 0];
        LinearImagePlan::new_with(gfx, GuestTexture::decode(words), Some(4),
            host.then(|| Gfx11Swizzle::from_gb_addr_config(0x343).unwrap())).unwrap()
    }

    fn cases() -> impl Iterator<Item = (u32, bool, u32)> {
        [(0, false), (9, false), (27, false), (27, true)].into_iter()
            .flat_map(|(sw, host)| [1, 3].map(|layers| (sw, host, layers)))
    }

    /// Paired conversions on resident buffers. Includes CPU table generation,
    /// the private queue round trip, and seeding the write-back destination.
    /// Excludes shadow lookup, VM admission, allocation and page publication.
    #[test]
    #[ignore = "native GPU, run under gpu.lock with DS_NATIVE_ACO"]
    fn gpu_local_shadow_round_trip() {
        let dev = Arc::new(Device::open_owned(128).unwrap());
        let gfx = dev.info.gfx.unwrap();
        let pool = super::super::NativeImagePool::with_local_limit(dev.clone(), 96 << 20, 64);
        let p = sized_plan(gfx, 71, 27, false, 1, 2560, 1440);
        let a = Axes::new(&p).unwrap();
        let n = p.guest_range().end - p.guest_range().start;
        let src = GpuBuf::new(&dev, n, false, false).unwrap();
        let output = GpuBuf::new(&dev, n, false, false).unwrap();
        let input: Vec<_> = (0..n).map(|i| (i ^ (i >> 7) ^ (i >> 16)) as u8).collect();
        src.write(0, &input);
        let mut linear = vec![0; p.size() as usize];
        let mut expected = vec![0xad; n as usize];
        p.copy_into(&input, &mut linear).unwrap();
        p.copy_back(&linear, &mut expected).unwrap();
        let mut forward = Converter::new(&dev).unwrap();
        let mut reverse = Converter::create(&dev, true).unwrap();
        // Two live large surfaces fit locally. A third must fall back to GTT.
        let pair = [pool.gpu_destination(p.size()).unwrap(), pool.gpu_destination(p.size()).unwrap()];
        let (_, excess) = pool.gpu_destination(p.size()).unwrap();
        assert!(!excess.is_local());
        for (buffer, allocation) in &pair {
            assert_eq!(allocation.is_local(), dev.info.has_dedicated_vram);
            assert!(forward.run(gfx, &a, src.va, buffer, None).unwrap());
            output.write(0, &vec![0xad; n as usize]);
            assert!(reverse.run(gfx, &a, buffer.va, &output, None).unwrap());
            let mut got = vec![0; n as usize];
            output.read(0, &mut got);
            assert_eq!(got.iter().zip(&expected).position(|(x, y)| x != y), None);
        }
        eprintln!("local shadow round trip {gfx:?} bytes={} local={}", p.size(), pair[0].1.is_local());
        assert!(dev.new_fault().is_none());
    }

    #[test]
    #[ignore = "quiet native GPU under gpu.lock with DS_NATIVE_ACO"]
    fn gpu_layout_paired_transfers() {
        use std::time::Instant;
        let dev = Arc::new(Device::open_owned(128).unwrap());
        let gfx = dev.info.gfx.unwrap();
        for reverse in [false, true] {
            let mut converter = Converter::create(&dev, reverse).unwrap();
            for (format, w, h) in [(56, 257, 129), (56, 513, 277), (14, 1920, 1080), (1, 3840, 2160)] {
                let p = sized_plan(gfx, format, 27, false, 1, w, h);
                let n = p.guest_range().end - p.guest_range().start;
                let (input, output) = if reverse { (p.size(), n) } else { (n, p.size()) };
                let src = GpuBuf::new(&dev, input, false, false).unwrap();
                let dst = GpuBuf::new(&dev, output, false, false).unwrap();
                let bytes: Vec<_> = (0..input).map(|i| (i ^ (i >> 8) ^ (i >> 19)) as u8).collect();
                src.write(0, &bytes);
                // SAFETY: the source stays resident and read-only throughout.
                let source = unsafe { std::slice::from_raw_parts(src.cpu, input as usize) };
                let seed = vec![0x59; output as usize];
                let mut reference = seed.clone();
                let mut actual = seed.clone();
                let mut times = [Vec::new(), Vec::new()];
                for lap in 0..3 {
                    let repeats = 8;
                    for gpu in [false, true] {
                        let start = Instant::now();
                        for _ in 0..repeats {
                            if gpu {
                                if reverse { dst.write(0, &seed); }
                                let a = Axes::new(&p).unwrap();
                                assert!(converter.run(gfx, &a, src.va, &dst, None).unwrap());
                            } else if reverse {
                                reference.copy_from_slice(&seed);
                                p.copy_back(source, &mut reference).unwrap();
                            } else {
                                reference.fill(0);
                                p.copy_into(source, &mut reference).unwrap();
                            }
                        }
                        if lap != 0 { times[gpu as usize].push(start.elapsed().as_micros() / repeats); }
                    }
                    dst.read(0, &mut actual);
                    assert_eq!(reference.iter().zip(&actual).position(|(x, y)| x != y), None);
                }
                eprintln!("native layout {gfx:?} reverse={reverse} format={format} {w}x{h} bytes={output} cpu_us={:?} gpu_us={:?}", times[0], times[1]);
                assert!(dev.new_fault().is_none());
            }
        }
    }

    #[test]
    fn upload_axes_match_every_element() {
        for format in [1, 14, 56, 71, 77] {
            for (sw, host, layers) in cases() {
                let p = plan(GfxLevel::Gfx11_5, format, sw, host, layers);
                let a = Axes::new(&p).unwrap();
                let GuestLayout::Planes(layout, _) = &p.guest.layout else { unreachable!() };
                for z in 0..a.layers {
                    let w = a.offsets[(a.width + a.height + z) as usize];
                    for y in 0..a.height {
                        for x in 0..a.width {
                            let (u, v) = (a.offsets[x as usize], a.offsets[(a.width + y) as usize]);
                            let actual = ((u & a.mask) + (v & a.mask) + (w & a.mask)) | ((u ^ v ^ w) & !a.mask);
                            assert_eq!(u64::from(actual), layout.offset(0, z, x, y));
                            assert!(u64::from(actual) + (1 << a.shift) <= layout.size(layers));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn retile_selects_the_writer_or_cpu_equation() {
        let mut p = plan(GfxLevel::Gfx11_5, 56, 27, false, 3);
        let texture = GuestTexture::decode([0x0400_0000, 56 << 20, 128 | (276 << 14),
            (13 << 28) | (27 << 20) | 0xfac, 2, 0, 0, 0]);
        assert!(p.retile_in_host(texture, Gfx11Swizzle::from_gb_addr_config(0x343).unwrap()));
        let cpu = Axes::write_back(&p, true).unwrap();
        let gpu = Axes::write_back(&p, false).unwrap();
        assert_eq!(cpu.offsets, Axes::new(&p).unwrap().offsets);
        assert_eq!(gpu.offsets, Axes::new(&plan(GfxLevel::Gfx11_5, 56, 27, true, 3)).unwrap().offsets);
        assert_ne!(cpu.offsets, gpu.offsets);
    }

    #[test]
    #[ignore = "native GPU, run under gpu.lock with DS_NATIVE_ACO"]
    fn gpu_retile_staging_publishes_after_fence_and_yields_to_images() {
        let dev = Arc::new(Device::open_owned(128).unwrap());
        let p = plan(dev.info.gfx.unwrap(), 56, 27, false, 3);
        let n = p.guest_range().end - p.guest_range().start;
        let host = p.size().next_multiple_of(1 << 16);
        let scratch = n.next_multiple_of(1 << 16);
        let gfx = dev.info.gfx.unwrap();
        let pool = super::super::NativeImagePool::new(dev, host + scratch);
        let input: Vec<_> = (0..n).map(|i| (i ^ (i >> 9) ^ (i >> 16)) as u8).collect();
        let image = pool.upload(p, &input).unwrap();
        let mut guest = vec![0x5a; n as usize];
        let mut expected = guest.clone();
        image.write_back_all_for_cpu(&mut expected).unwrap();
        // A protected subrange is never written by the private queue.
        expected[4096..8192].fill(0x5a);
        for _ in 0..2 {
            guest.fill(0x5a);
            pool.try_retile(&image, &mut guest, true, |before, staged| {
                assert!(before.iter().all(|&b| b == 0x5a));
                before[..4096].copy_from_slice(&staged[..4096]);
                before[8192..].copy_from_slice(&staged[8192..]);
            }).unwrap().unwrap();
            assert_eq!(guest.iter().zip(&expected).position(|(a, b)| a != b), None);
            assert_eq!(pool.used(), host + scratch);
        }
        drop(image);
        let images: Vec<_> = (0..(host + scratch) / host)
            .map(|_| pool.upload(plan(gfx, 56, 27, false, 3), &input).unwrap()).collect();
        assert_eq!(pool.used(), images.len() as u64 * host);
        drop(images);
        assert_eq!(pool.used(), 0);
    }

    #[test]
    #[ignore = "native GPU, run under gpu.lock with DS_NATIVE_ACO"]
    fn gpu_retile_preserves_padding_and_matches_cpu() {
        let dev = Arc::new(Device::open_owned(128).unwrap());
        let gfx = dev.info.gfx.unwrap();
        let mut converter = Converter::create(&dev, true).unwrap();
        for format in [1, 14, 56, 71, 77] {
            for (sw, host, layers) in cases() {
                let p = plan(gfx, format, sw, host, layers);
                let a = Axes::write_back(&p, false).unwrap();
                let n = p.guest_range().end - p.guest_range().start;
                let src = GpuBuf::new(&dev, p.size(), false, false).unwrap();
                let dst = GpuBuf::new(&dev, n, false, false).unwrap();
                let input: Vec<_> = (0..p.size()).map(|i| (i ^ (i >> 9) ^ (i >> 16)) as u8).collect();
                src.write(0, &input);
                let mut expected = vec![0xad; n as usize];
                dst.write(0, &expected);
                p.copy_back(&input, &mut expected).unwrap();
                assert!(converter.run(gfx, &a, src.va, &dst, None).unwrap());
                let mut got = vec![0; n as usize];
                dst.read(0, &mut got);
                let bad = got.iter().zip(&expected).position(|(x, y)| x != y);
                assert_eq!(bad, None, "format {format} sw {sw} host {host} layers {layers}");
                assert!(dev.new_fault().is_none());
            }
        }
    }

    #[test]
    #[ignore = "native GPU, run under gpu.lock with DS_NATIVE_ACO"]
    fn gpu_detile_matches_cpu_upload() {
        let dev = Arc::new(Device::open_owned(128).unwrap());
        let gfx = dev.info.gfx.unwrap();
        let mut converter = Converter::new(&dev).unwrap();
        for format in [1, 14, 56, 71, 77] {
            for (sw, host, layers) in cases() {
                let p = plan(gfx, format, sw, host, layers);
                let a = Axes::new(&p).unwrap();
                let n = p.guest_range().end - p.guest_range().start;
                let src = GpuBuf::new(&dev, n, false, false).unwrap();
                let dst = GpuBuf::new(&dev, p.size(), false, false).unwrap();
                let input: Vec<_> = (0..n).map(|i| (i ^ (i >> 7) ^ (i >> 15)) as u8).collect();
                src.write(0, &input);
                let mut expected = vec![0; p.size() as usize];
                let mut got = vec![0xcd; expected.len()];
                dst.write(0, &got);
                p.copy_into(&input, &mut expected).unwrap();
                assert!(converter.run(gfx, &a, src.va, &dst, None).unwrap());
                dst.read(0, &mut got);
                let bad = got.iter().zip(&expected).position(|(x, y)| x != y);
                assert_eq!(bad, None, "format {format} sw {sw} host {host} layers {layers}");
                assert!(dev.new_fault().is_none());
            }
        }
    }
}
