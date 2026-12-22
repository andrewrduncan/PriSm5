use super::{LinearImagePlan, NativeImage};
use crate::{
    device::Device,
    sync::{Ticket, TicketSet},
};
use std::{
    collections::HashMap,
    sync::{Arc, atomic::{AtomicU64, Ordering}},
};

/// Allocates standalone image shadows against a GTT budget and retains their
/// BOs until all submitted users complete. The engine owns one pool per VM.
pub struct NativeImagePool {
    // Hold back one window even if a large surface exhausts the pool.
    readback: Option<(std::sync::Mutex<Option<super::readback::Readback>>, Allocation)>,
    device: Arc<Device>,
    converter: std::sync::OnceLock<Option<std::sync::Mutex<super::detile::Converter>>>,
    retile: std::sync::Mutex<Retile>,
    budget: Arc<Budget>,
    in_flight: HashMap<u64, (Arc<NativeImage>, TicketSet)>,
}

#[derive(Default)]
struct Retile {
    converter: Option<super::detile::Converter>,
    staging: Option<(crate::queue::GpuBuf, Allocation)>,
    disabled: bool,
}

struct Budget {
    limit: u64,
    used: AtomicU64,
}

pub(super) struct Allocation {
    bytes: u64,
    budget: Arc<Budget>,
}

impl Budget {
    // Keep fetch_update for the workspace MSRV. try_update requires a newer toolchain.
    #[allow(deprecated)]
    fn reserve(self: &Arc<Self>, bytes: u64) -> Option<Allocation> {
        self.used.fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
            used.checked_add(bytes).filter(|&next| next <= self.limit)
        }).ok()?;
        Some(Allocation { bytes, budget: self.clone() })
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// The largest surface `try_retile` takes.
const RETILE_MAX: u64 = 32 * 1024 * 1024;

/// The smallest surface the GPU converts, in bytes (0: none), from `setting` in KiB. By default all of
/// them where shadows live in the card's own memory; elsewhere the CPU converts them faster.
fn conversion_min(setting: Option<&str>, dedicated: bool) -> u64 {
    setting.and_then(|s| s.parse::<u64>().ok()).unwrap_or(u64::from(dedicated)).saturating_mul(1024)
}

/// The smallest surface written back on the GPU (0: none). `DS_NATIVE_GPU_RETILE_KIB`.
pub(crate) fn retile_min(device: &Device) -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| conversion_min(std::env::var("DS_NATIVE_GPU_RETILE_KIB").ok().as_deref(), device.info.has_dedicated_vram))
}

/// The smallest surface uploaded by the GPU (0: none). `DS_NATIVE_GPU_DETILE_KIB`.
fn detile_min(device: &Device) -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| conversion_min(std::env::var("DS_NATIVE_GPU_DETILE_KIB").ok().as_deref(), device.info.has_dedicated_vram))
}

/// Whether the CPU never has to read this shadow: it is never written back (decoded blocks), or the
/// GPU writes it back in both equations.
fn cpu_never_reads(plan: &LinearImagePlan, retile_min: u64) -> bool {
    use super::detile::Axes;
    let range = plan.guest_range();
    let bytes = range.end - range.start;
    plan.bc.is_some() || (retile_min > 0 && (retile_min..=RETILE_MAX).contains(&bytes)
        && [false, true].into_iter().all(|for_cpu| Axes::write_back(plan, for_cpu).is_some()))
}

/// A shadow's memory, and whether it is the card's own: a GPU with its own memory reads system
/// memory over PCIe, texel by texel, so what the CPU never reads goes there (`DS_NATIVE_SHADOW_VRAM=0`: nothing).
pub(super) fn shadow_buffer(device: &Arc<Device>, plan: &LinearImagePlan) -> Result<(crate::queue::GpuBuf, bool), String> {
    use crate::queue::GpuBuf;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("DS_NATIVE_SHADOW_VRAM").as_deref() != Ok("0"));
    if on && device.info.has_dedicated_vram && cpu_never_reads(plan, retile_min(device)) {
        match GpuBuf::vram_cpu_visible(device, plan.size(), false) {
            Ok(buffer) => {
                crate::engine::time("shadow: placed in video memory", std::time::Duration::ZERO);
                return Ok((buffer, true));
            }
            Err(_) => crate::engine::time("shadow: video memory refused", std::time::Duration::ZERO),
        }
    }
    Ok((GpuBuf::new(device, plan.size(), false, false)?, false))
}

impl NativeImagePool {
    pub fn new(device: Arc<Device>, limit: u64) -> Self {
        let budget = Arc::new(Budget { limit, used: AtomicU64::new(0) });
        let readback = if device.info.has_dedicated_vram
            && std::env::var("DS_NATIVE_SHADOW_VRAM").as_deref() != Ok("0")
            && limit >= 2 * super::readback::WINDOW
        {
            budget.reserve(super::readback::WINDOW).map(|charge| (Default::default(), charge))
        } else { None };
        Self {
            readback,
            converter: Default::default(),
            retile: Default::default(),
            device, budget,
            in_flight: HashMap::new(),
        }
    }

    pub fn used(&self) -> u64 {
        self.budget.used.load(Ordering::Acquire)
    }

    /// The source bytes must be stable for the duration of the upload.
    pub fn upload(&self, plan: LinearImagePlan, guest: &[u8]) -> Result<Arc<NativeImage>, String> {
        // GpuBuf's GTT allocation granularity, including unused end padding.
        let bytes = plan.size().next_multiple_of(1 << 16);
        let allocation = self.budget.reserve(bytes).ok_or("native image GTT budget")?;
        let mut image = plan.upload(&self.device, guest)?;
        assert_eq!(image.allocation_size(), bytes);
        image.allocation = Some(allocation);
        Ok(Arc::new(image))
    }

    pub(crate) fn gpu_candidate(&self, p: &LinearImagePlan, guest: &[u8]) -> bool {
        let min = detile_min(&self.device);
        let range = p.guest_range();
        min > 0 && p.size() >= min && guest.as_ptr() as u64 == range.start
            && guest.len() as u64 == range.end - range.start
    }

    /// Try only inside the contiguous guest read guard, after retiring prior
    /// writers. None keeps the plan intact for the CPU path and its full hash.
    pub fn try_gpu_upload(
        &self, vm: &crate::vm::VmManager, plan: &mut Option<LinearImagePlan>, guest: &[u8], before_read: impl FnOnce(),
    ) -> Result<Option<Arc<NativeImage>>, String> {
        use super::detile::{Axes, Converter};
        let Some(p) = plan.as_ref() else { return Ok(None) };
        if !self.gpu_candidate(p, guest) { return Ok(None); }
        let Some(axes) = Axes::new(p) else { return Ok(None) };
        let Some(converter) = self.converter.get_or_init(|| {
            Converter::new(&self.device).map_err(|e| eprintln!("native GPU detile unavailable: {e}"))
                .ok().map(std::sync::Mutex::new)
        }) else { return Ok(None) };
        let Ok(mut converter) = converter.try_lock() else { return Ok(None) };
        let allocation = self.budget.reserve(p.size().next_multiple_of(1 << 16)).ok_or("native image GTT budget")?;
        let gfx = self.device.info.gfx.ok_or("image hardware level")?;
        let (buffer, vram) = shadow_buffer(&self.device, p)?;
        let descriptor = p.descriptor(gfx, buffer.va, buffer.size).ok_or("native image allocation VA")?;
        before_read();
        if !converter.run(gfx, &axes, p.guest_range().start, &buffer, Some((vm, guest.len() as u64)))? {
            return Ok(None);
        }
        Ok(Some(Arc::new(NativeImage { plan: plan.take().unwrap(), buffer, descriptor, allocation: Some(allocation), pages_seen: false.into(), vram })))
    }

    /// Convert only an already retired shadow, into private memory. The caller
    /// still owns the guest guard and decides which pages to publish after the
    /// fence. Never expose a guest destination to the compute queue.
    pub(crate) fn try_retile<R>(
        &self, image: &NativeImage, guest: &mut [u8], for_cpu: bool,
        publish: impl FnOnce(&mut [u8], &[u8]) -> R,
    ) -> Option<Result<R, String>> {
        let bytes = guest.len() as u64;
        let range = image.guest_range();
        if bytes != range.end - range.start || bytes > RETILE_MAX {
            return None;
        }
        let axes = super::detile::Axes::write_back(&image.plan, for_cpu)?;
        let gfx = self.device.info.gfx?;
        // (Waiting for another write-back is cheaper than the CPU reading video memory.)
        let mut state = if image.vram { self.retile.lock().ok()? } else { self.retile.try_lock().ok()? };
        let Retile { converter, staging, disabled } = &mut *state;
        if *disabled { return None; }
        if converter.is_none() {
            match super::detile::Converter::create(&self.device, true) {
                Ok(c) => *converter = Some(c),
                Err(e) => {
                    *disabled = true;
                    eprintln!("native GPU retile unavailable: {e}");
                    return None;
                }
            }
        }
        if staging.as_ref().is_none_or(|(buf, _)| buf.size < bytes) {
            *staging = None;
            let allocation = self.budget.reserve(bytes.next_multiple_of(1 << 16))?;
            let buffer = crate::queue::GpuBuf::new(&self.device, bytes, false, false).ok()?;
            *staging = Some((buffer, allocation));
        }
        let (dst, _) = staging.as_ref()?;
        // Preserve all padding. The shader only scatters logical texels.
        dst.write(0, guest);
        match converter.as_mut()?.run(gfx, &axes, image.buffer.va, dst, None) {
            Ok(true) => {}
            Ok(false) => return None,
            Err(e) => {
                // Only pre-acceptance errors return. Loss and uncertain
                // completion stop inside the queue with both BOs still held.
                *disabled = true;
                return Some(Err(e));
            }
        }
        // SAFETY: the private queue is drained, and the staging lock prevents
        // another conversion from touching the buffer during publication.
        let tiled = unsafe { std::slice::from_raw_parts(dst.cpu, guest.len()) };
        Some(Ok(publish(guest, tiled)))
    }

    /// GPU retile declined a VRAM shadow. Copy the linear source without
    /// exposing guest memory to DMA. On refusal the CPU can still use the
    /// original image: nothing has touched the guest or its private copy.
    pub(crate) fn readback_retile(&self, image: &NativeImage, guest: &mut [u8], for_cpu: bool) -> Option<Result<(), String>> {
        if !image.vram { return None; }
        let (slot, _) = self.readback.as_ref()?;
        let mut slot = slot.lock().ok()?;
        if slot.is_none() {
            *slot = Some(super::readback::Readback::new(&self.device).ok()?);
        }
        let start = std::time::Instant::now();
        let linear = slot.as_mut()?.copy(&image.buffer, image.plan.size()).ok()?;
        crate::engine::time("shadow: GPU readback to GTT", start.elapsed());
        if !for_cpu { image.trace_movie_plane(linear); }
        Some(image.plan.copy_back_in(linear, guest, !for_cpu).map_err(str::to_owned))
    }

    /// Record a successful submission while the caller still owns its image.
    pub fn mark_submitted(&mut self, image: &Arc<NativeImage>, ticket: Ticket) {
        let entry = self.in_flight.entry(image.buffer.va).or_insert_with(|| (image.clone(), TicketSet::EMPTY));
        entry.1.add(ticket);
    }

    /// Release finished BOs. On teardown, drain the native queues before
    /// dropping the pool, as for the other kernel objects they use.
    pub fn retire(&mut self, completed: &TicketSet) {
        self.in_flight.retain(|_, (_, tickets)| !tickets.done_by(completed));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_charges_alignment_and_refunds_on_drop() {
        let budget = Arc::new(Budget { limit: 3 << 16, used: AtomicU64::new(0) });
        let first = budget.reserve(2 << 16).unwrap();
        assert!(budget.reserve(2 << 16).is_none());
        let second = budget.reserve(1 << 16).unwrap();
        assert_eq!(budget.used.load(Ordering::Acquire), 3 << 16);
        drop(first);
        assert!(budget.reserve(2 << 16).is_some());
        drop(second);
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
    }
}

#[cfg(test)]
mod placement_tests {
    use super::*;
    use crate::{device::GfxLevel, native_images::GuestTexture};

    fn plan(format: u32, levels: u32) -> LinearImagePlan {
        let words = [0x0400_0000, format << 20 | 3 << 30, 63 | 255 << 14,
            9 << 28 | 9 << 20 | (levels - 1) << 16 | 0xfac, 0, (levels - 1) << 4, 0, 0];
        LinearImagePlan::new(GfxLevel::Gfx12, GuestTexture::decode(words), Some(4)).unwrap()
    }

    #[test]
    fn the_gpu_converts_by_default_only_where_shadows_are_in_its_own_memory() {
        assert_eq!(conversion_min(None, true), 1024);
        assert_eq!(conversion_min(None, false), 0);
        for dedicated in [false, true] {
            assert_eq!(conversion_min(Some("0"), dedicated), 0);
            assert_eq!(conversion_min(Some("64"), dedicated), 64 << 10);
        }
    }

    #[test]
    #[ignore = "requires an AMD render node"]
    fn gpu_readback_retiles_with_no_room_for_full_staging() {
        use super::super::readback::WINDOW;
        let dev = Arc::new(Device::open_owned(128).unwrap());
        let mut pool = NativeImagePool::new(dev.clone(), WINDOW);
        pool.readback = Some((Default::default(), pool.budget.reserve(WINDOW).unwrap()));
        let words = [0x0400_0000, 56 << 20 | 3 << 30, 511 | 1023 << 14, 9 << 28 | 9 << 20 | 0xfac, 0, 0, 0, 0];
        let p = LinearImagePlan::new(dev.info.gfx.unwrap(), GuestTexture::decode(words), Some(4)).unwrap();
        let bytes = (p.guest_range().end - p.guest_range().start) as usize;
        let guest: Vec<_> = (0..bytes).map(|i| (i ^ (i >> 13)) as u8).collect();
        let mut image = p.upload(&dev, &guest).unwrap();
        // Exercise the VRAM routing decision on integrated devices too.
        image.vram = true;
        let mut out = vec![0xaf; bytes];
        assert!(pool.try_retile(&image, &mut out, false, |_, _| ()).is_none());
        for for_cpu in [true, false] {
            out.fill(0xaf);
            pool.readback_retile(&image, &mut out, for_cpu).unwrap().unwrap();
            assert!(out == guest);
        }
        assert_eq!(pool.used(), WINDOW);
    }

    #[test]
    fn only_shadows_the_cpu_never_reads_go_to_video_memory() {
        let plain = plan(56, 1);
        let bytes = plain.guest_range().end - plain.guest_range().start;
        assert!(cpu_never_reads(&plain, 1));
        assert!(cpu_never_reads(&plain, bytes));
        // GPU write-back off, or this surface too small for it: the CPU writes it back.
        assert!(!cpu_never_reads(&plain, 0));
        assert!(!cpu_never_reads(&plain, bytes + 1));
        // The GPU converts one mip level only.
        assert!(!cpu_never_reads(&plan(56, 3), 1));
        // Decoded blocks are never written back.
        assert!(cpu_never_reads(&plan(169, 1), 0));
    }
}
