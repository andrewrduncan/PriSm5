use super::{ImageUse, LinearImagePlan, NativeImage};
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
    // Leave one eighth for compute inputs above the graphics texture
    // cap, and the final quarter for outputs and retile staging.
    fn cap(&self, usage: ImageUse) -> u64 {
        match usage {
            ImageUse::Texture => self.limit - self.limit / 4 - self.limit / 8,
            ImageUse::ComputeInput => self.limit - self.limit / 4,
            ImageUse::Output => self.limit,
        }
    }

    /// Whether `reserve` would admit `bytes` now (it may still fail if others reserve first).
    fn fits(&self, bytes: u64, usage: ImageUse) -> bool {
        self.used.load(Ordering::Acquire).checked_add(bytes).is_some_and(|next| next <= self.cap(usage))
    }

    // Keep fetch_update for the workspace MSRV. try_update requires a newer toolchain.
    #[allow(deprecated)]
    fn reserve(self: &Arc<Self>, bytes: u64, usage: ImageUse) -> Option<Allocation> {
        let cap = self.cap(usage);
        self.used.fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
            used.checked_add(bytes).filter(|&next| next <= cap)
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

/// Whether the CPU never has to read this shadow: it is never written back (BC, decoded or kept as
/// blocks: only sampled), or the
/// GPU writes it back in both equations.
fn cpu_never_reads(plan: &LinearImagePlan, retile_min: u64) -> bool {
    use super::detile::Axes;
    let range = plan.guest_range();
    let bytes = range.end - range.start;
    plan.bc.is_some() || plan.blocks || (retile_min > 0 && (retile_min..=RETILE_MAX).contains(&bytes)
        && [false, true].into_iter().all(|for_cpu| Axes::write_back(plan, for_cpu).is_some()))
}

/// A shadow's memory, and whether it is the card's own: a GPU with its own memory reads system
/// memory over PCIe, texel by texel, so what the CPU never reads goes there (`DS_NATIVE_SHADOW_VRAM=0`: nothing).
pub(super) fn shadow_buffer(device: &Arc<Device>, plan: &LinearImagePlan) -> Result<(crate::queue::GpuBuf, bool), String> {
    use crate::queue::GpuBuf;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("DS_NATIVE_SHADOW_VRAM").as_deref() != Ok("0"));
    // (An APU's carve-out is CPU-visible too, so there only what the CPU retiles from stays out:
    // a written shadow written back on the CPU. MAIN 09:01Z.)
    let vram = if device.info.has_dedicated_vram {
        cpu_never_reads(plan, retile_min(device))
    } else {
        device.info.apu_vram() && (plan.usage != ImageUse::Output || cpu_never_reads(plan, retile_min(device)))
    };
    if on && vram {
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
        Self {
            converter: Default::default(),
            retile: Default::default(),
            device, budget: Arc::new(Budget { limit, used: AtomicU64::new(0) }),
            in_flight: HashMap::new(),
        }
    }

    /// Whether `plan`'s shadow would be admitted now: a miss that cannot be is refused before
    /// its guest bytes are read and hashed (MEM 08:05Z).
    pub fn fits(&self, plan: &LinearImagePlan) -> bool {
        self.budget.fits(plan.size().next_multiple_of(1 << 16), plan.usage)
    }

    pub(crate) fn texture_room(&self) -> (u64, u64) {
        (self.used(), self.budget.cap(ImageUse::Texture))
    }

    pub fn used(&self) -> u64 {
        self.budget.used.load(Ordering::Acquire)
    }

    /// A budget refusal; the first 16 name what was refused and how full the pool is, so a
    /// level run shows what fills it.
    fn refused(&self, bytes: u64, plan: &LinearImagePlan) -> String {
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < 16 {
            eprintln!("native image GTT budget: refused {} MiB for {} (pool {} of {} MiB used, {} in flight)",
                bytes >> 20, format!("{}, {:?}", plan.describe(), plan.usage), self.used() >> 20, self.budget.limit >> 20, self.in_flight.len());
        }
        "native image GTT budget".into()
    }

    /// The source bytes must be stable for the duration of the upload.
    pub fn upload(&self, plan: LinearImagePlan, guest: &[u8]) -> Result<Arc<NativeImage>, String> {
        // GpuBuf's GTT allocation granularity, including unused end padding.
        let bytes = plan.size().next_multiple_of(1 << 16);
        let allocation = self.budget.reserve(bytes, plan.usage).ok_or_else(|| self.refused(bytes, &plan))?;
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
        let bytes = p.size().next_multiple_of(1 << 16);
        let allocation = self.budget.reserve(bytes, p.usage).ok_or_else(|| self.refused(bytes, p))?;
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
            let allocation = self.budget.reserve(bytes.next_multiple_of(1 << 16), ImageUse::Output)?; // (write-back staging)
            // (GTT on every card: the CPU reads the retiled bytes back.)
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
        let first = budget.reserve(2 << 16, ImageUse::Output).unwrap();
        assert!(budget.reserve(2 << 16, ImageUse::Output).is_none());
        let second = budget.reserve(1 << 16, ImageUse::Output).unwrap();
        assert_eq!(budget.used.load(Ordering::Acquire), 3 << 16);
        drop(first);
        assert!(budget.reserve(2 << 16, ImageUse::Output).is_some());
        drop(second);
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
    }

    #[test]
    fn texture_pressure_leaves_room_for_compute_inputs_then_outputs() {
        use ImageUse::*;
        let budget = Arc::new(Budget { limit: 16 << 16, used: AtomicU64::new(0) });
        let textures = budget.reserve(10 << 16, Texture).unwrap();
        assert!(budget.reserve(1 << 16, Texture).is_none());
        let input = budget.reserve(2 << 16, ComputeInput).unwrap();
        assert!(budget.reserve(1 << 16, ComputeInput).is_none());
        let target = budget.reserve(4 << 16, Output).unwrap();
        assert!(budget.reserve(1 << 16, Output).is_none());
        drop((textures, input, target));
        let writers = budget.reserve(14 << 16, Output).unwrap();
        assert!(budget.reserve(1 << 16, Texture).is_none());
        assert!(budget.reserve(1 << 16, ComputeInput).is_none());
        assert!(budget.reserve(2 << 16, Output).is_some());
        drop(writers);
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
        // Nor are kept ones, with every mip (WRIG 09:09Z: a level's textures sat in system memory).
        let words = [0x0400_0000, 181 << 20 | 3 << 30, 63 | 255 << 14, 9 << 28 | 9 << 20 | 2 << 16 | 0xfac, 0, 2 << 4, 0, 0];
        let kept = LinearImagePlan::with_blocks(GfxLevel::Gfx12, GuestTexture::decode(words), Some(4), true).unwrap();
        assert!(kept.blocks && kept.bc.is_none() && cpu_never_reads(&kept, 0) && cpu_never_reads(&kept, 1));
    }
}
