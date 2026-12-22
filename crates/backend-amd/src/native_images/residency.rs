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

impl NativeImagePool {
    pub fn new(device: Arc<Device>, limit: u64) -> Self {
        Self {
            converter: Default::default(),
            retile: Default::default(),
            device, budget: Arc::new(Budget { limit, used: AtomicU64::new(0) }),
            in_flight: HashMap::new(),
        }
    }

    pub fn used(&self) -> u64 {
        self.budget.used.load(Ordering::Acquire)
    }

    // An optional staging allocation must not displace a resident image.
    // Only evict it when the conversion queue is idle.
    fn reserve_image(&self, bytes: u64) -> Option<Allocation> {
        self.budget.reserve(bytes).or_else(|| {
            let mut state = self.retile.try_lock().ok()?;
            if state.disabled { return None; }
            drop(state.staging.take()?);
            self.budget.reserve(bytes)
        })
    }

    /// The source bytes must be stable for the duration of the upload.
    pub fn upload(&self, plan: LinearImagePlan, guest: &[u8]) -> Result<Arc<NativeImage>, String> {
        // GpuBuf's GTT allocation granularity, including unused end padding.
        let bytes = plan.size().next_multiple_of(1 << 16);
        let allocation = self.reserve_image(bytes).ok_or("native image GTT budget")?;
        let mut image = plan.upload(&self.device, guest)?;
        assert_eq!(image.allocation_size(), bytes);
        image.allocation = Some(allocation);
        Ok(Arc::new(image))
    }

    /// Try only inside the contiguous guest read guard, after retiring prior
    /// writers. None keeps the plan intact for the CPU path and its full hash.
    pub fn try_gpu_upload(
        &self, vm: &crate::vm::VmManager, plan: &mut Option<LinearImagePlan>, guest: &[u8], before_read: impl FnOnce(),
    ) -> Result<Option<Arc<NativeImage>>, String> {
        use super::detile::{Axes, Converter};
        static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let min = *MIN.get_or_init(|| std::env::var("DS_NATIVE_GPU_DETILE_KIB").ok()
            .and_then(|s| s.parse::<u64>().ok()).unwrap_or(0).saturating_mul(1024));
        let Some(p) = plan.as_ref() else { return Ok(None) };
        let range = p.guest_range();
        if min == 0 || p.size() < min || guest.as_ptr() as u64 != range.start
            || guest.len() as u64 != range.end - range.start
        {
            return Ok(None);
        }
        let Some(axes) = Axes::new(p) else { return Ok(None) };
        let Some(converter) = self.converter.get_or_init(|| {
            Converter::new(&self.device).map_err(|e| eprintln!("native GPU detile unavailable: {e}"))
                .ok().map(std::sync::Mutex::new)
        }) else { return Ok(None) };
        let Ok(mut converter) = converter.try_lock() else { return Ok(None) };
        let allocation = self.reserve_image(p.size().next_multiple_of(1 << 16)).ok_or("native image GTT budget")?;
        let gfx = self.device.info.gfx.ok_or("image hardware level")?;
        let buffer = crate::queue::GpuBuf::new(&self.device, p.size(), false, false)?;
        let descriptor = p.descriptor(gfx, buffer.va, buffer.size).ok_or("native image allocation VA")?;
        before_read();
        if !converter.run(gfx, &axes, range.start, &buffer, Some((vm, guest.len() as u64)))? {
            return Ok(None);
        }
        Ok(Some(Arc::new(NativeImage { plan: plan.take().unwrap(), buffer, descriptor, allocation: Some(allocation), pages_seen: false.into() })))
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
        if bytes != range.end - range.start || bytes > 32 * 1024 * 1024 {
            return None;
        }
        let axes = super::detile::Axes::write_back(&image.plan, for_cpu)?;
        let gfx = self.device.info.gfx?;
        let mut state = self.retile.try_lock().ok()?;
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
                // Never publish, fall back or reuse staging after an uncertain fence.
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
