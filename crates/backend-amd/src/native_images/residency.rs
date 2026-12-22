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
    local: Arc<Budget>,
    budget: Arc<Budget>,
    in_flight: HashMap<u64, (Arc<NativeImage>, TicketSet)>,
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

fn local_limit(dedicated: bool, requested_mib: u64, total: u64) -> u64 {
    if dedicated { requested_mib.min(1024).saturating_mul(1 << 20).min(total) } else { 0 }
}

impl NativeImagePool {
    pub fn new(device: Arc<Device>, limit: u64) -> Self {
        let mib = std::env::var("DS_NATIVE_CPU_SHADOW_VRAM_MIB").ok()
            .and_then(|s| s.parse().ok()).unwrap_or(0);
        let cap = local_limit(device.info.has_dedicated_vram, mib, limit);
        Self {
            local: Arc::new(Budget { limit: cap, used: AtomicU64::new(0) }),
            device, budget: Arc::new(Budget { limit, used: AtomicU64::new(0) }),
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
        // Charge both the normal pool and its local subset until the last
        // GPU keep retires. Allocation or mapping failure refunds the subset.
        let local = if self.local.limit > 0 {
            self.local.reserve(bytes).and_then(|charge| {
                crate::queue::GpuBuf::vram_cpu_visible(&self.device, bytes, false)
                    .ok().map(|buffer| (buffer, charge))
            })
        } else { None };
        let mut image = if let Some((buffer, charge)) = local {
            let gfx = self.device.info.gfx.ok_or("image hardware level")?;
            let descriptor = plan.descriptor(gfx, buffer.va, buffer.size).ok_or("native image allocation VA")?;
            let start = std::time::Instant::now();
            super::with_staging(plan.size() as usize, |host| {
                plan.copy_into(guest, host)?;
                buffer.write(0, host);
                Ok(())
            })?;
            crate::engine::time("shadow: CPU upload to VRAM", start.elapsed());
            NativeImage { plan, buffer, descriptor, allocation: None, local: Some(charge), pages_seen: false.into() }
        } else {
            if self.local.limit != 0 {
                crate::engine::time("shadow: CPU VRAM fallback", std::time::Duration::ZERO);
            }
            plan.upload(&self.device, guest)?
        };
        if self.local.limit > 0 && bytes >= 1 << 20 {
            static COUNT: AtomicU64 = AtomicU64::new(0);
            if COUNT.fetch_add(1, Ordering::Relaxed) < 192 {
                eprintln!("native shadow placement: guest {:#x} bytes {bytes} requested {} va {:#x} charged {}/{}",
                    image.guest_range().start, if image.local.is_some() { "VRAM" } else { "GTT" },
                    image.buffer.va, self.local.used.load(Ordering::Acquire), self.local.limit);
            }
        }
        assert_eq!(image.allocation_size(), bytes);
        image.allocation = Some(allocation);
        Ok(Arc::new(image))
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
    fn local_placement_is_opt_in_bounded_and_refundable() {
        assert_eq!(local_limit(false, 512, 3 << 30), 0);
        assert_eq!(local_limit(true, 0, 3 << 30), 0);
        assert_eq!(local_limit(true, u64::MAX, 3 << 30), 1 << 30);
        assert_eq!(local_limit(true, 512, 3 << 30), 512 << 20);
        let budget = Arc::new(Budget { limit: local_limit(true, 512, 1 << 16), used: AtomicU64::new(0) });
        let live = budget.reserve(1 << 16).unwrap();
        assert!(budget.reserve(1 << 16).is_none());
        drop(live);
        assert!(budget.reserve(1 << 16).is_some());
    }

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
