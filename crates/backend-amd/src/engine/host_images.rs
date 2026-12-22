//! Executable preparation for compute using the host image descriptor table.
//! The caller supplies a snapshot from the same guest program and launch, and
//! owns the external image leases, table allocation, and submission lifetime.

use super::{Access, NativeBackend, Placed, REENC_VERSION};
use crate::pm4::Dispatch;
use crate::program::{aco, store};
use crate::program::graphics::{RadvImageView, relocate_radv_image_view};
use crate::queue::{GpuBuf, ImportedBuf, ImportedSyncobj};
use gpu_backend::{QueueId, Ticket};
use std::os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::time::Duration;
use rdna::analysis::ResKind;
use rdna::reenc::{self, ComputeHostImageTableProof, ComputeLaunch, ComputePlan, DescriptorSnapshots, NativeGfx, Prepared};

/// Executable placement and entry ABI for one proved compute image-table plan.
/// It deliberately carries no image address: each dispatch supplies its own
/// freshly leased table, including the host VA relocations.
#[derive(Debug)]
pub struct HostComputeProgram {
    code_va: u64,
    vgprs: u32,
    launch: ComputeLaunch,
    host_rsrc2: u32,
    table_user_sgpr: u16,
    table_slots: usize,
    image_slots: Vec<usize>,
}

/// A currently leased, dedicated, non-DCC OPAQUE_FD image allocation and
/// the exact view descriptor for one compute plan resource index.
pub struct HostComputeImage<'a> {
    pub slot: usize,
    pub fd: BorrowedFd<'a>,
    pub size: u64,
    pub alignment: u64,
    pub descriptor: &'a [u8],
    pub allocation_descriptor: &'a [u8],
}

/// A retired native dispatch and the timeline point for the image handback.
pub struct HostComputeCompletion {
    pub ticket: Ticket,
    pub timeline: OwnedFd,
}

// prepare_compute_host_images has proved every MIMG resource and annotated
// its exact index*32 offset. Non-image resource slots have no MIMG use.
fn table_image_slots(kinds: impl Iterator<Item = ResKind>, table_slots: usize) -> Result<Vec<usize>, String> {
    let slots: Vec<_> = kinds.take(table_slots).enumerate()
        .filter_map(|(i, kind)| (kind == ResKind::Image).then_some(i)).collect();
    if slots.last().map(|i| i + 1) != Some(table_slots) {
        return Err("compute host image-table extent does not match its image resources".into());
    }
    Ok(slots)
}

fn validate_image_slots(expected: &[usize], actual: impl Iterator<Item = usize>, point: u64) -> Result<(), String> {
    if point == 0 || !expected.iter().copied().eq(actual) {
        return Err("compute image table has incomplete or misordered leases or release point".into());
    }
    Ok(())
}

impl HostComputeProgram {
    /// One 32-byte T# entry per plan resource index through the last image.
    pub fn table_slots(&self) -> usize {
        self.table_slots
    }

    /// The table slots that hold images, in resource order.
    pub fn image_slots(&self) -> &[usize] {
        &self.image_slots
    }

    /// Patch the final host dispatch after the caller has populated and
    /// retained its exact table and every image backing until retirement.
    /// The PM4 builder must receive the guest launch registers and user data
    /// from the same dispatch as the descriptor proof.
    pub fn bind_table(&self, dispatch: &mut Dispatch, table_va: u64, table_slots: usize) -> Result<(), String> {
        let user_count = ((self.launch.rsrc2 >> 1) & 31) as usize;
        let wave32 = dispatch.initiator & (1 << 15) != 0;
        if dispatch.code_va != self.launch.code_base || dispatch.rsrc1 != self.launch.rsrc1 || dispatch.rsrc2 != self.launch.rsrc2
            || dispatch.user.len() != user_count || wave32 != (self.launch.wave == 32) {
            return Err("host image-table launch no longer matches its preparation".into());
        }
        if table_va == 0 || table_va % 32 != 0 || table_slots != self.table_slots {
            return Err("host compute image table address or size does not match its preparation".into());
        }
        let slot = usize::from(self.table_user_sgpr);
        let expected_rsrc2 = (self.launch.rsrc2 & !0x3e) | ((slot as u32 + 2) << 1);
        if self.host_rsrc2 != expected_rsrc2 {
            return Err("host compute image table allocation does not match its entry ABI".into());
        }
        let alloc = crate::pm4::vgpr_blocks(self.vgprs, self.launch.wave);
        if slot < user_count || slot + 2 > 16 || alloc > 0x3f {
            return Err("host image-table entry exceeds compute allocation".into());
        }
        dispatch.user.resize(slot, 0);
        dispatch.user.extend([table_va as u32, (table_va >> 32) as u32]);
        dispatch.code_va = self.code_va;
        dispatch.rsrc1 = (dispatch.rsrc1 & !0x3f) | (dispatch.rsrc1 & 0x3f).max(alloc);
        dispatch.rsrc2 = self.host_rsrc2;
        Ok(())
    }
}

impl NativeBackend {
    /// The descriptor snapshots and static image proof are in the resource
    /// order of `ComputePlan::new(words, launch)`. Image ownership/read-write
    /// access and snapshot validity remain the caller's responsibility; this
    /// operation places executable code only and does not enqueue work.
    pub fn prepare_host_compute_program(&self, words: &[u32], launch: ComputeLaunch, descriptors: DescriptorSnapshots<'_>, proof: ComputeHostImageTableProof<'_>) -> Result<HostComputeProgram, String> {
        let host = if self.gfx.is_gfx12() { NativeGfx::Gfx12 } else { NativeGfx::Gfx11 };
        if launch.host != host {
            return Err("compute image-table proof was prepared for a different host generation".into());
        }
        // (Where a table program miss spends its time: the analysis, the re-encoding and listing,
        // and placement, which a store or shared code usually makes cheap.)
        let t0 = std::time::Instant::now();
        let plan = ComputePlan::new(words, launch).map_err(|e| e.0);
        super::time("table miss: plan", t0.elapsed());
        let plan = plan?;
        let t0 = std::time::Instant::now();
        let prepared = reenc::prepare_compute_host_images(&plan, descriptors, proof).map_err(|e| e.0);
        super::time("table miss: re-encode", t0.elapsed());
        let prepared = prepared?;
        self.finish_host_compute_program(words, launch, plan.resources().resources.iter().map(|r| r.kind), prepared)
    }

    /// `prepare_host_compute_program` after the re-encoding (`prepared`, of `words` at `launch`,
    /// whose plan has resources of `kinds`): its image slots and its placed code.
    pub(super) fn finish_host_compute_program(&self, words: &[u32], launch: ComputeLaunch, kinds: impl Iterator<Item = ResKind>, prepared: reenc::PreparedComputeHostImages) -> Result<HostComputeProgram, String> {
        let table_user_sgpr = prepared.table_user_sgpr;
        let host_rsrc2 = prepared.host_rsrc2;
        let table_slots = prepared.table_slots;
        let image_slots = table_image_slots(kinds, table_slots)?;
        // The listing carries native_cs_image_table, so ACO relocates the
        // hardware system inputs to their original guest positions before
        // executing the shader. Its lift must still use guest RSRC2.
        // The store key uses exact guest words and the generated listing,
        // including table offsets and original entry ABI. Never reuse a
        // program solely because its guest address matches.
        // `place` keeps the executable GpuBuf blocks on NativeBackend and
        // deduplicates their code bytes. Placed.access describes only linear
        // routing; it is neither part of the allocation nor used by this API.
        let t0 = std::time::Instant::now();
        let placed = self.place_compute_program(words, launch, prepared.prepared, Access::default());
        super::time("table miss: place", t0.elapsed());
        let placed = placed?;
        Ok(HostComputeProgram { code_va: placed.va, vgprs: placed.vgprs, launch, host_rsrc2, table_user_sgpr, table_slots, image_slots })
    }

    /// Submit a direct compute dispatch to a drained native lane. The caller
    /// holds mapping exclusion, the exact descriptor/launch snapshot, all image
    /// leases, and resource ordering from the Vulkan release through handback.
    /// `ready` is that release's opaque timeline fd and already-completed point.
    /// A refusal leaves
    /// the lease with the caller; a successful result is safe to hand back.
    /// Once the queue point has been published, any failure stops the run.
    pub fn submit_host_compute_sync(&self, q: QueueId, program: &HostComputeProgram, mut dispatch: Dispatch, images: &[HostComputeImage<'_>], ready: (BorrowedFd<'_>, u64)) -> Result<HostComputeCompletion, String> {
        validate_image_slots(&program.image_slots, images.iter().map(|image| image.slot), ready.1)?;
        let mut table = vec![[0u32; 8]; program.table_slots];
        let mut imports = Vec::with_capacity(images.len());
        for (&slot, image) in program.image_slots.iter().zip(images) {
            let backing = ImportedBuf::import(&self.dev, image.fd.as_raw_fd())?;
            if backing.size != image.size {
                return Err("compute image backing size changed".into());
            }
            table[slot] = relocate_radv_image_view(self.gfx, RadvImageView {
                descriptor: image.descriptor,
                allocation_descriptor: image.allocation_descriptor,
                va: backing.va,
                size: backing.size,
                alignment: image.alignment,
            }).ok_or("compute image view relocation refused")?;
            imports.push(backing);
        }
        let data: Vec<u8> = table.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
        let label = data.len() as u64;
        let memory = GpuBuf::shader_data(&self.dev, label + 8, false)?;
        memory.write(0, &data);
        memory.write(label, &[0; 8]);
        program.bind_table(&mut dispatch, memory.va, table.len())?;
        let wait = ImportedSyncobj::import(&self.dev, ready.0.as_raw_fd())?;
        let lane = self.lane(q);
        // Acquire the owned fd before publication, so fd export failure cannot
        // make a completed native dispatch look like an ordinary refusal.
        let timeline = unsafe { OwnedFd::from_raw_fd(self.queues.export_fd(lane)?) };
        let mut extra: Vec<u32> = imports.iter().map(|b| b.kms).collect();
        extra.sort_unstable();
        extra.dedup();
        let ticket = match self.queues.submit_image_dispatch(lane, &dispatch, &extra, &[(wait.handle, ready.1)], memory.va + label)? {
            Ok(ticket) => ticket,
            Err(e) => {
                // A NativeHost implementation may unwind instead of exiting.
                // Keep every GPU-referenced local alive on unknown retirement.
                std::mem::forget((memory, imports, wait));
                self.refuse(&format!("native image compute submit failed: {e:?}"));
            }
        };
        match self.queues.wait(ticket, Duration::from_secs(5)) {
            Ok(true) if self.queues.device_lost().is_none() && memory.read_u64(label) == 1 => {},
            result => {
                std::mem::forget((memory, imports, wait));
                self.refuse(&format!("native image compute retirement failed: {result:?}"));
            }
        }
        self.lists.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.dispatches.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(HostComputeCompletion { ticket: Ticket { queue: q, seq: ticket.seq }, timeline })
    }

    /// Shared persistent-store lookup and physical placement for both linear
    /// and host image-table compute programs. The ACO entry ABI always uses
    /// the *guest* RSRC2; the host allocation gets patched at dispatch time.
    pub(super) fn place_compute_program(&self, words: &[u32], launch: ComputeLaunch, prepared: Prepared, access: Access) -> Result<Placed, String> {
        let key = store::Key {
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            code_base: launch.code_base,
            rsrc1: launch.rsrc1,
            rsrc2: launch.rsrc2,
            common_words: prepared.common_words,
            listing: prepared.listing,
            decoder: prepared.decoder_id.to_owned(),
            stage: store::Stage::Compute,
            wave: launch.wave,
            gfx: aco::gfx_number(self.gfx),
            reenc: REENC_VERSION,
            bridge: self.bridge.build_id.clone(),
            flags: aco::COMPUTE_ABI,
            extra: Vec::new(),
        };
        if let Some(why) = self.store.quarantined(&key) {
            return Err(format!("quarantined: {why}"));
        }
        let key_id = key.id();
        {
            let mut code = self.code.lock().unwrap();
            if let Some(&(va, vgprs)) = code.by_key.get(&key_id) {
                code.stats[0] += 1;
                code.stats[6] += 1;
                return Ok(Placed { va, vgprs, access });
            }
        }
        let mut lifted_now = false;
        let (lifted, _, _) = self.store.get_or_lift(&key, || {
            lifted_now = true;
            let lifted = self.bridge.lift_wave(self.gfx, launch.wave, &key.listing, Some(launch.rsrc2), 0);
            // DS_NATIVE_DUMP_REFUSED=<dir>: the listing of each refused lift, once per listing.
            if let (Err(e), Ok(dir)) = (&lifted, std::env::var("DS_NATIVE_DUMP_REFUSED")) {
                let name = format!("{dir}/{:016x}.s", super::native_table::fast_hash(key.listing.as_bytes()));
                if !std::path::Path::new(&name).exists() {
                    let _ = std::fs::write(&name, format!("; {e}\n; rsrc2 {:#x}\n{}", launch.rsrc2, key.listing));
                }
            }
            lifted
        })?;
        {
            let mut code = self.code.lock().unwrap();
            code.stats[0] += 1;
            code.stats[if lifted_now { 1 } else { 2 }] += 1;
        }
        let placed = self.place(&lifted, access)?;
        crate::watchdog::note_program(placed.va, || format!("compute guest {:#x}", launch.code_base));
        crate::watchdog::note_program_code(placed.va, words);
        self.code.lock().unwrap().by_key.insert(key_id, (placed.va, placed.vgprs));
        Ok(placed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_image_table_sparse_slot_validation() {
        let kinds = [ResKind::Buffer, ResKind::Image, ResKind::Sampler, ResKind::Image, ResKind::Global];
        let slots = table_image_slots(kinds.into_iter(), 4).unwrap();
        assert_eq!(slots, [1, 3]);
        assert!(table_image_slots(kinds.into_iter(), 3).is_err());
        assert!(validate_image_slots(&slots, [1, 3].into_iter(), 1).is_ok());
        assert!(validate_image_slots(&slots, [1, 3].into_iter(), 0).is_err());
        assert!(validate_image_slots(&slots, [3, 1].into_iter(), 1).is_err());
        assert!(validate_image_slots(&slots, [1].into_iter(), 1).is_err());
        assert!(validate_image_slots(&slots, [1, 3, 3].into_iter(), 1).is_err());
    }

    #[test]
    fn compute_image_table_binding_preserves_guest_user_data() {
        let launch = ComputeLaunch { code_base: 0x300000000, rsrc1: 0x402c0083, rsrc2: 0x986, wave: 64, host: NativeGfx::Gfx11 };
        let program = HostComputeProgram { code_va: 0x100000, vgprs: 19, launch, host_rsrc2: 0x98c, table_user_sgpr: 4, table_slots: 2, image_slots: vec![0, 1] };
        let guest = Dispatch { code_va: launch.code_base, rsrc1: launch.rsrc1, rsrc2: launch.rsrc2, rsrc3: 0, threads: [8,8,1], groups: [20,12,1], tmpring: 0, user: vec![11,22,33], initiator: 0x41 };
        let mut dispatch = guest.clone();
        assert!(program.bind_table(&mut dispatch, 0x1234567800, 1).is_err());
        assert_eq!(dispatch.user, guest.user);
        dispatch.code_va = 0x200000;
        assert!(program.bind_table(&mut dispatch, 0x1234567800, 2).is_err());
        dispatch.code_va = guest.code_va;
        program.bind_table(&mut dispatch, 0x1234567800, 2).unwrap();
        assert_eq!(dispatch.code_va, 0x100000);
        assert_eq!(dispatch.rsrc1, 0x402c0084);
        assert_eq!(dispatch.rsrc2, 0x98c);
        assert_eq!(dispatch.user, [11,22,33,0,0x34567800,0x12]);
        assert_eq!(dispatch.threads, guest.threads);
        assert_eq!(dispatch.groups, guest.groups);
    }

    #[test]
    fn zero_vgprs_keep_the_guest_compute_allocation() {
        for host in [NativeGfx::Gfx11, NativeGfx::Gfx12] {
            for wave in [32, 64] {
                for rsrc1 in [0x402c0080, 0x402c0083] {
                    let launch = ComputeLaunch { code_base: 0x300000000, rsrc1, rsrc2: 0x984, wave, host };
                    let program = HostComputeProgram {
                        code_va: 0x100000, vgprs: 0, launch, host_rsrc2: 0x988,
                        table_user_sgpr: 2, table_slots: 2, image_slots: vec![0, 1],
                    };
                    let mut dispatch = Dispatch {
                        code_va: launch.code_base, rsrc1, rsrc2: launch.rsrc2, rsrc3: 0,
                        threads: [8, 8, 1], groups: [20, 12, 1], tmpring: 0, user: vec![11, 22],
                        initiator: if wave == 32 { 0x8041 } else { 0x41 },
                    };
                    program.bind_table(&mut dispatch, 0x200000, 2).unwrap();
                    assert_eq!(dispatch.rsrc1, rsrc1);
                }
            }
        }
    }

    #[test]
    fn compute_image_table_wave32_and_invalid_bindings() {
        let launch = ComputeLaunch { code_base: 0x300000000, rsrc1: 0x402c0081, rsrc2: 0x984, wave: 32, host: NativeGfx::Gfx12 };
        let mut program = HostComputeProgram { code_va: 0x100000, vgprs: 17, launch, host_rsrc2: 0x988, table_user_sgpr: 2, table_slots: 2, image_slots: vec![0, 1] };
        let guest = Dispatch { code_va: launch.code_base, rsrc1: launch.rsrc1, rsrc2: launch.rsrc2, rsrc3: 0, threads: [8,8,1], groups: [20,12,1], tmpring: 0, user: vec![11,22], initiator: 0x8041 };
        let mut dispatch = guest.clone();
        assert!(program.bind_table(&mut dispatch, 0, 2).is_err());
        assert!(program.bind_table(&mut dispatch, 0x1234567804, 2).is_err());
        dispatch.user.pop();
        assert!(program.bind_table(&mut dispatch, 0x1234567800, 2).is_err());
        dispatch = guest.clone();
        program.host_rsrc2 = 0x984;
        assert!(program.bind_table(&mut dispatch, 0x1234567800, 2).is_err());
        assert_eq!(dispatch.user, guest.user);
        assert_eq!(dispatch.rsrc2, guest.rsrc2);
        program.host_rsrc2 = 0x988;
        program.bind_table(&mut dispatch, 0x1234567800, 2).unwrap();
        assert_eq!(dispatch.rsrc1, 0x402c0082);
        assert_eq!(dispatch.rsrc2, 0x988);
        assert_eq!(dispatch.user, [11,22,0x34567800,0x12]);
    }
}
