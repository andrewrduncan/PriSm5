//! The native backend behind `gpu_backend::Backend` (ARCH-SPEC M7; DESIGN.md §5, §6).
//!
//! Work lists from the front end become host PM4 on backend-amd's own queues (`submit::Queues`):
//! compute dispatches with their programs re-encoded and lifted through the ACO bridge, labels,
//! waits, memory writes, barriers and completion items. Guest memory is the GPU's memory: the VM
//! manager maps it at the guest addresses, so a label the GPU writes is in guest memory when its
//! ticket completes and nothing is ever copied back (`make_current`, `host_wrote` do nothing).
//!
//! Until M7a there is one backend per process (ARCH-SPEC §13). Work the native path cannot run (a
//! draw, an indirect dispatch, a program the re-encoder or the bridge refuses) is not run another
//! way: the backend refuses, once, through `NativeHost::refuse`, which stops the run with the
//! reason. The program store keeps the refused program's reason (quarantine), so the runtime can
//! choose Vulkan at the next start.
use crate::device::{Device, GfxLevel};
use crate::pm4::{Cmp, Dispatch};
use crate::program::{aco, store};
use crate::queue::{Engine, GpuBuf};
use crate::submit::{self, Entry, Item, Queues, When};
use crate::sync::{self, MAX_QUEUES};
use crate::vm::kernel::SectionFiles;
use crate::vm::table::Section;
use crate::vm::VmManager;
use gpu_backend::*;
use guest_gpu::ir::{Dispatch as GuestDispatch, Frame, Memory, Op, Release, Sync as GuestSync};
use guest_gpu::pm4::DispatchIndirectAddress;
use guest_gpu::registers::Bank;
use rdna::analysis::{Prov, Ptr, ResKind};
use rdna::reenc::{self, ComputeLaunch, ComputePlan, DescriptorSnapshots, Descriptors, NativeGfx};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

/// What the backend needs from the process it runs in.
pub trait NativeHost: Send + Sync {
    /// A guest dword (None: not mapped readable).
    fn read_u32(&self, va: u64) -> Option<u32>;
    /// Runs `f` with a dword reader over guest memory that stays valid for the whole call (one
    /// lock for many reads). The reader returns None for what is not mapped readable.
    fn read_with(&self, f: &mut dyn FnMut(&dyn Fn(u64) -> Option<u32>)) {
        f(&|va| self.read_u32(va))
    }
    /// The guest program at `code_base`, to its end.
    fn program(&self, code_base: u64) -> Option<Arc<[u32]>>;
    /// Shows a display buffer the GPU has finished writing (Vulkan's present).
    fn present(&self, flip: &FlipItem) -> PresentResult;
    fn budget(&self) -> MemBudget;
    /// Stops the run: the title needs something the native backend does not do.
    fn refuse(&self, reason: &str) -> !;
}

/// Shader-bank indices (register address - 0xB000) / 4 of the compute registers.
mod sh {
    const fn at(addr: u32) -> usize {
        ((addr - 0xB000) / 4) as usize
    }
    pub const NUM_THREAD_X: usize = at(0xB81C);
    pub const PGM_LO: usize = at(0xB830);
    pub const PGM_RSRC1: usize = at(0xB848);
    pub const PGM_RSRC2: usize = at(0xB84C);
    pub const USER_DATA_0: usize = at(0xB900);
}

const REENC_VERSION: u32 = 1;
/// Compute lanes besides the graphics one.
const COMPUTE_LANES: usize = 8;
const CODE_BLOCK: u64 = 4 << 20;
/// Tail padding after a placed program (instruction prefetch past the end).
const CODE_PAD: u64 = 8 << 10;

/// The guest ranges a dispatch reads and writes (ARCH-SPEC §15 (2)), from its buffers'
/// descriptors and its global bases' constant extents; a set is None when the program reaches
/// memory through something whose extent is not declared (an image, a raw pointer, a V# only
/// known in part). The program's descriptors are part of its id, so they are its dispatch's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Access {
    pub reads: Option<Vec<(u64, u64)>>,
    pub writes: Option<Vec<(u64, u64)>>,
}

impl Access {
    /// Adds `other`'s ranges (an unknown set stays unknown).
    pub fn add(&mut self, other: &Access) {
        for (mine, theirs) in [(&mut self.reads, &other.reads), (&mut self.writes, &other.writes)] {
            match (mine.as_mut(), theirs) {
                (Some(m), Some(t)) => m.extend_from_slice(t),
                _ => *mine = None,
            }
        }
    }
}

struct PlanInfo {
    words: Arc<[u32]>,
    resources: Vec<rdna::analysis::Resource>,
}

struct Placed {
    va: u64,
    vgprs: u32,
    /// What the dispatch reads and writes of guest memory.
    access: Access,
}

/// Lifted programs in executable memory, by guest program and descriptor snapshot.
#[derive(Default)]
struct Code {
    blocks: Vec<GpuBuf>,
    used: u64,
    programs: HashMap<u64, Result<Arc<Placed>, String>>,
    /// Programs' words and resources by (code base, RSRC1, RSRC2, wave): the analysis is done once.
    plans: HashMap<(u64, u32, u32, u8), Result<Arc<PlanInfo>, String>>,
    /// Placed host code by its bytes' hash: programs that differ only in what their descriptors
    /// say (not in their code) share one copy.
    placed: HashMap<u64, Vec<(Arc<[u32]>, u64)>>,
    /// [new program ids, lifted (store misses), store hits, placements shared, us preparing
    /// new program ids, us of it in reenc::prepare, already placed by store key]
    stats: [u64; 7],
    /// Placed code by store key id (the host program a key lifts to), so a new program id
    /// whose key is known needs no store read: (va, VGPRs).
    by_key: HashMap<String, (u64, u32)>,
}

pub struct NativeBackend {
    caps: Caps,
    dev: Arc<Device>,
    gfx: GfxLevel,
    bridge: &'static aco::Bridge,
    store: store::Store,
    queues: Queues,
    /// Other APIs' timelines imported for GPU-side waits.
    imported: Mutex<Vec<crate::queue::ImportedSyncobj>>,
    host: Arc<dyn NativeHost>,
    /// Guest queue -> lane, in order of first use (lane 0 is graphics).
    lanes: Mutex<Vec<QueueId>>,
    sink: Arc<SinkAdapter>,
    code: Mutex<Code>,
    refused: OnceLock<String>,
    /// What happened to the work in flight at the refusal.
    drained: OnceLock<String>,
    lists: AtomicU64,
    dispatches: AtomicU64,
}

/// Lane numbers back to guest queues for the front end's sink.
struct SinkAdapter {
    lanes: RwLock<Vec<QueueId>>,
    sink: RwLock<Option<Arc<dyn CompletionSink>>>,
}

impl submit::CompletionSink for SinkAdapter {
    fn reached(&self, q: sync::QueueId, item_seq: u64) {
        let queue = self.lanes.read().unwrap().get(q.0 as usize).copied();
        if let (Some(queue), Some(sink)) = (queue, self.sink.read().unwrap().clone()) {
            sink.reached(queue, item_seq);
        }
    }
}

/// Section numbers as the VM manager knows them.
pub fn section(b: Backing) -> Section {
    Section(match b {
        Backing::Direct => 0,
        Backing::Anonymous => 1,
    })
}

impl NativeBackend {
    /// Opens the native backend on the AMD device RADV holds (`render_minor`), with guest memory
    /// `guest` (start, end). Fails with the reason when this host cannot run it: not an admitted
    /// gfx level, no ACO bridge, the bridge's self-test, the VM reservation.
    pub fn open(render_minor: i64, files: Arc<dyn SectionFiles>, guest: (u64, u64), host: Arc<dyn NativeHost>) -> Result<NativeBackend, String> {
        let dev = Arc::new(Device::open(render_minor)?);
        let gfx = dev.info.gfx.filter(|g| g.admitted()).ok_or_else(|| format!("host gfx level {:?} is not admitted", dev.info.gfx))?;
        if !matches!(gfx, GfxLevel::Gfx11 | GfxLevel::Gfx11_5 | GfxLevel::Gfx12) {
            return Err(format!("native programs need gfx11 or gfx12, the host is {gfx:?}"));
        }
        let bridge = aco::bridge().map_err(|e| format!("ACO bridge: {e}"))?;
        bridge.self_test(gfx).map_err(|e| format!("ACO bridge self-test: {e}"))?;
        let vm = Arc::new(VmManager::new(dev.clone(), files, guest)?);
        let rings = dev.info.compute_rings.max(1);
        let mut engines = vec![Engine::Gfx];
        engines.extend((0..COMPUTE_LANES as u32).map(|i| Engine::Compute { ring: i % rings }));
        let queues = Queues::new(&dev, vm, &engines)?;
        let sink = Arc::new(SinkAdapter { lanes: RwLock::new(vec![QueueId(0)]), sink: RwLock::new(None) });
        queues.set_sink(sink.clone());
        let reader = host.clone();
        queues.set_guest_reader(Arc::new(move |va| reader.read_u32(va)));
        let caps = Caps {
            backend: BackendKind::Native,
            device: format!("{:?} (device {:#06x})", gfx, dev.info.device_id),
            gfx_level: Some(aco::gfx_number(gfx)),
            profile: "amd".into(),
            available: true,
            work_lists: true,
        };
        Ok(NativeBackend {
            caps,
            dev,
            gfx,
            bridge,
            store: store::Store::open(store::Store::default_dir()),
            queues,
            imported: Mutex::new(Vec::new()),
            host,
            lanes: Mutex::new(vec![QueueId(0)]),
            sink,
            code: Mutex::new(Code::default()),
            refused: OnceLock::new(),
            drained: OnceLock::new(),
            lists: AtomicU64::new(0),
            dispatches: AtomicU64::new(0),
        })
    }

    /// The lane of a guest queue: graphics is lane 0, each compute queue gets the next lane.
    fn lane(&self, q: QueueId) -> sync::QueueId {
        let mut lanes = self.lanes.lock().unwrap();
        if let Some(i) = lanes.iter().position(|&l| l == q) {
            return sync::QueueId(i as u8);
        }
        if lanes.len() > COMPUTE_LANES || lanes.len() >= MAX_QUEUES {
            drop(lanes);
            self.refuse(&format!("more than {COMPUTE_LANES} guest compute queues"));
        }
        lanes.push(q);
        *self.sink.lanes.write().unwrap() = lanes.clone();
        sync::QueueId(lanes.len() as u8 - 1)
    }

    fn known_lane(&self, q: QueueId) -> Option<sync::QueueId> {
        self.lanes.lock().unwrap().iter().position(|&l| l == q).map(|i| sync::QueueId(i as u8))
    }

    /// The first refusal stops the run; a queue refusing meanwhile waits for that.
    fn refuse(&self, reason: &str) -> ! {
        if self.refused.set(reason.to_owned()).is_err() {
            loop {
                std::thread::park();
            }
        }
        // Work already submitted finishes first (or is reported stuck): nothing is left running
        // on the GPU over guest memory the exit tears down.
        let t0 = Instant::now();
        let submitted = self.queues.submitted();
        for i in 0..self.lanes.lock().unwrap().len() {
            let lane = sync::QueueId(i as u8);
            let seq = submitted.seq(lane);
            if seq > 0 {
                let left = Duration::from_secs(2).saturating_sub(t0.elapsed());
                let _ = self.queues.wait(sync::Ticket { queue: lane, seq }, left);
            }
        }
        let completed = self.queues.completed();
        let stuck: Vec<String> = (0..MAX_QUEUES as u8)
            .map(sync::QueueId)
            .filter(|&l| submitted.seq(l) > completed.seq(l).max(self.queues.point(l)))
            .map(|l| format!("lane {} ({} of {})", l.0, self.queues.point(l), submitted.seq(l)))
            .collect();
        let _ = self.drained.set(if stuck.is_empty() {
            format!("all submitted work completed ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3)
        } else {
            format!("work still running after 2 s on {}", stuck.join(", "))
        });
        self.host.refuse(reason)
    }

    /// A mapping made before the backend existed (the runtime's snapshot at selection).
    pub fn map_existing(&self, start: u64, size: u64, backing: Backing, offset: u64) {
        self.queues.vm().mapped(start, size, Some((section(backing), offset)), || sync::TicketSet::EMPTY);
    }

    fn submitted(&self) -> sync::TicketSet {
        self.queues.submitted()
    }

    /// The host program for the dispatch, placed in executable memory.
    fn program(&self, code_base: u64, rsrc1: u32, rsrc2: u32, wave: u8, user: &[u32]) -> Result<Arc<Placed>, String> {
        let host = if self.gfx.is_gfx12() { NativeGfx::Gfx12 } else { NativeGfx::Gfx11 };
        let launch = ComputeLaunch { code_base, rsrc1, rsrc2, wave, host };
        let info = {
            let cached = self.code.lock().unwrap().plans.get(&(code_base, rsrc1, rsrc2, wave)).cloned();
            match cached {
                Some(i) => i?,
                None => {
                    let info = self
                        .host
                        .program(code_base)
                        .ok_or_else(|| format!("compute program at {code_base:#x} is not readable"))
                        .and_then(|words| {
                            let resources = ComputePlan::new(&words, launch).map_err(|e| e.0)?.resources().resources.clone();
                            Ok(Arc::new(PlanInfo { words, resources }))
                        });
                    self.code.lock().unwrap().plans.insert((code_base, rsrc1, rsrc2, wave), info.clone());
                    info?
                }
            }
        };
        let words = &info.words;
        let resources = &info.resources;
        // Descriptor snapshots from the dispatch's user data and guest memory, now (one lock).
        let mut descriptors: Vec<Option<Vec<u32>>> = Vec::with_capacity(resources.len());
        self.host.read_with(&mut |read| {
            descriptors.extend(resources.iter().map(|r| r.dwords.iter().map(|p| word(read, p, user, code_base)).collect::<Option<Vec<u32>>>()));
        });
        let (mut buffers, mut samplers, mut images) = (vec![None; resources.len()], vec![None; resources.len()], vec![None; resources.len()]);
        let mut h = Fnv::new();
        h.add(&[code_base as u32, (code_base >> 32) as u32, rsrc1, rsrc2, wave as u32]);
        let snapshot = descriptors.clone();
        for (i, (r, d)) in resources.iter().zip(descriptors).enumerate() {
            let Some(d) = d else { continue };
            h.add(&[i as u32]);
            h.add(&d);
            match r.kind {
                ResKind::Buffer => buffers[i] = d.try_into().ok(),
                ResKind::Sampler => samplers[i] = d.try_into().ok(),
                ResKind::Image => images[i] = d.try_into().ok(),
                _ => {}
            }
        }
        let id = h.0;
        if let Some(p) = self.code.lock().unwrap().programs.get(&id) {
            return p.clone();
        }
        let t_new = std::time::Instant::now();
        let access = access(resources, &snapshot);
        let plan = ComputePlan::new(words, launch).map_err(|e| e.0)?;
        let t_prep = std::time::Instant::now();
        let prepared = reenc::prepare(&plan, Descriptors::Guest(DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() })).map_err(|e| e.0);
        self.code.lock().unwrap().stats[5] += t_prep.elapsed().as_micros() as u64;
        let placed = prepared.and_then(|prepared| {
            let key = store::Key {
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
                code_base,
                rsrc1,
                rsrc2,
                common_words: prepared.common_words,
                listing: prepared.listing,
                decoder: prepared.decoder_id.to_owned(),
                stage: store::Stage::Compute,
                wave,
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
                let mut c = self.code.lock().unwrap();
                if let Some(&(va, vgprs)) = c.by_key.get(&key_id) {
                    c.stats[0] += 1;
                    c.stats[6] += 1;
                    return Ok(Placed { va, vgprs, access });
                }
            }
            let mut lifted_now = false;
            let (lifted, _, _) = self.store.get_or_lift(&key, || {
                lifted_now = true;
                self.bridge.lift_wave(self.gfx, wave, &key.listing, Some(rsrc2), 0)
            })?;
            {
                let mut c = self.code.lock().unwrap();
                c.stats[0] += 1;
                c.stats[if lifted_now { 1 } else { 2 }] += 1;
            }
            let placed = self.place(&lifted, access)?;
            self.code.lock().unwrap().by_key.insert(key_id, (placed.va, placed.vgprs));
            Ok(placed)
        });
        let placed = placed.map(Arc::new);
        let mut c = self.code.lock().unwrap();
        c.stats[4] += t_new.elapsed().as_micros() as u64;
        c.programs.insert(id, placed.clone());
        drop(c);
        placed
    }

    fn place(&self, lifted: &aco::Lifted, access: Access) -> Result<Placed, String> {
        let bytes: Vec<u8> = lifted.code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let need = (bytes.len() as u64 + CODE_PAD).next_multiple_of(256);
        if need > CODE_BLOCK {
            return Err(format!("program of {} bytes is larger than a code block", bytes.len()));
        }
        let mut h = Fnv::new();
        h.add(&lifted.code);
        let hash = h.0;
        let mut code = self.code.lock().unwrap();
        if let Some(&(_, va)) = code.placed.get(&hash).and_then(|v| v.iter().find(|(c, _)| **c == *lifted.code)) {
            code.stats[3] += 1;
            return Ok(Placed { va, vgprs: lifted.vgprs.max(1), access });
        }
        if code.blocks.is_empty() || code.used + need > CODE_BLOCK {
            code.blocks.push(GpuBuf::shader_data(&self.dev, CODE_BLOCK, true)?);
            code.used = 0;
        }
        let at = code.used;
        code.used += need;
        let block = code.blocks.last().unwrap();
        block.write(at, &bytes);
        let va = block.va + at;
        code.placed.entry(hash).or_default().push((lifted.code.as_slice().into(), va));
        Ok(Placed { va, vgprs: lifted.vgprs.max(1), access })
    }

    /// The list's work as backend-amd items, or why the native path cannot run it.
    fn translate(&self, lane: sync::QueueId, list: &WorkList, access: &mut Access) -> Result<Vec<Entry>, String> {
        let items: HashMap<u32, u64> = list.items().iter().copied().collect();
        let mut out = Vec::with_capacity(list.work().len());
        for (index, work) in list.work().iter().enumerate() {
            let item = items.get(&(index as u32)).copied();
            let at = work.node.source.address;
            let entry = |item: Item| Entry { item_seq: 0, item };
            match work.node.op {
                Op::State(_) | Op::Marker(_) | Op::Nop | Op::Sync(GuestSync::PfpSyncMe) => {}
                Op::Frame(Frame::WaitSafe { .. } | Frame::Workload) => {}
                Op::Control(guest_gpu::ir::Control::Rewind { .. }) => {}
                Op::Frame(Frame::Flip { .. }) => {
                    if let Some(seq) = item {
                        out.push(Entry { item_seq: seq, item: Item::Notify });
                    }
                }
                Op::Sync(GuestSync::Event { counters: None, .. } | GuestSync::Acquire { .. }) => out.push(entry(Item::Barrier)),
                Op::Release(r) => self.release(&mut out, r, item, at)?,
                Op::Wait(w) => {
                    // A memory wait in a list was found satisfied before the list was sealed
                    // (`walk`): on the GPU it passes at once; it stays as the ordering point.
                    if !w.at.compares_memory() {
                        return Err(format!("{at:#x}: register wait"));
                    }
                    let (reference, mask) = narrow(w.at.wide, w.test.reference, w.test.mask).ok_or_else(|| format!("{at:#x}: 64-bit wait beyond the low dword"))?;
                    let cmp = cmp(w.test.function).ok_or_else(|| format!("{at:#x}: wait function {}", w.test.function))?;
                    let high = w.at.wide && w.test.mask & 0xffff_ffff == 0;
                    let addr = w.at.address + if high { 4 } else { 0 };
                    out.push(entry(Item::LabelWait { va: addr, reference, mask, cmp, writer: Some(sync::Ticket { queue: lane, seq: 0 }) }));
                }
                Op::Memory(Memory::Write { destination: 1 | 2 | 5, fixed_address: false, address, .. }) => {
                    out.push(entry(Item::WriteData { va: address, data: list.body(work).to_vec() }));
                }
                Op::Dispatch(d @ (GuestDispatch::Direct { .. } | GuestDispatch::Indirect { .. })) => {
                    let r = |i: usize| list.register(work.state, Bank::Shader, i);
                    let (p, rsrc1, rsrc2, wave, user) = self.dispatch_program(list, index)?;
                    access.add(&p.access);
                    let granule = if wave == 32 { 8 } else { 4 };
                    let (groups, initiator, args) = match d {
                        GuestDispatch::Direct { groups, initiator } => (groups, initiator, None),
                        GuestDispatch::Indirect { arguments, initiator } => {
                            let args = indirect_args(list, work.state, arguments);
                            access.add(&Access { reads: Some(vec![(args, 12)]), writes: Some(Vec::new()) });
                            ([0; 3], initiator, Some(args))
                        }
                    };
                    let d = Dispatch {
                        code_va: p.va,
                        rsrc1: (rsrc1 & !0x3f) | ((rsrc1 & 0x3f).max((p.vgprs - 1) / granule)),
                        rsrc2,
                        rsrc3: 0,
                        threads: [r(sh::NUM_THREAD_X), r(sh::NUM_THREAD_X + 1), r(sh::NUM_THREAD_X + 2)],
                        groups,
                        tmpring: 0,
                        user,
                        initiator,
                    };
                    out.push(entry(match args {
                        None => Item::Dispatch(d),
                        Some(args) => Item::DispatchIndirect { d, args },
                    }));
                    self.dispatches.fetch_add(1, Ordering::Relaxed);
                }
                op => return Err(format!("{at:#x}: {}", unsupported(&op))),
            }
        }
        Ok(out)
    }

    /// The placed program of dispatch `index` of `list` and its launch registers.
    fn dispatch_program(&self, list: &WorkList, index: usize) -> Result<(Arc<Placed>, u32, u32, u8, Vec<u32>), String> {
        let work = &list.work()[index];
        let at = work.node.source.address;
        let (Op::Dispatch(GuestDispatch::Direct { initiator, .. }) | Op::Dispatch(GuestDispatch::Indirect { initiator, .. })) = work.node.op else { return Err(format!("{at:#x}: not a dispatch")) };
        let r = |i: usize| list.register(work.state, Bank::Shader, i);
        let code_base = (r(sh::PGM_LO) as u64) << 8 | (r(sh::PGM_LO + 1) as u64 & 0xff) << 40;
        let (rsrc1, rsrc2) = (r(sh::PGM_RSRC1), r(sh::PGM_RSRC2));
        if rsrc2 & 1 != 0 {
            return Err(format!("{at:#x}: compute program {code_base:#x} uses scratch"));
        }
        let wave = if initiator & 0x8000 != 0 { 32 } else { 64 };
        let n_user = ((rsrc2 >> 1) & 31) as usize;
        let user: Vec<u32> = (0..n_user).map(|i| r(sh::USER_DATA_0 + i)).collect();
        let p = self.program(code_base, rsrc1, rsrc2, wave, &user).map_err(|e| format!("{at:#x}: compute program {code_base:#x}: {e}"))?;
        Ok((p, rsrc1, rsrc2, wave, user))
    }

    /// The program identity of dispatch `index` (code base, RSRC1, RSRC2, wave): the key a router
    /// caches its decision under.
    pub fn dispatch_key(list: &WorkList, index: usize) -> Option<(u64, u32, u32, u8)> {
        let work = &list.work()[index];
        let (Op::Dispatch(GuestDispatch::Direct { initiator, .. }) | Op::Dispatch(GuestDispatch::Indirect { initiator, .. })) = work.node.op else { return None };
        let r = |i: usize| list.register(work.state, Bank::Shader, i);
        let code_base = (r(sh::PGM_LO) as u64) << 8 | (r(sh::PGM_LO + 1) as u64 & 0xff) << 40;
        Some((code_base, r(sh::PGM_RSRC1), r(sh::PGM_RSRC2), if initiator & 0x8000 != 0 { 32 } else { 64 }))
    }

    /// Whether dispatch `index` of `list` can run natively (Err with the reason when not), and
    /// what it reads and writes.
    pub fn admit_dispatch(&self, list: &WorkList, index: usize) -> Result<Access, String> {
        Ok(self.dispatch_program(list, index)?.0.access.clone())
    }

    /// Imports another API's timeline (a Vulkan timeline semaphore exported as an opaque fd; the
    /// caller keeps and closes `fd`) for `try_submit_after`; kept for the process.
    pub fn import_timeline(&self, fd: std::os::fd::RawFd) -> Result<u32, String> {
        let s = crate::queue::ImportedSyncobj::import(&self.dev, fd)?;
        let h = s.handle;
        self.imported.lock().unwrap().push(s);
        Ok(h)
    }

    /// Guest queue `q`'s timeline as an fd (its tickets' seqs are its points; the caller owns
    /// and closes the fd): what another API imports to wait on native work GPU-side.
    pub fn timeline_fd(&self, q: QueueId) -> Result<std::os::fd::RawFd, String> {
        self.queues.export_fd(self.lane(q))
    }

    /// Runs `list` on queue `q`, or says why the native path cannot (nothing submitted then).
    pub fn try_submit(&self, q: QueueId, list: &WorkList) -> Result<Ticket, String> {
        self.try_submit_with(q, list, &mut |_| Ok(()))
    }

    /// `try_submit`, calling `before` with what the list's dispatches read and write once it is
    /// translated and before it is submitted: an Err from it refuses the list (nothing submitted).
    pub fn try_submit_with(&self, q: QueueId, list: &WorkList, before: &mut dyn FnMut(&Access) -> Result<(), String>) -> Result<Ticket, String> {
        self.try_submit_after(q, list, before, &[])
    }

    /// `try_submit_with`, the list waiting GPU-side for `after`: (handle from
    /// [`Self::import_timeline`], timeline point).
    pub fn try_submit_after(&self, q: QueueId, list: &WorkList, before: &mut dyn FnMut(&Access) -> Result<(), String>, after: &[(u32, u64)]) -> Result<Ticket, String> {
        let lane = self.lane(q);
        let mut access = Access { reads: Some(Vec::new()), writes: Some(Vec::new()) };
        let entries = self.translate(lane, list, &mut access)?;
        before(&access)?;
        self.lists.fetch_add(1, Ordering::Relaxed);
        match self.queues.submit_after(lane, &entries, crate::pm4::CacheInvalidate::CONSERVATIVE, after) {
            Ok(t) => Ok(Ticket { queue: q, seq: t.seq }),
            Err(e) => self.refuse(&format!("native submit failed: {e:?}")),
        }
    }

    fn release(&self, out: &mut Vec<Entry>, r: Release, item: Option<u64>, at: u64) -> Result<(), String> {
        let value = match r.data_kind() {
            0 => None,
            1 => Some((r.data & 0xffff_ffff, false)),
            2 => Some((r.data, true)),
            3 => {
                out.push(Entry { item_seq: 0, item: Item::Timestamp { va: r.address } });
                if let Some(seq) = item {
                    out.push(Entry { item_seq: seq, item: Item::Notify });
                }
                return Ok(());
            }
            k => return Err(format!("{at:#x}: RELEASE_MEM data kind {k}")),
        };
        match (value, item) {
            (Some((value, wide)), item) => out.push(Entry {
                item_seq: item.unwrap_or(0),
                item: Item::LabelWrite { va: r.address, value, wide, when: When::EndOfPipe, cpu_visible: item.is_some() },
            }),
            (None, Some(seq)) => {
                out.push(Entry { item_seq: 0, item: Item::Barrier });
                out.push(Entry { item_seq: seq, item: Item::Notify });
            }
            (None, None) => out.push(Entry { item_seq: 0, item: Item::Barrier }),
        }
        Ok(())
    }

    fn ticket(&self, t: Ticket) -> Option<sync::Ticket> {
        Some(sync::Ticket { queue: self.known_lane(t.queue)?, seq: t.seq })
    }
}

/// The ranges written buffers cover, from their V#s (base, stride, records); None when anything
/// written is not a buffer with a known V#, or a range is empty or implausible.
fn access(resources: &[rdna::analysis::Resource], descriptors: &[Option<Vec<u32>>]) -> Access {
    let (mut reads, mut writes) = (Some(Vec::new()), Some(Vec::new()));
    for (r, d) in resources.iter().zip(descriptors) {
        // The extent the resource covers; None when it is not declared by its descriptor: an
        // image, a V# known only at run time or partly, a global base read at a dynamic offset.
        let extent = match (r.kind, d.as_deref()) {
            (ResKind::Sampler, _) => continue,
            (ResKind::Buffer, Some(&[w0, w1, w2, _])) if !r.runtime && !r.open && !r.picked => {
                let base = w0 as u64 | ((w1 & 0xffff) as u64) << 32;
                let stride = ((w1 >> 16) & 0x3fff) as u64;
                let bytes = if stride == 0 { w2 as u64 } else { stride * w2 as u64 };
                (base != 0 && bytes != 0 && bytes <= 1 << 32).then_some((base, bytes))
            }
            (ResKind::Global, Some(&[lo, hi])) if !r.written => r.extent.map(|n| (lo as u64 | (hi as u64) << 32, n as u64)),
            _ => None,
        };
        let reading = r.read || !matches!(r.kind, ResKind::Buffer);
        for (set, yes) in [(&mut reads, reading), (&mut writes, r.written)] {
            if yes {
                match extent {
                    Some(e) => {
                        if let Some(v) = set.as_mut() {
                            v.push(e)
                        }
                    }
                    None => *set = None,
                }
            }
        }
    }
    Access { reads, writes }
}

/// The guest VA of an indirect dispatch's three group counts.
fn indirect_args(list: &WorkList, state: guest_gpu::worklist::StateId, arguments: DispatchIndirectAddress) -> u64 {
    match arguments {
        DispatchIndirectAddress::Absolute(a) => a,
        DispatchIndirectAddress::Offset(o) => list.control(state).dispatch_indirect_base + o as u64,
    }
}

/// A descriptor dword from its provenance (None: one this does not evaluate, or unreadable).
fn word(read: &dyn Fn(u64) -> Option<u32>, p: &Prov, user: &[u32], code_base: u64) -> Option<u32> {
    match p {
        Prov::Const(c) => Some(*c),
        Prov::User(i) => user.get(*i as usize).copied(),
        Prov::Mem(q, off) => read(ptr(read, q, user, code_base)? + *off as u64),
        Prov::PtrLo(q, b) => Some((ptr(read, q, user, code_base)? + *b as u64) as u32),
        Prov::PtrHi(q, b) => Some(((ptr(read, q, user, code_base)? + *b as u64) >> 32) as u32),
        _ => None,
    }
}

fn ptr(read: &dyn Fn(u64) -> Option<u32>, p: &Ptr, user: &[u32], code_base: u64) -> Option<u64> {
    let u = |i: u16| user.get(i as usize).copied();
    match p {
        Ptr::User(i) => Some(u(*i)? as u64 | (u(*i + 1)? as u64) << 32),
        Ptr::Mem(inner, off) | Ptr::Base(inner, off) => {
            let b = ptr(read, inner, user, code_base)? + *off as u64;
            let v = read(b)? as u64 | (read(b + 4)? as u64) << 32;
            Some(if matches!(p, Ptr::Base(..)) { v & 0xFFFF_FFFF_FFFF } else { v })
        }
        Ptr::Pair(lo, hi, clear) => Some((u(*lo)? & !clear) as u64 | (u(*hi)? as u64 & 0xFFFF) << 32),
        Ptr::Pc(o) => Some(code_base + o),
    }
}

fn unsupported(op: &Op) -> &'static str {
    match op {
        Op::Draw(_) => "draws (native graphics outside the Vulkan process is not built; DS_NATIVE_GFX runs it inside)",
        Op::Dispatch(_) => "indirect dispatch",
        Op::Memory(Memory::Write { .. }) => "WRITE_DATA to a register, GDS or one fixed address",
        Op::Memory(Memory::Copy { .. }) => "COPY_DATA",
        Op::Memory(Memory::Dma(_)) => "DMA_DATA",
        Op::Memory(Memory::LodStats { .. }) => "texture streaming feedback",
        Op::Sync(_) => "occlusion counter dump",
        Op::Control(_) => "predication",
        Op::Unmodelled => "a packet nothing models yet",
        Op::Unknown { .. } => "an unknown packet",
        _ => "this packet",
    }
}

/// A 64-bit wait as a 32-bit one on the half its mask tests.
fn narrow(wide: bool, reference: u64, mask: u64) -> Option<(u32, u32)> {
    match (wide, mask >> 32, mask & 0xffff_ffff) {
        (false, _, m) => Some((reference as u32, m as u32)),
        (true, 0, m) => Some((reference as u32, m as u32)),
        (true, h, 0) => Some(((reference >> 32) as u32, h as u32)),
        _ => None,
    }
}

fn cmp(function: u32) -> Option<Cmp> {
    Some(match function {
        0 => Cmp::Always,
        1 => Cmp::Less,
        2 => Cmp::LessEqual,
        3 => Cmp::Equal,
        4 => Cmp::NotEqual,
        5 => Cmp::GreaterEqual,
        6 => Cmp::Greater,
        _ => return None,
    })
}

struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn add(&mut self, words: &[u32]) {
        for w in words {
            for b in w.to_le_bytes() {
                self.0 = (self.0 ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
}

impl Backend for NativeBackend {
    fn caps(&self) -> &Caps {
        &self.caps
    }

    fn describe(&self, out: &mut String) {
        use std::fmt::Write;
        let _ = writeln!(out, "GPU backend: native AMD, {}, ACO bridge {}", self.caps.device, self.bridge.build_id);
    }

    fn set_sink(&self, sink: Arc<dyn CompletionSink>) {
        *self.sink.sink.write().unwrap() = Some(sink);
    }

    fn prepare(&self, _p: &ProgramRef, _why: Prepare) -> ProgramStatus {
        // A compute program is prepared with its dispatch's descriptors (`program`).
        ProgramStatus::Pending
    }

    fn mapped(&self, ev: &MapEvent<'_>) {
        let Some((b, off)) = ev.backing else { return };
        self.queues.vm().mapped(ev.range.start, ev.range.size, Some((section(b), off)), || self.submitted());
    }

    fn unmapping(&self, ev: &UnmapEvent<'_>) {
        let r = ev.mapping.range;
        self.queues.vm().unmapping(r.start, r.size, || self.submitted());
    }

    fn host_wrote(&self, _range: GuestRange) {}

    fn gpu_wrote(&self, _ranges: &[GuestRange], _source: &'static dyn Backend, by: &TicketSet) -> TicketSet { by.clone() }

    fn begin_submission(&self, _q: QueueId, _index: u64, _submitted_at: Instant) {}

    fn submit(&self, q: QueueId, list: WorkList) -> Ticket {
        self.try_submit(q, &list).unwrap_or_else(|e| self.refuse(&e))
    }

    fn satisfied(&self, _q: QueueId, cond: &WaitCond) -> bool {
        if !cond.at.compares_memory() {
            return false;
        }
        let a = cond.at.address;
        let lo = self.host.read_u32(a);
        let value = if cond.at.wide { lo.zip(self.host.read_u32(a + 4)).map(|(l, h)| l as u64 | (h as u64) << 32) } else { lo.map(u64::from) };
        value.is_some_and(|v| cond.test.satisfied(v))
    }

    fn pending_writer(&self, _range: GuestRange) -> Option<TicketSet> {
        // What a program writes is not known: all work not yet complete may write the range.
        let (submitted, completed) = (self.queues.submitted(), self.queues.completed());
        let lanes = self.lanes.lock().unwrap().clone();
        let mut set = TicketSet::default();
        for (i, &q) in lanes.iter().enumerate() {
            let s = submitted.seq(sync::QueueId(i as u8));
            if s > completed.seq(sync::QueueId(i as u8)) {
                set.insert(Ticket { queue: q, seq: s });
            }
        }
        (!set.tickets().is_empty()).then_some(set)
    }

    fn make_current(&self, _q: QueueId, _range: GuestRange, _commands: bool) {}

    fn done(&self, t: Ticket) -> bool {
        t.seq == 0 || self.ticket(t).map_or(true, |t| self.queues.done(t))
    }

    fn wait(&self, t: Ticket, timeout: Duration) -> WaitResult {
        let Some(at) = self.ticket(t).filter(|_| t.seq != 0) else { return WaitResult::Complete };
        match self.queues.wait(at, timeout) {
            Ok(true) if self.queues.device_lost().is_some() => WaitResult::Failed,
            Ok(true) => WaitResult::Complete,
            Ok(false) => WaitResult::Timeout,
            Err(_) => WaitResult::Failed,
        }
    }

    fn present(&self, flip: &FlipItem, after: Ticket) -> PresentResult {
        if !self.done(after) {
            return PresentResult::Deferred;
        }
        self.host.present(flip)
    }

    fn budget(&self) -> MemBudget {
        self.host.budget()
    }

    fn device_lost(&self) -> Option<LostInfo> {
        self.queues.device_lost().map(|e| LostInfo { reason: format!("native queue: {e:?}") })
    }

    fn status(&self, out: &mut String) {
        use std::fmt::Write;
        let code = self.code.lock().unwrap();
        let refused = code.programs.values().filter(|p| p.is_err()).count();
        let _ = write!(
            out,
            "native: {} lists, {} dispatches, {} programs ({} refused), {} KiB code; program ids made {} ({} ms, {} ms preparing): placed already {}, lifted {}, from the store {}, code shared {}; ",
            self.lists.load(Ordering::Relaxed),
            self.dispatches.load(Ordering::Relaxed),
            code.programs.len(),
            refused,
            (code.blocks.len().saturating_sub(1) as u64 * CODE_BLOCK + code.used) >> 10,
            code.stats[0],
            code.stats[4] / 1000,
            code.stats[5] / 1000,
            code.stats[6],
            code.stats[1],
            code.stats[2],
            code.stats[3]
        );
        drop(code);
        if let Some(r) = self.refused.get() {
            let _ = write!(out, "refused: {r} ({}); ", self.drained.get().map_or("", |d| d.as_str()));
        }
        self.queues.status(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_waits_narrow_to_the_tested_half() {
        assert_eq!(narrow(false, 5, 0xffff_ffff), Some((5, 0xffff_ffff)));
        assert_eq!(narrow(true, 7, 0xffff_ffff), Some((7, 0xffff_ffff)));
        assert_eq!(narrow(true, 9 << 32, 0xff << 32), Some((9, 0xff)));
        assert_eq!(narrow(true, 1, u64::MAX), None);
    }

    #[test]
    fn wait_functions() {
        assert_eq!(cmp(3), Some(Cmp::Equal));
        assert_eq!(cmp(7), None);
    }
}

#[cfg(test)]
mod access_tests {
    use super::*;
    use rdna::analysis::{Resource, TableLayout};

    fn res(kind: ResKind, read: bool, written: bool) -> Resource {
        Resource {
            kind,
            dwords: Vec::new(),
            written,
            read,
            formatted: false,
            atomic: false,
            table: None,
            extent: None,
            layout: TableLayout::default(),
            dim: 0,
            runtime: false,
            open: false,
            picked: false,
        }
    }

    #[test]
    fn buffers_declare_their_extents() {
        // A raw buffer of 0x100 bytes at 0x1_2345_6000, read; a strided one (16 x 8) written.
        let raw = Some(vec![0x2345_6000, 0x1, 0x100, 0]);
        let strided = Some(vec![0x8000_0000, 0x2 | 16 << 16, 8, 0]);
        let a = access(&[res(ResKind::Buffer, true, false), res(ResKind::Buffer, false, true), res(ResKind::Sampler, false, false)], &[raw, strided, None]);
        assert_eq!(a.reads, Some(vec![(0x1_2345_6000, 0x100)]));
        assert_eq!(a.writes, Some(vec![(0x2_8000_0000, 128)]));
    }

    #[test]
    fn undeclared_extents_make_the_set_unknown() {
        let v = Some(vec![0x1000, 0, 0x40, 0]);
        // An open V# (NUM_RECORDS from earlier GPU work) is not its descriptor's extent.
        let mut open = res(ResKind::Buffer, false, true);
        open.open = true;
        let a = access(&[res(ResKind::Buffer, true, false), open], &[v.clone(), v.clone()]);
        assert_eq!((a.reads.is_some(), a.writes), (true, None));
        // A storage image: both unknown. An unreadable descriptor: unknown.
        let a = access(&[res(ResKind::Image, true, true)], &[Some(vec![0; 8])]);
        assert_eq!((a.reads, a.writes), (None, None));
        let a = access(&[res(ResKind::Buffer, true, false)], &[None]);
        assert_eq!((a.reads, a.writes), (None, Some(Vec::new())));
        // A global base with a constant extent is a declared read.
        let mut g = res(ResKind::Global, true, false);
        g.extent = Some(0x20);
        let a = access(&[g], &[Some(vec![0x5000, 0x3])]);
        assert_eq!(a.reads, Some(vec![(0x3_0000_5000, 0x20)]));
    }
}
