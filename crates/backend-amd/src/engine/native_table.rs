//! Standalone native compute over images the host cannot use in place (standard swizzle
//! modes, compressed written views): each view becomes a native linear shadow (MEM's
//! `LinearImagePlan`), the program reads its T#s from a host table
//! (`prepare_compute_host_images`), and a written shadow goes back to the guest's bytes when
//! its dispatch retires. Shadows are kept per exact T# for one flip, so readers later in the
//! flip see an earlier writer's texels before its write-back.

use super::host_images::HostComputeProgram;
use super::*;
use crate::native_images::{GuestTexture, LinearImagePlan, NativeImage, NativeImagePool};
use std::cell::RefCell;

/// What a submitted list must keep alive until it retires.
pub(super) enum Keep {
    /// A shadow; `true`: written by the list, retiled into the guest's bytes on retirement.
    Image(Arc<NativeImage>, bool),
    Table(Arc<GpuBuf>),
}

thread_local! {
    /// The keeps of the list being translated on this thread (`translate` to `try_submit`).
    pub(super) static PENDING: RefCell<Vec<Keep>> = const { RefCell::new(Vec::new()) };
}

#[derive(Default)]
pub(super) struct TableState {
    programs: HashMap<(u64, u64), Result<Arc<HostComputeProgram>, String>>,
    /// Per exact T#: its shadow, the guest bytes' hash it was uploaded from, and the flip it
    /// was last checked in (checked again once per flip).
    images: HashMap<[u32; 8], (Arc<NativeImage>, u64, u64)>,
    /// Tables by their exact words (a flip's dispatches repeat them).
    tables: HashMap<Vec<[u32; 8]>, Arc<GpuBuf>>,
    pool: Option<Arc<NativeImagePool>>,
    retiring: Vec<(sync::Ticket, Vec<Keep>)>,
    generation: u64,
    /// Written shadows whose lists retired, written back at the next flip (by guest base).
    dirty: HashMap<u64, Arc<NativeImage>>,
    /// Pages (4 KiB numbers) the host CPU or a kernel wrote, for the DCC strip guard.
    host_written: std::collections::HashSet<u64>,
    /// Counts and microseconds: (dispatches, hashes, hash µs, uploads, upload µs, upload bytes,
    /// write-backs, write-back µs, new tables).
    pub(super) stats: [u64; 10],
}

/// The PS5 GPU's pipes (log2) for XOR swizzle modes: what the Vulkan path assumes too.
const GUEST_PIPES_LOG2: u32 = 4;

/// Shadow memory for one flip's images (GTT).
const POOL_BYTES: u64 = 3 << 30;

/// A fast content hash (8 bytes a step) for change detection.
pub(crate) fn fast_hash(bytes: &[u8]) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ bytes.len() as u64;
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        h = (h ^ u64::from_le_bytes(c.try_into().unwrap())).rotate_left(29).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    for &b in chunks.remainder() {
        h = (h ^ u64::from(b)).wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    h
}

/// The shadow's identity: the guest view with its window fields cleared (mip window, base array
/// layer, MIN_LOD), so every view of one surface (a mip-chain pass's per-level views) shares
/// one shadow and its writes; `view_descriptor` puts the window back.
fn storage_key(mut words: [u32; 8]) -> [u32; 8] {
    words[1] &= !(0xfff << 8);
    words[3] &= !0x000f_f000;
    words[4] &= !(0x1fff << 16);
    words
}

/// The shadow's gfx11 descriptor narrowed to the guest view `words` (as LinearImagePlan's own
/// view fields: mip window, array window, MIN_LOD).
fn view_descriptor(mut d: [u32; 8], words: &[u32; 8]) -> [u32; 8] {
    d[3] = (d[3] & !0x000f_f000) | (words[3] & 0x000f_f000);
    if matches!(d[3] >> 28, 11 | 13) {
        d[4] = words[4] & 0x1fff_1fff;
    }
    let min_lod = (words[1] >> 8) & 4095;
    d[5] = (d[5] & !(31 << 27)) | (min_lod & 31) << 27;
    d[6] = (d[6] & !0x3ff) | min_lod >> 5;
    d
}

fn hash_words<'a>(words: impl Iterator<Item = &'a [u32]>) -> u64 {
    let mut h = Fnv::new();
    for w in words {
        h.add(w);
        h.add(&[0xffff_ffff]);
    }
    h.0
}

impl NativeBackend {
    /// A flip: shadows older than the previous flip leave the cache (in-flight users keep them).
    ///
    /// Written shadows go back into the guest's bytes lazily (unless
    /// DS_NATIVE_SHADOW_WRITEBACK=1, every flip): when another view's shadow reads their range,
    /// and when they leave the cache. Until then the shadow is the surface's only current copy
    /// and every reader of that exact view uses it. (A guest CPU read in between sees old bytes.)
    pub(super) fn table_flip(&self) {
        static EVERY_FLIP: OnceLock<bool> = OnceLock::new();
        let every_flip = *EVERY_FLIP.get_or_init(|| std::env::var("DS_NATIVE_SHADOW_WRITEBACK").as_deref() == Ok("1"));
        let flush: Vec<Arc<NativeImage>> = {
            let mut t = self.table.lock().unwrap();
            t.generation += 1;
            // (Views unused for a few flips leave; their in-flight users keep them alive.)
            let keep_from = t.generation.saturating_sub(4);
            let leaving: Vec<Arc<NativeImage>> = t.images.values().filter(|(_, _, g)| *g < keep_from).map(|(i, _, _)| i.clone()).collect();
            if every_flip {
                std::mem::take(&mut t.dirty).into_values().collect()
            } else {
                let mut out = Vec::new();
                for image in leaving {
                    let base = image.guest_range().start;
                    if t.dirty.get(&base).is_some_and(|d| Arc::ptr_eq(d, &image)) {
                        t.dirty.remove(&base);
                        out.push(image);
                    }
                }
                out
            }
        };
        for image in flush {
            self.write_back(&image, if every_flip { "flip" } else { "evicted" });
        }
        let mut t = self.table.lock().unwrap();
        let keep_from = t.generation.saturating_sub(4);
        t.images.retain(|_, (_, _, generation)| *generation >= keep_from);
        if t.tables.len() > 4096 {
            t.tables.clear();
        }
    }

    /// Dispatch `index` through the host image table, or why it cannot.
    pub(super) fn table_dispatch(&self, list: &WorkList, index: usize) -> Result<Item, String> {
        let work = &list.work()[index];
        let (groups, initiator, args) = match work.node.op {
            Op::Dispatch(GuestDispatch::Direct { groups, initiator }) => (groups, initiator, None),
            Op::Dispatch(GuestDispatch::Indirect { arguments, initiator }) => ([0; 3], initiator, Some(indirect_args(list, work.state, arguments))),
            _ => return Err("not a dispatch".into()),
        };
        let r = |i: usize| list.register(work.state, Bank::Shader, i);
        let code_base = (r(sh::PGM_LO) as u64) << 8 | (r(sh::PGM_LO + 1) as u64 & 0xff) << 40;
        let (rsrc1, rsrc2) = (r(sh::PGM_RSRC1), r(sh::PGM_RSRC2));
        if rsrc2 & 1 != 0 {
            return Err("image-table program uses scratch".into());
        }
        let wave = if initiator & 0x8000 != 0 { 32 } else { 64 };
        let user: Vec<u32> = (0..((rsrc2 >> 1) & 31) as usize).map(|i| r(sh::USER_DATA_0 + i)).collect();
        let host = if self.gfx.is_gfx12() { NativeGfx::Gfx12 } else { NativeGfx::Gfx11 };
        let launch = ComputeLaunch { code_base, rsrc1, rsrc2, wave, host };
        let info = plan_for(&self.code, self.host.as_ref(), launch)?;
        let plan = info.plan.as_ref().map_err(Clone::clone)?;
        let resources = &plan.resources().resources;
        let (descriptors, _, _) = descriptor_snapshot(self.host.as_ref(), resources, info.scalar_loads.as_deref(), &user, code_base, &mut None)?;
        let (mut buffers, mut samplers, mut images) = (vec![None; resources.len()], vec![None; resources.len()], vec![None; resources.len()]);
        for (i, (res, d)) in resources.iter().zip(&descriptors).enumerate() {
            let Some(d) = d else { continue };
            match res.kind {
                ResKind::Buffer => buffers[i] = d.as_slice().try_into().ok(),
                ResKind::Sampler => samplers[i] = d.as_slice().try_into().ok(),
                ResKind::Image => images[i] = <[u32; 8]>::try_from(d.as_slice()).ok(),
                _ => {}
            }
        }
        let is_image: Vec<bool> = resources.iter().map(|res| res.kind == ResKind::Image).collect();
        let written: Vec<bool> = resources.iter().map(|res| res.kind == ResKind::Image && res.written).collect();
        // The program depends on the non-image descriptors (V# and S# conversion).
        // (Not a V#'s base or size, which the shim leaves dynamic: its format, type and stride.)
        let shape: Vec<Vec<u32>> = resources.iter().zip(&descriptors).filter(|(res, _)| res.kind != ResKind::Image)
            .map(|(res, d)| match (res.kind, d.as_deref()) {
                (ResKind::Buffer, Some(&[_, w1, _, w3])) => vec![w1 >> 16, w3],
                (_, d) => d.unwrap_or(&[]).to_vec(),
            }).collect();
        let class = hash_words(shape.iter().map(Vec::as_slice));
        let cached = self.table.lock().unwrap().programs.get(&(info.id, class)).cloned();
        let program = match cached {
            Some(p) => p?,
            None => {
                let snapshot = DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() };
                let made = self.prepare_host_compute_program(&info.words, launch, snapshot,
                    reenc::ComputeHostImageTableProof { resources: &is_image, writable_resources: &written }).map(Arc::new);
                self.table.lock().unwrap().programs.insert((info.id, class), made.clone());
                made?
            }
        };
        let views: Vec<(usize, [u32; 8], bool)> = program.image_slots().iter()
            .map(|&slot| Ok((slot, images[slot].ok_or("image-table T# has no snapshot")?, written[slot])))
            .collect::<Result<_, String>>()?;
        let (va, slots) = self.table_for(&views, program.table_slots())?;
        let mut d = Dispatch {
            code_va: code_base,
            rsrc1,
            rsrc2,
            rsrc3: 0,
            threads: [r(sh::NUM_THREAD_X), r(sh::NUM_THREAD_X + 1), r(sh::NUM_THREAD_X + 2)],
            groups,
            tmpring: 0,
            user,
            initiator,
        };
        program.bind_table(&mut d, va, slots)?;
        self.table.lock().unwrap().stats[0] += 1;
        Ok(match args {
            None => Item::Dispatch(d),
            Some(args) => Item::DispatchIndirect { d, args },
        })
    }

/// A host image table for `views` (slot, guest T#, written) in `slots` slots: its address,
    /// kept (with its shadows) until the list that uses it retires. A view usable in place gets
    /// its converted guest T#, the rest a native linear shadow.
    pub(super) fn table_for(&self, views: &[(usize, [u32; 8], bool)], slots: usize) -> Result<(u64, usize), String> {
        let mut table = vec![[0u32; 8]; slots];
        let mut keeps = Vec::new();
        for &(slot, words, written) in views {
            let place = !self.gfx.is_gfx12() && reenc::in_place_view(NativeGfx::Gfx11, &words, written);
            match place.then(|| reenc::gfx11_host_tsharp(&words)).flatten() {
                Some(host) => {
                    if written {
                        reenc::mark_host_tiled(((words[0] as u64) | ((words[1] as u64) & 0xff) << 32) << 8, (words[3] >> 20) & 31);
                    }
                    table[slot] = host;
                    self.table.lock().unwrap().stats[9] += 1;
                }
                None => {
                    let image = self.shadow(storage_key(words), written)?;
                    if written && std::env::var("DS_NATIVE_TABLE_LOG").as_deref() == Ok("1") {
                        static SEEN: Mutex<Option<std::collections::HashSet<[u32; 8]>>> = Mutex::new(None);
                        if SEEN.lock().unwrap().get_or_insert_with(Default::default).insert(words) {
                            eprintln!("native written shadow: T# {words:08x?}");
                        }
                    }
                    table[slot] = view_descriptor(image.descriptor(), &words);
                    keeps.push(Keep::Image(image, written));
                }
            }
        }
        let cached = self.table.lock().unwrap().tables.get(&table).cloned();
        let memory = match cached {
            Some(m) => m,
            None => {
                let data: Vec<u8> = table.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
                let m = Arc::new(GpuBuf::shader_data(&self.dev, data.len() as u64, false)?);
                m.write(0, &data);
                let mut t = self.table.lock().unwrap();
                t.tables.insert(table.clone(), m.clone());
                t.stats[8] += 1;
                m
            }
        };
        let va = memory.va;
        keeps.push(Keep::Table(memory));
        PENDING.with(|p| p.borrow_mut().extend(keeps));
        Ok((va, slots))
    }

    /// The host CPU or a kernel wrote `[start, start + size)`: its bytes are newer than any
    /// shadow of them (dirty shadows there are dropped, not written back over them, and every
    /// shadow there is checked again at its next use).
    pub(super) fn table_host_wrote(&self, start: u64, size: u64) {
        let end = start.saturating_add(size);
        let mut t = self.table.lock().unwrap();
        if t.host_written.len() < 1 << 20 {
            for page in start >> 12..end.div_ceil(4096) {
                t.host_written.insert(page);
            }
        }
        t.dirty.retain(|_, image| {
            let r = image.guest_range();
            !(r.start < end && start < r.end)
        });
        for (image, _, checked) in t.images.values_mut() {
            let r = image.guest_range();
            if r.start < end && start < r.end {
                *checked = 0;
            }
        }
    }

    /// Retile a written shadow into the guest's bytes.
    fn write_back(&self, image: &NativeImage, why: &str) {
        if std::env::var("DS_NATIVE_TABLE_LOG").as_deref() == Ok("1") {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 40 {
                eprintln!("native write-back {:#x}..{:#x}: {why}", image.guest_range().start, image.guest_range().end);
            }
        }
        let t0 = Instant::now();
        let range = image.guest_range();
        self.host.with_guest_bytes_mut(range.start, range.end - range.start, &mut |bytes| {
            if let Some(bytes) = bytes {
                if let Err(e) = image.write_back_all(bytes) {
                    eprintln!("native shadow write-back {:#x}: {e}", range.start);
                }
            }
        });
        let mut t = self.table.lock().unwrap();
        t.stats[6] += 1;
        t.stats[7] += t0.elapsed().as_micros() as u64;
    }

    /// The shadow of the view `words`: checked against the guest's bytes once a flip and
    /// uploaded again only when they changed.
    fn shadow(&self, words: [u32; 8], written: bool) -> Result<Arc<NativeImage>, String> {
        let (generation, known, pool) = {
            let mut t = self.table.lock().unwrap();
            let generation = t.generation;
            let known = match t.images.get(&words) {
                // (Rechecked every 4 flips: a later change shows up to 4 flips late.)
                Some((image, _, checked)) if generation < checked + 4 => return Ok(image.clone()),
                Some((image, hash, _)) => Some((image.clone(), *hash)),
                None => None,
            };
            let dev = self.dev.clone();
            let pool = t.pool.get_or_insert_with(|| Arc::new(NativeImagePool::new(dev, POOL_BYTES))).clone();
            (generation, known, pool)
        };
        // Native-owned memory never holds DCC data: native writes are uncompressed (every T#
        // conversion strips COMPRESSION_EN), so the guest's compression flags and metadata
        // address describe nothing; the shadow reads the plain texels.
        // (Written views too: the shadow is linear and uncompressed, retiled by the CPU; the
        // in-place guard against compressed writes is untouched.)
        let _ = written;
        let mut plain = words;
        // (Unless the host CPU or a kernel wrote its metadata: then compressed bytes may be
        // real, R2 22:12.)
        let metadata = GuestTexture::decode(words).metadata_base();
        if metadata.is_some_and(|m| self.table.lock().unwrap().host_written.contains(&(m >> 12))) {
            return Err("shadow: compression metadata written by the host".into());
        }
        if reenc::native_owned() {
            plain[6] &= !0xfff0_0000;
            plain[7] = 0;
        }
        let plan = LinearImagePlan::new(self.gfx, GuestTexture::decode(plain), Some(GUEST_PIPES_LOG2)).map_err(|e| {
            // The first T#s of each refusal, for the shadow owner (the skip table drops hex).
            static SEEN: Mutex<Option<HashMap<(&'static str, u32, u32, u32, u32), u32>>> = Mutex::new(None);
            let mut seen = SEEN.lock().unwrap();
            let seen = seen.get_or_insert_with(Default::default);
            if seen.len() < 64 && !seen.contains_key(&(e, plain[3] & 0xf3f0_0000, plain[5], plain[6], plain[7])) {
                seen.insert((e, plain[3] & 0xf3f0_0000, plain[5], plain[6], plain[7]), 1);
                eprintln!("native shadow refused ({e}): T# {:08x?} (as {:08x?})", words, plain);
            }
            format!("shadow: {e}")
        })?;
        let range = plan.guest_range();
        // Another view's written shadow over these bytes goes back first.
        let mine = known.as_ref().map(|(image, _)| image.clone());
        let others: Vec<Arc<NativeImage>> = {
            let mut t = self.table.lock().unwrap();
            let hit: Vec<u64> = t.dirty.iter().filter(|(_, d)| {
                let r = d.guest_range();
                r.start < range.end && range.start < r.end && !mine.as_ref().is_some_and(|m| Arc::ptr_eq(m, d))
            }).map(|(b, _)| *b).collect();
            hit.into_iter().filter_map(|b| t.dirty.remove(&b)).collect()
        };
        for image in others {
            self.write_back(&image, "overlapping view");
        }
        let mut plan = Some(plan);
        let mut result = Err(format!("shadow source {:#x}..{:#x} is not readable", range.start, range.end));
        let mut timing = [0u64; 3];
        let mut take = |bytes: &[u8]| {
            let t0 = Instant::now();
            let hash = fast_hash(bytes);
            timing[0] = t0.elapsed().as_micros() as u64;
            result = match &known {
                Some((image, h)) if *h == hash => Ok((image.clone(), hash)),
                _ => {
                    let t1 = Instant::now();
                    let r = pool.upload(plan.take().unwrap(), bytes).map(|image| (image, hash));
                    timing[1] = t1.elapsed().as_micros() as u64 + 1;
                    timing[2] = bytes.len() as u64;
                    r
                }
            };
        };
        let mut contiguous = false;
        self.host.with_guest_bytes(range.start, range.end - range.start, &mut |bytes| {
            if let Some(bytes) = bytes {
                contiguous = true;
                take(bytes);
            }
        });
        // Partly resident (reserved or uncommitted pages inside): those read as zeros.
        if !contiguous {
            if let Some(bytes) = self.host.copy_guest_bytes_sparse(range.start, range.end - range.start) {
                take(&bytes);
            }
        }
        if result.is_err() && std::env::var("DS_NATIVE_TABLE_LOG").as_deref() == Ok("1") {
            let mem = GuestTexture::decode(plain).gfx11_data_range();
            eprintln!("native shadow source unreadable {:#x}..{:#x} (MEM extent {mem:x?}): T# {words:08x?}", range.start, range.end);
        }
        let (image, hash) = result?;
        let mut t = self.table.lock().unwrap();
        t.stats[1] += 1;
        t.stats[2] += timing[0];
        if timing[1] != 0 {
            t.stats[3] += 1;
            t.stats[4] += timing[1];
            t.stats[5] += timing[2];
        }
        t.images.insert(words, (image.clone(), hash, generation));
        Ok(image)
    }

    /// After a submission: its keeps wait for `ticket`; retired lists write their shadows back.
    pub(super) fn table_submitted(&self, ticket: Option<sync::Ticket>) {
        let keeps = PENDING.with(|p| std::mem::take(&mut *p.borrow_mut()));
        let mut t = self.table.lock().unwrap();
        match ticket {
            Some(ticket) if !keeps.is_empty() => t.retiring.push((ticket, keeps)),
            Some(_) => {}
            // (A failed submission's work may still run: never free what it may use.)
            None => std::mem::forget(keeps),
        }
        let retiring = std::mem::take(&mut t.retiring);
        drop(t);
        let mut left = Vec::with_capacity(retiring.len());
        for (ticket, keeps) in retiring {
            if !self.queues.done(ticket) {
                left.push((ticket, keeps));
                continue;
            }
            let mut displaced = Vec::new();
            {
                let mut t = self.table.lock().unwrap();
                for keep in keeps {
                    if let Keep::Image(image, true) = keep {
                        // (Another view's written shadow at the same base goes back first.)
                        if let Some(old) = t.dirty.insert(image.guest_range().start, image.clone()) {
                            if !Arc::ptr_eq(&old, &image) {
                                displaced.push(old);
                            }
                        }
                    }
                }
            }
            for old in displaced {
                self.write_back(&old, "displaced at its base");
            }
        }
        self.table.lock().unwrap().retiring.extend(left);
    }
}
