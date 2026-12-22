//! Host PM4 (DESIGN.md §5, §6): the packets the native backend emits on its own contexts, per
//! host gfx level. Packet bodies follow Mesa's emitters (ac_pm4, si/radv cmdbuf code); the
//! compute register sequence is the one E2 ran byte-exact on gfx1151 and gfx1201.

pub mod gfx;
pub mod gfx12_state;
pub mod reemit;
pub mod regmap;

pub const fn pkt3(op: u32, count: u32) -> u32 {
    (3 << 30) | ((count & 0x3fff) << 16) | (op << 8)
}

pub const NOP: u32 = 0x10;
pub const DISPATCH_DIRECT: u32 = 0x15;
pub const DISPATCH_INDIRECT: u32 = 0x16;
pub const SET_PREDICATION: u32 = 0x20;
pub const SET_BASE: u32 = 0x11;
pub const WRITE_DATA: u32 = 0x37;
pub const WAIT_REG_MEM: u32 = 0x3C;
pub const COPY_DATA: u32 = 0x40;
pub const PFP_SYNC_ME: u32 = 0x42;
pub const DMA_DATA: u32 = 0x50;
pub const EVENT_WRITE: u32 = 0x46;
pub const RELEASE_MEM: u32 = 0x49;
pub const ACQUIRE_MEM: u32 = 0x58;
pub const SET_SH_REG: u32 = 0x76;
pub const SHADER_TYPE_CS: u32 = 1 << 1;
pub(crate) const MAX_DMA_MOVE_PIECES: u64 = 1024;

/// Compute SH registers (byte offsets; SET_SH_REG takes (reg - 0xB000) / 4).
pub mod reg {
    pub const COMPUTE_START_X: u32 = 0xB810;
    pub const COMPUTE_PGM_LO: u32 = 0xB830;
    pub const COMPUTE_PGM_RSRC1: u32 = 0xB848;
    pub const COMPUTE_RESOURCE_LIMITS: u32 = 0xB854;
    pub const COMPUTE_STATIC_THREAD_MGMT_SE2: u32 = 0xB864;
    pub const COMPUTE_PGM_RSRC3: u32 = 0xB8A0;
    pub const COMPUTE_STATIC_THREAD_MGMT_SE4: u32 = 0xB8AC;
    pub const COMPUTE_DISPATCH_INTERLEAVE: u32 = 0xB8BC;
    pub const COMPUTE_USER_DATA_0: u32 = 0xB900;
    pub const COMPUTE_DISPATCH_TUNNEL: u32 = 0xB9F4;
}

/// WAIT_REG_MEM compare functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Always = 0,
    Less = 1,
    LessEqual = 2,
    Equal = 3,
    NotEqual = 4,
    GreaterEqual = 5,
    Greater = 6,
}

/// One host compute dispatch, in host terms (the program already re-encoded and placed).
#[derive(Clone, Debug)]
pub struct Dispatch {
    pub code_va: u64,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    pub threads: [u32; 3],
    pub groups: [u32; 3],
    /// COMPUTE_TMPRING_SIZE (scratch): 0 for programs without scratch (admission refuses
    /// unproven scratch, DESIGN.md §4.2).
    pub tmpring: u32,
    pub user: Vec<u32>,
    /// DISPATCH_INITIATOR bits from the guest: COMPUTE_SHADER_EN, ORDER_MODE, USE_THREAD_DIMENSIONS
    /// (bit 5: partial groups), CS_W32_EN (bit 15: wave32; the program must be lifted for wave32).
    /// FORCE_START_AT_000 is added here.
    pub initiator: u32,
}

/// Cache invalidations justified by the caller's memory and queue ordering.
#[derive(Clone, Copy)]
pub struct CacheInvalidate {
    pub instruction: bool,
    pub scalar: bool,
    pub vector: bool,
    pub l2: bool,
}

impl CacheInvalidate {
    // Preserve the original conservative acquire for callers without a proof.
    pub const CONSERVATIVE: Self = Self { instruction: false, scalar: true, vector: true, l2: true };
}

/// An indirect buffer being built.
pub struct Ib {
    pub w: Vec<u32>,
    gfx12: bool,
    mec: bool,
    pub(crate) gl2_invalidates: u32,
}

impl Ib {
    /// Graphics ring, including compute dispatches issued on it.
    pub fn new(gfx12: bool) -> Ib {
        Self::for_ring(gfx12, false)
    }

    pub fn for_ring(gfx12: bool, mec: bool) -> Ib {
        Ib { w: Vec::with_capacity(256), gfx12, mec, gl2_invalidates: 0 }
    }

    pub fn sh(&mut self, reg: u32, vals: &[u32]) {
        debug_assert!((0xB000..0xC000).contains(&reg) && !vals.is_empty());
        self.w.push(pkt3(SET_SH_REG, vals.len() as u32) | SHADER_TYPE_CS);
        self.w.push((reg - 0xB000) / 4);
        self.w.extend_from_slice(vals);
    }

    /// Invalidates K$, V$, GL1 and GL2 (gfx12: no GL1/GLM) before work that reads memory the
    /// CPU or another queue wrote.
    pub fn acquire_inv(&mut self) {
        self.acquire_cache(CacheInvalidate::CONSERVATIVE);
    }

    /// Emit ACQUIRE_MEM with the caller's proved cache scope. Synchronization
    /// requirements (queue waits and partial flushes) remain separate.
    ///
    /// An L2 invalidate always writes back as well (GL2_INV | GL2_WB, and GLM_INV | GLM_WB
    /// before gfx12), as RADV's RADV_CMD_FLAG_INV_L2 does ("Writeback and invalidate
    /// everything in L2"; "GLM doesn't support WB alone. If WB is set, INV must be set too")
    /// and as the gfx1151 RADV preamble captured in `gfx.rs` does (GCR 0xc3b1). GL2 is shared
    /// by every queue: an invalidate without write-back could drop dirty lines another
    /// queue's still-running work has written.
    pub fn acquire_cache(&mut self, cache: CacheInvalidate) {
        let mut gcr = u32::from(cache.instruction) // GLI_ALL
            | (u32::from(cache.scalar) << 7) // GLK_INV
            | (u32::from(cache.vector) << 8) // GLV_INV
            | (u32::from(cache.l2) << 14) // GL2_INV
            | (u32::from(cache.l2) << 15); // GL2_WB
        if !self.gfx12 {
            gcr |= u32::from(cache.l2) << 4; // GLM_WB
            gcr |= u32::from(cache.l2) << 5; // GLM_INV
            gcr |= u32::from(cache.scalar || cache.vector) << 9; // GL1_INV
        }
        // Mesa ac_emit_cp_acquire_mem: on GFX11+ the graphics packet
        // uses 24 high bits, while MEC sets only the low eight.
        let size_hi = if self.mec { 0xff } else { 0x00ff_ffff };
        self.w.extend_from_slice(&[pkt3(ACQUIRE_MEM, 6), 0, 0xffff_ffff, size_hi, 0, 0, 0xA, gcr]);
        self.gl2_invalidates += u32::from(cache.l2);
    }

    /// RELEASE_MEM at bottom of pipe: writes back GL2 (when `writeback`) and then `value`
    /// (32-bit if `wide` is false) to `va`; or the GPU timestamp when `value` is None.
    pub fn release(&mut self, va: u64, value: Option<u64>, wide: bool, writeback: bool) {
        // GLM_WB GL2_WB on gfx10.3/11. gfx12: none, as E2 ran it on the rig (the kernel's
        // end-of-IB fence writes GL2 back); mid-IB CPU visibility on gfx12 is to be verified.
        let gcr = if writeback && !self.gfx12 { (1 << 12) | (1 << 21) } else { 0 };
        let ev = 0x28 | (5 << 8) | gcr; // BOTTOM_OF_PIPE_TS, event index 5
        let (sel, v) = match value {
            None => (3u32, 0u64),
            Some(v) => (if wide { 2 } else { 1 }, v),
        };
        self.w.extend_from_slice(&[pkt3(RELEASE_MEM, 6), ev, sel << 29, va as u32, (va >> 32) as u32, v as u32, (v >> 32) as u32, 0]);
    }

    /// Waits for earlier dispatches on this queue to finish (CS_PARTIAL_FLUSH): with
    /// `acquire_inv` after it, the barrier between dependent dispatches.
    pub fn cs_partial_flush(&mut self) {
        // EVENT_TYPE 7 = CS_PARTIAL_FLUSH, EVENT_INDEX 4
        self.w.extend_from_slice(&[pkt3(EVENT_WRITE, 0), 7 | (4 << 8)]);
    }

    pub fn ps_partial_flush(&mut self) {
        self.w.extend_from_slice(&[pkt3(EVENT_WRITE, 0), 16 | (4 << 8)]);
    }

    /// Orders the graphics command processor's prefetch behind the ME.
    pub fn pfp_sync_me(&mut self) {
        self.w.extend_from_slice(&[pkt3(PFP_SYNC_ME, 0), 0]);
    }

    /// Stores occlusion counters on gfx11 and newer, using the EVENT_WRITE
    /// form that does not depend on a newer PFP firmware's ZPASS opcode.
    pub fn occlusion_sample(&mut self, va: u64) {
        const PIXEL_PIPE_STAT_DUMP: u32 = 0x39;
        const OCCLUSION_INDEX: u32 = 1;
        self.w.extend_from_slice(&[
            pkt3(EVENT_WRITE, 2), PIXEL_PIPE_STAT_DUMP | (OCCLUSION_INDEX << 8),
            va as u32, (va >> 32) as u32,
        ]);
    }

    /// Skips the next `dwords` dwords unless the dword at `va` is nonzero (COND_EXEC, read by
    /// the CP when it reaches the packet: order the dword's writer before it, `pfp_sync_me`).
    pub fn cond_exec(&mut self, va: u64, dwords: u32) {
        self.w.extend_from_slice(&[pkt3(0x22, 3), va as u32, (va >> 32) as u32, 0, dwords]);
    }

    /// Runs `target` as a called IB (INDIRECT_BUFFER without CHAIN: the CP returns after it),
    /// VALID set. Only `queue::ib_target` makes a target: executable, inside its buffer, sized
    /// (a CP fetch from a non-executable mapping faults and resets the GPU, 08:49Z).
    pub fn call(&mut self, target: crate::queue::IbTarget) {
        let crate::queue::IbTarget { va, dwords } = target;
        self.w.extend_from_slice(&[pkt3(0x3f, 2), va as u32, (va >> 32) as u32, dwords | 1 << 23]);
    }

    /// WRITE_DATA of dwords to memory, confirmed before later packets (WR_CONFIRM).
    pub fn write_data(&mut self, va: u64, data: &[u32]) {
        // DST_SEL 5 = memory, WR_CONFIRM, ENGINE_SEL ME
        self.w.push(pkt3(WRITE_DATA, 2 + data.len() as u32));
        self.w.extend_from_slice(&[(5 << 8) | (1 << 20), va as u32, (va >> 32) as u32]);
        self.w.extend_from_slice(data);
    }

    /// Apply a validated graphics-ring boolean predicate to just this write.
    pub fn predicated_write_data(&mut self, va: u64, data: &[u32], address: u64, control: u32) {
        self.w.extend_from_slice(&[pkt3(SET_PREDICATION, 2), control, address as u32, (address >> 32) as u32]);
        let header = self.w.len();
        self.write_data(va, data);
        self.w[header] |= 1; // TYPE3 predicate bit.
        self.w.extend_from_slice(&[pkt3(SET_PREDICATION, 2), 0, 0, 0]);
    }

    /// COPY_DATA of one dword (or two with `wide`) from memory to memory, confirmed.
    pub fn copy_data(&mut self, src: u64, dst: u64, wide: bool) {
        // SRC_SEL 1 = memory, DST_SEL 5 = memory, COUNT_SEL (64-bit), WR_CONFIRM, ENGINE ME
        let ctrl = 1 | (5 << 8) | if wide { 1 << 16 } else { 0 } | (1 << 20);
        self.w.extend_from_slice(&[pkt3(COPY_DATA, 4), ctrl, src as u32, (src >> 32) as u32, dst as u32, (dst >> 32) as u32]);
    }

    /// COPY_DATA from the free-running GPU clock, distinct from an EOP timestamp.
    pub fn copy_timestamp(&mut self, dst: u64, wide: bool) {
        const CLOCK_SOURCE: u32 = 9;
        const MEMORY_DESTINATION: u32 = 5 << 8;
        const CONFIRM_WRITE: u32 = 1 << 20;
        let control = CLOCK_SOURCE | MEMORY_DESTINATION | CONFIRM_WRITE | (u32::from(wide) << 16);
        self.w.extend_from_slice(&[pkt3(COPY_DATA, 4), control, 0, 0, dst as u32, (dst >> 32) as u32]);
    }

    /// CP DMA copy of `bytes` from `src` to `dst` through L2 (DMA_DATA, gfx11's 32 KiB less
    /// a 32-byte alignment per packet). Each packet waits for earlier writes it may read
    /// (RAW_WAIT); the last also holds later packets until the copy is done (CP_SYNC).
    pub fn dma_copy(&mut self, src: u64, dst: u64, bytes: u64) {
        self.dma_copy_on_ring(src, dst, bytes, false);
    }

    fn dma_copy_on_ring(&mut self, src: u64, dst: u64, bytes: u64, mec: bool) {
        const MAX: u64 = 32767 & !31;
        let mut off = 0;
        while off < bytes {
            let n = (bytes - off).min(MAX);
            let last = off + n == bytes;
            // MEC DMA synchronizes implicitly, without the ME/PFP sync flag.
            let header = (3 << 20) | (3 << 29) | if last && !mec { 1 << 31 } else { 0 };
            let raw_wait = if mec { 0 } else { 1 << 30 };
            let (s, d) = (src + off, dst + off);
            self.w.extend_from_slice(&[pkt3(DMA_DATA, 5), header, s as u32, (s >> 32) as u32, d as u32, (d >> 32) as u32, n as u32 | raw_wait]);
            off += n;
        }
    }

    /// Memmove semantics from individually non-overlapping, synchronized DMA
    /// copies. Move the high end first when the destination starts inside the
    /// source. The caller caps the number of overlap segments.
    pub(crate) fn dma_move(&mut self, src: u64, dst: u64, bytes: u64, mec: bool) {
        let gap = src.abs_diff(dst);
        if gap == 0 {
            return;
        }
        let mut copied = 0;
        while copied < bytes {
            let len = (bytes - copied).min(gap);
            let at = if dst > src { bytes - copied - len } else { copied };
            self.dma_copy_on_ring(src + at, dst + at, len, mec);
            copied += len;
        }
    }

    /// CP DMA fill of `bytes` (a multiple of 4) at `dst` with the dword `value` (DMA_DATA with
    /// SRC_SEL DATA), as `dma_copy`.
    pub fn dma_fill(&mut self, dst: u64, bytes: u64, value: u32) {
        self.dma_fill_on_ring(dst, bytes, value, false);
    }

    pub(crate) fn dma_fill_on_ring(&mut self, dst: u64, bytes: u64, value: u32, mec: bool) {
        const MAX: u64 = 32767 & !31;
        let mut off = 0;
        while off < bytes {
            let n = (bytes - off).min(MAX);
            let last = off + n == bytes;
            let header = (3 << 20) | (2 << 29) | if last && !mec { 1 << 31 } else { 0 };
            let raw_wait = if mec { 0 } else { 1 << 30 };
            let d = dst + off;
            self.w.extend_from_slice(&[pkt3(DMA_DATA, 5), header, value, 0, d as u32, (d >> 32) as u32, n as u32 | raw_wait]);
            off += n;
        }
    }

    /// Waits until `(mem[va] & mask) cmp reference` (32-bit memory poll).
    pub fn wait_mem(&mut self, va: u64, reference: u32, mask: u32, cmp: Cmp) {
        // MEM_SPACE 1 = memory, ENGINE ME; poll interval 4 (Mesa's).
        self.w.extend_from_slice(&[pkt3(WAIT_REG_MEM, 5), (cmp as u32) | (1 << 4), va as u32, (va >> 32) as u32, reference, mask, 4]);
    }

    /// The compute state and DISPATCH_DIRECT for one dispatch.
    pub fn dispatch(&mut self, d: &Dispatch) {
        self.dispatch_state(d);
        // FORCE_START_AT_000 added; the guest's other bits kept, CS_W32_EN (bit 15) included.
        self.w.extend_from_slice(&[pkt3(DISPATCH_DIRECT, 3) | SHADER_TYPE_CS, d.groups[0], d.groups[1], d.groups[2], d.initiator | 4]);
    }

    /// A dispatch whose group counts the GPU reads at `args` (three dwords) when it runs
    /// (`d.groups` unused). `mec`: on a compute ring, which takes the address in the packet;
    /// the graphics ring takes it as the dispatch-indirect base (radv's two forms).
    pub fn dispatch_indirect(&mut self, d: &Dispatch, args: u64, mec: bool) {
        self.dispatch_state(d);
        if mec {
            self.w.extend_from_slice(&[pkt3(DISPATCH_INDIRECT, 2) | SHADER_TYPE_CS, args as u32, (args >> 32) as u32, d.initiator | 4]);
        } else {
            // SET_BASE, base index 1: the dispatch-indirect base.
            self.w.extend_from_slice(&[pkt3(SET_BASE, 2) | SHADER_TYPE_CS, 1, args as u32, (args >> 32) as u32]);
            self.w.extend_from_slice(&[pkt3(DISPATCH_INDIRECT, 1) | SHADER_TYPE_CS, 0, d.initiator | 4]);
        }
    }

    fn dispatch_state(&mut self, d: &Dispatch) {
        use reg::*;
        self.sh(COMPUTE_PGM_LO, &[(d.code_va >> 8) as u32, (d.code_va >> 40) as u32]);
        self.sh(COMPUTE_PGM_RSRC1, &[d.rsrc1, d.rsrc2]);
        self.sh(COMPUTE_PGM_RSRC3, &[d.rsrc3]);
        self.sh(COMPUTE_START_X, &[0, 0, 0, d.threads[0], d.threads[1], d.threads[2]]);
        self.sh(COMPUTE_RESOURCE_LIMITS, &[0, 0xffff_ffff, 0xffff_ffff, d.tmpring]);
        self.sh(COMPUTE_STATIC_THREAD_MGMT_SE2, &[0xffff_ffff, 0xffff_ffff]);
        self.sh(COMPUTE_STATIC_THREAD_MGMT_SE4, &[0, 0, 0, 0]);
        self.sh(COMPUTE_DISPATCH_INTERLEAVE, &[64]);
        self.sh(COMPUTE_DISPATCH_TUNNEL, &[0]);
        if !d.user.is_empty() {
            self.sh(COMPUTE_USER_DATA_0, &d.user);
        }
    }

    /// Pads to a multiple of `align` dwords (the kernel's IB size alignment) with header-only
    /// NOPs (Mesa's PKT3_NOP_PAD).
    pub fn pad(&mut self, align: usize) {
        while self.w.len() % align != 0 {
            self.w.push(NOP_PAD);
        }
    }
}

/// PKT3 NOP with count 0x3fff: a one-dword NOP.
pub const NOP_PAD: u32 = pkt3(NOP, 0x3fff);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indirect_dispatch_forms() {
        let d = Dispatch { code_va: 0x1_0000, rsrc1: 0, rsrc2: 0, rsrc3: 0, threads: [64, 1, 1], groups: [0; 3], tmpring: 0, user: Vec::new(), initiator: 1 };
        let mut mec = Ib::new(false);
        mec.dispatch_indirect(&d, 0x12_3456_7890, true);
        assert_eq!(mec.w[mec.w.len() - 4..], [pkt3(DISPATCH_INDIRECT, 2) | SHADER_TYPE_CS, 0x3456_7890, 0x12, 5]);
        let mut gfx = Ib::new(false);
        gfx.dispatch_indirect(&d, 0x12_3456_7890, false);
        assert_eq!(gfx.w[gfx.w.len() - 7..], [pkt3(SET_BASE, 2) | SHADER_TYPE_CS, 1, 0x3456_7890, 0x12, pkt3(DISPATCH_INDIRECT, 1) | SHADER_TYPE_CS, 0, 5]);
    }

    #[test]
    fn full_acquire_size_tracks_ring_on_both_generations() {
        for (gfx12, gcr) in [(false, 0xc3b0), (true, 0xc180)] {
            for (mec, high) in [(false, 0xff_ffff), (true, 0xff)] {
                let mut ib = Ib::for_ring(gfx12, mec);
                for _ in 0..2 {
                    ib.cs_partial_flush();
                    ib.acquire_inv();
                }
                let pair = [0xc0004600, 0x407, 0xc0065800, 0, u32::MAX, high, 0, 0, 10, gcr];
                assert_eq!(ib.w, pair.repeat(2));
            }
        }
    }

    #[test]
    #[ignore = "native AMD GPU under gpu.lock with DS_NATIVE_ACO"]
    fn gpu_repeated_compute_barriers() {
        use crate::{device::Device, program::aco, queue::{Engine, GpuBuf, Queue}, sync::QueueId};
        use std::{sync::Arc, time::Duration};
        let dev = Arc::new(Device::open_owned(128).unwrap());
        let gfx = dev.info.gfx.unwrap();
        let code = GpuBuf::shader_data(&dev, 4096, true).unwrap();
        let data = GpuBuf::new(&dev, 65536, false, false).unwrap();
        let tags = GpuBuf::with(&dev, 65536, false, false, true).unwrap();
        // Each workgroup writes its lane numbers to a separate row.
        let rsrc2 = (2 << 1) | (1 << 7);
        let program = aco::bridge().unwrap().lift(gfx, "s_lshl_b32 s3, s2, 8
v_lshlrev_b32 v1, 2, v0
v_add_nc_u32 v1, s3, v1
global_store_dword v1, v0, s[0:1]
s_endpgm
", Some(rsrc2), 0).unwrap();
        code.write(0, &program.code.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
        for (lane, engine) in [Engine::Gfx, Engine::Compute { ring: 0 }].into_iter().enumerate() {
            let mut queue = Queue::new(&dev, QueueId(lane as u8), engine).unwrap();
            data.write(0, &[0xff; 65536]);
            tags.write(0, &[0; 4096]);
            let mut ib = Ib::for_ring(gfx.is_gfx12(), lane != 0);
            ib.acquire_inv();
            for n in 0..20 {
                let base = data.va + n * 2048;
                ib.dispatch(&Dispatch {
                    code_va: code.va, rsrc1: ((program.vgprs.max(1) - 1) / 4) | (0xc0 << 12) | (1 << 25),
                    rsrc2, rsrc3: 0, tmpring: 0, initiator: 1, groups: [8, 1, 1], threads: [64, 1, 1],
                    user: vec![base as u32, (base >> 32) as u32],
                });
                ib.release(tags.va + n * 16, Some(n + 1), true, false);
                for _ in 0..2 {
                    ib.cs_partial_flush();
                    ib.acquire_inv();
                }
                ib.write_data(tags.va + n * 16 + 8, &[n as u32 + 1, 0]);
            }
            let t = queue.submit(&mut ib, &[], 0).unwrap();
            assert!(queue.wait(t.seq, Duration::from_secs(2)).unwrap());
            for n in 0..20 {
                assert_eq!(tags.read_u64(n * 16), n + 1);
                assert_eq!(tags.read_u64(n * 16 + 8), n + 1);
                for i in (0..512).step_by(2) {
                    assert_eq!(data.read_u64(n * 2048 + i * 4), (i % 64) | (((i + 1) % 64) << 32));
                }
            }
        }
    }

    #[test]
    fn cache_invalidation_scope() {
        for (gfx12, full, warm) in [(false, 0xc3b0, 0x0380), (true, 0xc180, 0x0180)] {
            let mut ib = Ib::new(gfx12);
            ib.acquire_inv();
            assert_eq!(ib.w[7], full);
            // An L2 invalidate never goes without its write-back (GL2_INV 14 with GL2_WB 15;
            // GLM_INV 5 with GLM_WB 4 before gfx12).
            assert_eq!(ib.w[7] >> 14 & 1, ib.w[7] >> 15 & 1);
            if !gfx12 { assert_eq!(ib.w[7] >> 5 & 1, ib.w[7] >> 4 & 1); }
            ib.acquire_cache(CacheInvalidate { l2: false, ..CacheInvalidate::CONSERVATIVE });
            assert_eq!(ib.w[15], warm);
            assert_eq!(ib.w[15] & 0xc030, 0, "no L2 or GLM bits without an L2 invalidate");
            assert_eq!(ib.gl2_invalidates, 1);
            ib.acquire_cache(CacheInvalidate { instruction: true, scalar: false, vector: false, l2: false });
            assert_eq!(ib.w[23], 1);
            assert_eq!(ib.gl2_invalidates, 1);
        }
    }

    #[test]
    fn conservative_acquire_matches_radv_l2_bits() {
        // RADV's own gfx1151 preamble acquire (gfx.rs, captured): GCR 0xc3b1. Ours differs only
        // in GLI_INV (instruction cache), which the conservative scope does not take.
        let mut ib = Ib::new(false);
        ib.acquire_inv();
        assert_eq!(ib.w[7] | 1, 0x0000_c3b1);
    }

    #[test]
    fn packets() {
        let mut ib = Ib::new(false);
        ib.sh(reg::COMPUTE_PGM_LO, &[1, 2]);
        assert_eq!(ib.w, vec![pkt3(SET_SH_REG, 2) | SHADER_TYPE_CS, 0x20C, 1, 2]);
        ib.w.clear();
        ib.write_data(0x10_0000_0004, &[7]);
        assert_eq!(ib.w[0] >> 16 & 0x3fff, 3);
        assert_eq!(ib.w.len(), 5);
        ib.pad(8);
        assert_eq!(ib.w.len(), 8);
        let mut d = Ib::new(true);
        d.release(0x1000, Some(5), false, true);
        assert_eq!(d.w.len(), 8);
        assert_eq!(d.w[2] >> 29, 1);
        d.pad(8);
        assert_eq!(d.w.len(), 8);
        d.w.push(0);
        d.pad(8);
        assert_eq!(d.w.len(), 16);
    }
}
