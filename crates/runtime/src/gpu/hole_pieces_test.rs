//! `tune hole_pieces`: a buffer with unmapped memory in its middle, bound past it.
use super::*;
use crate::gpu;
use crate::hle::libs::agc_cmd as agc;

const PIECE: u64 = 4 << 20;
const OLD: u32 = 0x5a5a_1111;
const FAR: u32 = 0x2468_1357;
const NEW: u32 = 0x1357_9bdf;

/// The title never had memory in the hole: the piece behind it is read and stored to, the hole
/// reads 0 and keeps no store.
#[test]
#[ignore = "requires a Vulkan card whose sparse buffers read 0 without memory; run alone under the machine turn lock"]
fn the_piece_behind_a_hole_is_read_and_stored_to() {
    let (out, far) = through_a_hole(false, false);
    assert_eq!(out, [0, FAR, 0], "the hole, the piece behind it, the hole after a store to it");
    assert_eq!(far, NEW, "the store behind the hole is the title's to read");
}

/// The title had memory there that a program read, and gave it up: the mirror still holds the old
/// words. Nothing of them is read, and no store stays there.
#[test]
#[ignore = "requires a Vulkan card whose sparse buffers read 0 without memory; run alone under the machine turn lock"]
fn a_hole_that_had_memory_shows_nothing_of_it() {
    let (out, _) = through_a_hole(true, false);
    assert_eq!((out[0], out[2]), (0, 0), "the hole, and after a store to it (the piece behind it: {:#x})", out[1]);
}

/// The helper that binds ahead comes to a job for the hole only after a buffer was bound past it
/// (queued while the title still had memory there): the hole stays without memory, and the next
/// program is bound past it as the first one was.
#[test]
#[ignore = "requires a Vulkan card whose sparse buffers read 0 without memory; run alone under the machine turn lock"]
fn a_late_job_of_the_helper_leaves_the_hole_empty() {
    let (out, far) = through_a_hole(false, true);
    assert_eq!(out, [0, FAR, 0], "the hole, the piece behind it, the hole after a store to it");
    assert_eq!(far, NEW, "the store behind the hole is the title's to read");
}

/// The title gave the middle up after a program had read it: once the mirror's old pages there have
/// lost their memory the buffer is bound past the hole. Then ranges declared over the hole ask for
/// memory (a clear of a whole buffer does): the hole stays one. A claim that fails takes nothing of
/// it away either. When the title has memory there again it is read and stored to like any.
#[test]
#[ignore = "requires a Vulkan card whose sparse buffers read 0 without memory; run alone under the machine turn lock"]
fn a_hole_loses_its_old_memory_and_stays_one_until_the_title_maps_it() {
    use std::sync::atomic::Ordering;
    let t = Hole::new();
    assert_eq!(t.run(t.first), [OLD, FAR, OLD], "the whole buffer while it has its memory");
    t.unmap();
    let cut = t.run(t.second);
    assert_eq!((cut[0], cut[2]), (0, 0), "the hole shows nothing old");
    gpu::resident::take_back_holes_now();
    assert_eq!(t.again(), [0, FAR, 0], "its old pages gone: bound past it");
    assert_eq!(t.stored(), NEW);
    let (a, b) = (t.buf + PIECE, t.buf + 2 * PIECE);
    assert!(gpu::resident::all_noted_empty(a, b));
    gpu::resident::back(t.buf, 3 * PIECE).unwrap();
    assert!(gpu::resident::all_noted_empty(a, b), "a range declared over the hole took the note off");
    assert_eq!(t.again(), [0, FAR, 0], "after a range declared over the hole");
    t.map();
    gpu::resident::FAIL_A_CLAIM.store(true, Ordering::Release);
    assert!(gpu::resident::back(a, PIECE).is_err(), "the claim that fails");
    assert!(gpu::resident::all_noted_empty(a, b), "a failed claim took the note off");
    t.put(MIDDLE, &[OLD + 1; 8]);
    assert_eq!(t.again(), [OLD + 1, FAR, NEW], "mapped again: read and stored to");
}

/// A range declared over the whole buffer asks the guest's mappings; before it has the lock of the
/// mirror's blocks a hole is noted in it: the first of all, then one the title makes only then. Both
/// stay without memory (CODEX-MW4's reading of ee758ca8).
#[test]
#[ignore = "requires a Vulkan card whose sparse buffers read 0 without memory; run alone under the machine turn lock"]
fn a_hole_noted_while_a_range_over_it_is_placed_stays_one() {
    use std::sync::atomic::{AtomicU32, Ordering};
    static NOTED: AtomicU32 = AtomicU32::new(0);
    let t = Hole::new();
    let (a, b) = (t.buf + PIECE, t.buf + 2 * PIECE);
    t.unmap();
    assert!(!gpu::resident::holes_noted(), "no hole before");
    *gpu::resident::AFTER_ASKING.lock() = Some(Box::new(move || NOTED.store(gpu::resident::without_memory(a, b) as u32, Ordering::Release)));
    gpu::resident::back(t.buf, 3 * PIECE).unwrap();
    assert_eq!(NOTED.swap(0, Ordering::AcqRel), 1, "noted between the look and the lock");
    assert!(gpu::resident::all_noted_empty(a, b), "the first hole was given memory");
    assert_eq!(t.again(), [0, FAR, 0], "the first hole");
    // The title has memory there again, and gives it up once it was asked.
    t.map();
    let (buf, out, first, second) = (t.buf, t.out, t.first, t.second);
    *gpu::resident::AFTER_ASKING.lock() = Some(Box::new(move || {
        Hole { buf, out, first, second }.unmap();
        NOTED.store(gpu::resident::without_memory(a, b) as u32, Ordering::Release);
    }));
    gpu::resident::back(t.buf, 3 * PIECE).unwrap();
    assert_eq!(NOTED.load(Ordering::Acquire), 1, "noted again");
    assert!(gpu::resident::all_noted_empty(a, b), "a hole was given memory by an old look at the mappings");
    assert_eq!(t.again(), [0, FAR, 0], "the hole made after the look");
}

/// Another thread holds the guest's mappings while ranges over a hole are placed: none is refused (a
/// refused one was bound as zeros). Memory the title has there again is backed; a hole given memory
/// so loses it once a buffer meets it, and is bound past again.
#[test]
#[ignore = "requires a Vulkan card whose sparse buffers read 0 without memory; run alone under the machine turn lock"]
fn a_range_over_a_hole_is_placed_while_the_mappings_are_held() {
    let t = Hole::new();
    let (a, b) = (t.buf + PIECE, t.buf + 2 * PIECE);
    t.unmap();
    assert_eq!(t.run(t.second), [0, FAR, 0], "the hole");
    assert!(gpu::resident::all_noted_empty(a, b));
    let given = || [4, 5, 6].map(|k: usize| gpu::resident::HOLE_PAGES[k].load(std::sync::atomic::Ordering::Relaxed));
    let before = given();
    while_held(a, || gpu::resident::back(t.buf, 3 * PIECE)).expect("a range declared over the hole");
    let after = given();
    assert_eq!((after[0] - before[0], after[1] - before[1]), (1, 0), "placements without an answer");
    assert!(after[2] > before[2], "the hole's pages given memory are counted");
    t.run(t.second);
    gpu::resident::take_back_holes_now();
    assert_eq!(t.again(), [0, FAR, 0], "a hole again");
    t.map();
    t.put(MIDDLE, &[OLD + 1; 8]);
    while_held(a, || gpu::resident::back(a, PIECE)).expect("memory the title has again");
    assert!(gpu::resident::backed_now(a, PIECE));
    assert_eq!(t.again(), [OLD + 1, FAR, NEW], "mapped again: read and stored to");
}

/// The title maps a hole again whose old pages are on their way out, and nothing binds them (a
/// program may find them through the page table): they keep their memory.
#[test]
#[ignore = "requires a Vulkan card whose sparse buffers read 0 without memory; run alone under the machine turn lock"]
fn a_hole_mapped_again_before_its_pages_are_gone_keeps_them() {
    let t = Hole::new();
    let a = t.buf + PIECE;
    assert_eq!(t.run(t.first), [OLD, FAR, OLD], "the whole buffer while it has its memory");
    t.unmap();
    t.run(t.second);
    assert!(!gpu::resident::backed_now(a, PIECE), "on their way out");
    t.map();
    gpu::resident::take_back_holes_now();
    assert!(gpu::resident::backed_now(a, PIECE), "the title's pages lost their memory");
    t.unmap();
    t.run(t.second);
    assert!(!gpu::resident::backed_now(a, PIECE), "given up once more: on their way out again");
}

/// The hole begins and ends inside pages of the mirror's: those stay the title's, with their memory
/// and its words, while a buffer over the hole is bound and the pages between lose theirs.
#[test]
#[ignore = "requires a Vulkan card whose sparse buffers read 0 without memory; run alone under the machine turn lock"]
fn the_pages_at_a_holes_edges_stay_the_titles() {
    const PART: u64 = 0x8000;
    let t = Hole::new();
    let (a, b) = (t.buf + PIECE + PART, t.buf + 2 * PIECE - PART);
    assert_eq!(t.run(t.first), [OLD, FAR, OLD], "the whole buffer while it has its memory");
    crate::mem::lock_image_mapping_write(&[(a, b - a)]).unmap_range(a, b);
    t.run(t.second);
    let edges = || gpu::resident::backed_now(a - PART, PART) && gpu::resident::backed_now(b, PART);
    assert!(edges(), "an edge was put on its way out");
    assert!(!gpu::resident::backed_now(t.buf + MIDDLE, 4), "the middle stays");
    gpu::resident::take_back_holes_now();
    assert!(edges(), "an edge lost its memory");
}

/// What `f` gives while another thread holds the guest's mappings.
fn while_held<T>(a: u64, f: impl FnOnce() -> T) -> T {
    let (held, done) = (std::sync::Barrier::new(2), std::sync::Barrier::new(2));
    std::thread::scope(|s| {
        s.spawn(|| {
            let _g = crate::mem::lock_image_mapping_write(&[(a, PIECE)]);
            held.wait();
            done.wait();
        });
        held.wait();
        assert!(crate::mem::try_mapping_read().is_none(), "the mappings are not held");
        let r = f();
        done.wait();
        r
    })
}

/// What one program reads of a hole, of the piece behind it and of the hole again after a store to
/// both, and the word it stored behind the hole as the title reads it. `before`: another program
/// read the middle while the title still had memory there. `late`: the program runs, the helper does
/// a job for the hole, and the program runs again (what that one read is given).
fn through_a_hole(before: bool, late: bool) -> ([u32; 3], u32) {
    let t = Hole::new();
    if before {
        assert_eq!(t.run(t.first), [OLD, FAR, OLD], "the whole buffer while it has its memory");
    }
    t.unmap();
    let mut got = t.run(t.second);
    if late {
        assert_eq!(got, [0, FAR, 0], "before the helper's job");
        gpu::resident::back_ahead_late(t.buf + PIECE, PIECE);
        got = t.again();
    }
    eprintln!("hole: had memory {before}; read {got:x?}; behind it {:#x}", t.stored());
    (got, t.stored())
}

const MIDDLE: u64 = PIECE + PIECE / 2;
const BEHIND: u64 = 2 * PIECE + 0x100;

/// A buffer of three pieces, one program that reads its middle and its last piece, and one that
/// stores there too.
struct Hole {
    buf: u64,
    out: u64,
    first: u64,
    second: u64,
}

fn read(a: u64) -> u32 {
    unsafe { std::ptr::read_volatile(::platform::guestspace::host(a) as *const u32) }
}

fn put(a: u64, v: &[u32]) {
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), ::platform::guestspace::host(a) as *mut u32, v.len()) }
}

fn mem(len: u64, name: &'static str) -> u64 {
    super::title_memory(len, name).unwrap()
}

impl Hole {
    fn new() -> Hole {
        unsafe { for (k, v) in [("DS_GPU", "1"), ("DS_FE2", "1")] { std::env::set_var(k, v); } }
        // (As in a game: this thread's write to a page the runtime watches is answered, not fatal.)
        #[cfg(unix)]
        crate::platform::signals::ensure_installed().unwrap();
        crate::mem::reserve_guest_range().unwrap();
        assert!(gpu::tune::set("par", 0) && gpu::tune::set("hole_pieces", 64));
        use rdna::asm::{Asm, Src::*};
        let buf = mem(4 * PIECE, "hole buffer").next_multiple_of(PIECE);
        put(buf + MIDDLE, &[OLD; 8]);
        put(buf + BEHIND, &[FAR; 8]);
        let out = mem(0x10000, "hole output");
        put(out, &[0xfeed_cafe; 16]);
        let program = |stores: bool| {
            let mut a = Asm::new();
            a.vop1("v_mov_b32", 1, L(NEW));
            a.vop1("v_mov_b32", 2, L(MIDDLE as u32));
            a.vop1("v_mov_b32", 3, L(BEHIND as u32));
            a.mubuf("buffer_load_dword", 5, 2, 0, I(0), 0, true, false);
            a.mubuf("buffer_load_dword", 6, 3, 0, I(0), 0, true, false);
            a.sopp("s_waitcnt", 0);
            if stores {
                a.mubuf("buffer_store_dword", 1, 2, 0, I(0), 0, true, false);
                a.mubuf("buffer_store_dword", 1, 3, 0, I(0), 16, true, false);
                a.sopp("s_waitcnt", 0);
            }
            a.mubuf("buffer_load_dword", 7, 2, 0, I(0), 0, true, false);
            a.sopp("s_waitcnt", 0);
            for k in 0..3u16 {
                a.mubuf("buffer_store_dword", 5 + k, 0, 4, I(0), 4 * k, false, false);
            }
            a.end();
            let w = a.words();
            let at = mem(w.len() as u64 * 4, "hole program");
            put(at, &w);
            at
        };
        let t = Hole { buf, out, first: program(false), second: program(true) };
        // (The first submission opens the card: one on a buffer of its own, which leaves this one's
        // place in the mirror as it is. It lies above it: what is bound ahead goes upward.)
        let other = mem(4 * PIECE, "whole buffer").next_multiple_of(PIECE);
        put(other + MIDDLE, &[FAR; 8]);
        put(other + BEHIND, &[OLD; 8]);
        assert_eq!(t.run_on(t.first, other), [FAR, OLD, FAR], "a whole buffer");
        t
    }

    fn put(&self, at: u64, v: &[u32]) {
        put(self.buf + at, v);
    }

    fn unmap(&self) {
        let (a, b) = (self.buf + PIECE, self.buf + 2 * PIECE);
        crate::mem::lock_image_mapping_write(&[(a, PIECE)]).unmap_range(a, b);
        assert!(gpu::fe2::on() && gpu::fe2::in_span(self.buf, 3 * PIECE), "the buffer lies in the mirror");
    }

    fn map(&self) {
        let a = self.buf + PIECE;
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        crate::mem::lock_image_mapping_write(&[(a, PIECE)]).map(a, PIECE, crate::mem::VmaKind::Internal, prot, 0, 0, "hole mapped again").unwrap();
    }

    /// The word the storing program left behind the hole, as the title reads it.
    fn stored(&self) -> u32 {
        read(self.buf + BEHIND + 16)
    }

    /// The storing program once more, its word behind the hole cleared before.
    fn again(&self) -> [u32; 3] {
        put(self.buf + BEHIND + 16, &[0]);
        self.run(self.second)
    }

    fn run(&self, code: u64) -> [u32; 3] {
        self.run_on(code, self.buf)
    }

    fn run_on(&self, code: u64, buf: u64) -> [u32; 3] {
        let out = self.out;
        let label = mem(0x1000, "hole completion");
        put(label, &[0]);
        let cb_mem = mem(0x10000, "hole command buffer");
        let mut cb = [cb_mem, cb_mem + 0x10000, cb_mem, cb_mem + 0x10000, 0, 0, 0u64, 0];
        let cbp = cb.as_mut_ptr() as u64;
        let set = |off: u32, v: &[u32]| unsafe { agc::sceAgcCbSetShRegisterRangeDirect(cbp, off, v.as_ptr(), v.len() as u32) };
        let mut ok = set(NUM_THREAD_X, &[1, 1, 1]) != 0;
        ok &= set(RESOURCE_LIMITS, &[0]) != 0;
        ok &= set(PGM_LO, &[(code >> 8) as u32, (code >> 40) as u32]) != 0;
        ok &= set(PGM_RSRC1, &[RSRC1_TITLE, 8 << 1]) != 0;
        let mut user = rdna::conformance::raw_buffer(buf, 3 * PIECE as u32).to_vec();
        user.extend_from_slice(&rdna::conformance::raw_buffer(out, 0x1000));
        ok &= set(USER_DATA_0, &user) != 0;
        ok &= unsafe { agc::sceAgcCbDispatch(cbp, 1, 1, 1, 0) } != 0;
        ok &= unsafe { agc::sceAgcCbReleaseMem(cbp, 0x28, 0, 0, 0, label, 1, 1, 0, 0, 0, 0) } != 0;
        assert!(ok);
        let dwords = ((unsafe { std::ptr::read_volatile((cbp + 16) as *const u64) } - cb_mem) / 4) as u32;
        gpu::submit(gpu::GFX, vec![(cb_mem, dwords)]);
        gpu::enqueue(gpu::GFX, Vec::new(), Some(gpu::Ctl::Finish));
        super::wait_label(label, cb_mem, dwords).unwrap();
        [read(out), read(out + 4), read(out + 8)]
    }
}
