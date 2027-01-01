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

/// What one program reads of a hole, of the piece behind it and of the hole again after a store to
/// both, and the word it stored behind the hole as the title reads it. `before`: another program
/// read the middle while the title still had memory there. `late`: the program runs, the helper does
/// a job for the hole, and the program runs again (what that one read is given).
fn through_a_hole(before: bool, late: bool) -> ([u32; 3], u32) {
    unsafe { for (k, v) in [("DS_GPU", "1"), ("DS_FE2", "1")] { std::env::set_var(k, v); } }
    // (As in a game: this thread's write to a page the runtime watches is answered, not fatal.)
    #[cfg(unix)]
    crate::platform::signals::ensure_installed().unwrap();
    crate::mem::reserve_guest_range().unwrap();
    assert!(gpu::tune::set("par", 0) && gpu::tune::set("hole_pieces", 64));
    use rdna::asm::{Asm, Src::*};
    let mem = |len, name| super::title_memory(len, name).unwrap();
    let put = |a: u64, v: &[u32]| unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), ::platform::guestspace::host(a) as *mut u32, v.len()) };
    let read = |a: u64| unsafe { std::ptr::read_volatile(::platform::guestspace::host(a) as *const u32) };
    let buf = mem(4 * PIECE, "hole buffer").next_multiple_of(PIECE);
    let (middle, behind) = (PIECE + PIECE / 2, 2 * PIECE + 0x100);
    put(buf + middle, &[OLD; 8]);
    put(buf + behind, &[FAR; 8]);
    let out = mem(0x10000, "hole output");
    put(out, &[0xfeed_cafe; 16]);
    let program = |stores: bool| {
        let mut a = Asm::new();
        a.vop1("v_mov_b32", 1, L(NEW));
        a.vop1("v_mov_b32", 2, L(middle as u32));
        a.vop1("v_mov_b32", 3, L(behind as u32));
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
    let (first, second) = (program(false), program(true));
    let run = |code: u64, buf: u64| {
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
    };
    // (The first submission opens the card: one on a buffer of its own, which leaves this one's place
    // in the mirror as it is. It lies above it: what is bound ahead goes upward.)
    let other = mem(4 * PIECE, "whole buffer").next_multiple_of(PIECE);
    put(other + middle, &[FAR; 8]);
    put(other + behind, &[OLD; 8]);
    assert_eq!(run(first, other), [FAR, OLD, FAR], "a whole buffer");
    if before {
        assert_eq!(run(first, buf), [OLD, FAR, OLD], "the whole buffer while it has its memory");
    }
    crate::mem::lock_image_mapping_write(&[(buf + PIECE, PIECE)]).unmap_range(buf + PIECE, buf + 2 * PIECE);
    assert!(gpu::fe2::on() && gpu::fe2::in_span(buf, 3 * PIECE), "the buffer lies in the mirror");
    let mut got = run(second, buf);
    if late {
        assert_eq!(got, [0, FAR, 0], "before the helper's job");
        gpu::resident::back_ahead_late(buf + PIECE, PIECE);
        put(buf + behind + 16, &[0]);
        got = run(second, buf);
    }
    eprintln!("hole: had memory {before}; read {got:x?}; behind it {:#x}", read(buf + behind + 16));
    (got, read(buf + behind + 16))
}
