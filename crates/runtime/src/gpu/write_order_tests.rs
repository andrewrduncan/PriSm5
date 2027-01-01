//! The order of a program's writes and the command processor's on the card: what a program stored
//! through a working copy (memory outside the mirror's span) must not come back over a later write.
use super::*;
use crate::{hle::libs::agc_cmd as agc, mem};
use rdna::asm::{Asm, Src::*};

/// The card and guest memory, as a run has them. (Its result is kept for the test's length.)
#[cfg(unix)]
fn ready() -> crate::platform::signals::SignalStack {
    unsafe { for (k, v) in [("DS_GPU", "1"), ("DS_FE2", "1"), ("DS_TRACK", "1"), ("DS_GPU_CHECKPOINTS", "1")] { std::env::set_var(k, v); } }
    mem::reserve_guest_range().unwrap();
    let stack = crate::platform::signals::SignalStack::new().unwrap();
    crate::platform::signals::ensure_installed().unwrap();
    stack
}
#[cfg(not(unix))]
fn ready() {
    unsafe { for (k, v) in [("DS_GPU", "1"), ("DS_FE2", "1"), ("DS_TRACK", "1"), ("DS_GPU_CHECKPOINTS", "1")] { std::env::set_var(k, v); } }
    mem::reserve_guest_range().unwrap();
}

fn packet(cb: &mut Vec<u32>, op: u32, words: &[u32]) {
    cb.push(0xc000_0000 | ((words.len() as u32 - 1) << 16) | op << 8);
    cb.extend_from_slice(words);
}
fn host(at: u64) -> *mut u32 {
    platform::guestspace::host(at) as *mut u32
}
fn put(at: u64, words: &[u32]) {
    // SAFETY: callers use their own allocations, between finished submissions.
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), host(at), words.len()) };
}
fn word(at: u64) -> u32 {
    // SAFETY: as in `put`.
    unsafe { std::ptr::read_volatile(host(at)) }
}
fn copy(words: &[u32], name: &str) -> u64 {
    let at = rundispatch::guest(4 * words.len() as u64, name).unwrap();
    put(at, words);
    at
}

fn dispatch(cb: &mut Vec<u32>, program: u64, user: &[u32]) {
    for (at, words) in [(0x207, &[1, 1, 1][..]), (0x20c, &[(program >> 8) as u32, (program >> 40) as u32]), (0x212, &[rundispatch::RSRC1_TITLE, (user.len() as u32) << 1]), (0x240, user)] {
        packet(cb, 0x76, &[&[at], words].concat());
    }
    packet(cb, 0x15, &[1, 1, 1, 0x41]);
    // (The title's wait between two dispatches: CS_PARTIAL_FLUSH.)
    packet(cb, 0x46, &[0x407]);
}
fn finish(cb: &[u32]) {
    let memory = rundispatch::guest(65536, "write order fixture command buffer").unwrap();
    let label = copy(&[0], "write order fixture completion");
    put(memory, cb);
    let mut state = [memory, memory + 65536, memory + 4 * cb.len() as u64, memory + 65536, 0, 0, 0, 0];
    let st = state.as_mut_ptr() as u64;
    assert_ne!(unsafe { agc::sceAgcCbReleaseMem(st, 0x28, 0, 0, 0, label, 1, 1, 0, 0, 0, 0) }, 0);
    let words = ((state[2] - memory) / 4) as u32;
    submit(GFX, vec![(memory, words)]);
    enqueue(GFX, Vec::new(), Some(Ctl::Finish));
    rundispatch::wait_label(label, memory, words).unwrap();
}

#[test]
#[ignore = "requires Vulkan, DS_SECTIONS=1 and DS_TRACK=1; run alone under the GPU turn"]
fn a_write_over_a_programs_words_stays_over_them() {
    let _stack = ready();
    assert!(tune::set("par", 0));
    let prot = mem::PROT_CPU_READ | mem::PROT_CPU_WRITE | mem::PROT_GPU_READ | mem::PROT_GPU_WRITE;
    let a = {
        let mut m = mem::MEM.lock();
        let at = m.find_free(resident::MIRROR_END + (4 << 30), 1 << 16, 1 << 16, rdna::translate::PT_SPACE).unwrap();
        m.map(at, 1 << 16, mem::VmaKind::Internal, prot, 0, 0, "write order fixture").unwrap()
    };
    // Stores s4 to words 0 and 5 of the buffer in s0..3.
    let mut c = Asm::new();
    c.vop1("v_mov_b32", 1, S(4));
    for w in [0, 5] {
        c.mubuf("buffer_store_dword", 1, 0, 0, I(0), 4 * w, false, false);
    }
    c.end();
    let write = copy(&c.words(), "write order fixture writer");
    let halves = |a: u64| [a as u32, (a >> 32) as u32];
    let page = || [0, 5, 2].map(|w| word(a + 4 * w));
    for round in 0..4u32 {
        let v = 0x6000_0000 + (round << 8);
        for (what, op, words, want) in [
            ("nothing", 0, vec![], [v, v, 0xAAAA_0002]),
            ("a word", 0x37, [&[5 << 8][..], &halves(a), &[v + 1]].concat(), [v + 1, v, 0xAAAA_0002]),
            ("a fill", 0x50, [&[2 << 29, v + 2, 0][..], &halves(a), &[4096]].concat(), [v + 2; 3]),
        ] {
            // (Word 5 holds what the program stores there already: a merge leaves such a word out.)
            put(a, &(0..1024).map(|i| if i == 5 { v } else { 0xAAAA_0000 + i }).collect::<Vec<_>>());
            let mut cb = Vec::new();
            dispatch(&mut cb, write, &[&rdna::conformance::raw_buffer(a, 1 << 16)[..], &[v]].concat());
            if op != 0 {
                packet(&mut cb, op, &words);
            }
            finish(&cb);
            assert_eq!(page(), want, "round {round}: {what} after the program");
        }
    }
    eprintln!("WRITE_ORDER_CARD_EQUAL");
}

/// A memory copy of an odd length (`tune odd_copies`) behind a program that writes its source: by
/// the card as by the CPU, the target holds the copied bytes and keeps the two behind the end, for
/// guest memory and for a program that reads it. In the mirror's span, out of it and outside it.
#[test]
#[ignore = "requires Vulkan, DS_SECTIONS=1 and DS_TRACK=1; run alone under the GPU turn"]
fn an_odd_copys_bytes_land_and_no_more() {
    const LEN: u32 = 0x1002;
    const LAST: u32 = LEN / 4;
    let _stack = ready();
    assert!(tune::set("par", 0));
    let outside = || {
        let prot = mem::PROT_CPU_READ | mem::PROT_CPU_WRITE | mem::PROT_GPU_READ | mem::PROT_GPU_WRITE;
        let mut m = mem::MEM.lock();
        let at = m.find_free(resident::MIRROR_END + (4 << 30), 1 << 16, 1 << 16, rdna::translate::PT_SPACE).unwrap();
        m.map(at, 1 << 16, mem::VmaKind::Internal, prot, 0, 0, "odd copy fixture").unwrap()
    };
    // Stores s4 to the first word, the one the copy ends in and the one behind it, of the buffer in
    // s0..3. (The offset field holds 12 bits: the far words' base comes in s5.)
    let mut c = Asm::new();
    c.vop1("v_mov_b32", 1, S(4));
    c.vop1("v_mov_b32", 2, S(5));
    c.mubuf("buffer_store_dword", 1, 0, 0, I(0), 0, false, false);
    for k in [0, 4] {
        c.mubuf("buffer_store_dword", 1, 2, 0, I(0), k, true, false);
    }
    c.end();
    let write = copy(&c.words(), "odd copy fixture writer");
    // The same three words of the buffer in s0..3 to the one in s4..7.
    let mut c = Asm::new();
    c.vop1("v_mov_b32", 2, S(8));
    c.mubuf("buffer_load_dword", 3, 0, 0, I(0), 0, false, false);
    c.mubuf("buffer_load_dword", 4, 2, 0, I(0), 0, true, false);
    c.mubuf("buffer_load_dword", 5, 2, 0, I(0), 4, true, false);
    c.sopp("s_waitcnt", 0);
    for k in 0..3 {
        c.mubuf("buffer_store_dword", 3 + k, 0, 4, I(0), 4 * k, false, false);
    }
    c.end();
    let read = copy(&c.words(), "odd copy fixture reader");
    let halves = |a: u64| [a as u32, (a >> 32) as u32];
    let sharp = |a: u64| rdna::conformance::raw_buffer(a, 1 << 16);
    let title = |name| rundispatch::title_memory(1 << 16, name).unwrap();
    // (A source above the mirror stays with the CPU, as for even lengths.)
    let places = [
        ("in the span", title("odd copy source"), title("odd copy target"), true),
        ("out of the span", title("odd copy source"), outside(), true),
        ("outside it", outside(), outside(), false),
    ];
    for (place, src, dst, card) in places {
        let out = rundispatch::guest(65536, "odd copy seen").unwrap();
        for round in 0..4u32 {
            for odd in [0, 1] {
                assert!(tune::set("odd_copies", odd));
                let v = 0x6123_4567 + (round << 8) + odd as u32;
                put(src, &(0..2048).map(|i| 0xAAAA_0000 + i).collect::<Vec<_>>());
                put(dst, &(0..2048).map(|i| 0xBBBB_0000 + i).collect::<Vec<_>>());
                put(out, &[0; 3]);
                let by_card = cp::DMA_ORDERED[2].load(Ordering::Relaxed);
                let mut cb = Vec::new();
                dispatch(&mut cb, write, &[&sharp(src)[..], &[v, 4 * LAST]].concat());
                packet(&mut cb, 0x50, &[&[0][..], &halves(src), &halves(dst), &[LEN]].concat());
                dispatch(&mut cb, read, &[&sharp(dst)[..], &sharp(out), &[4 * LAST]].concat());
                finish(&cb);
                let want = [v, (0xBBBB_0000 + LAST) & 0xFFFF_0000 | v & 0xFFFF, 0xBBBB_0000 + LAST + 1];
                let what = format!("{place}, round {round}, odd_copies {odd}");
                assert_eq!([0, LAST, LAST + 1].map(|w| word(dst + 4 * w as u64)), want, "guest memory, {what}");
                assert_eq!([0, 1, 2].map(|w| word(out + 4 * w)), want, "the program's view, {what}");
                assert_eq!((word(dst + 4), word(dst + 4 * (LAST as u64 - 1))), (0xAAAA_0001, 0xAAAA_0000 + LAST - 1), "the words between, {what}");
                assert_eq!(cp::DMA_ORDERED[2].load(Ordering::Relaxed) - by_card, (card && odd == 1) as u64, "who copied, {what}");
            }
        }
    }
    eprintln!("ODD_COPY_CARD_EQUAL");
}
