//! Whether a dispatch's result is in guest memory when the CPU sees the label behind it, with work
//! of the same batch behind that label (`tune label_merges`).
use super::*;
use crate::{hle::libs::agc_cmd as agc, mem};
use rdna::asm::{Asm, Src::*};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

fn packet(cb: &mut Vec<u32>, op: u32, words: &[u32]) {
    cb.push(0xc000_0000 | ((words.len() as u32 - 1) << 16) | op << 8);
    cb.extend_from_slice(words);
}
fn guest(words: &[u32], name: &str) -> u64 {
    let at = rundispatch::guest((4 * words.len() as u64).max(4096), name).unwrap();
    // SAFETY: a fresh mapped guest allocation of at least this size.
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), platform::guestspace::host(at) as *mut u32, words.len()) };
    at
}
fn word(at: u64) -> u32 {
    // SAFETY: one of this test's allocations.
    unsafe { std::ptr::read_volatile(platform::guestspace::host(at) as *const u32) }
}
fn dispatch(cb: &mut Vec<u32>, program: u64, user: &[u32], groups: u32) {
    let mut sh = |at: u32, words: &[u32]| packet(cb, 0x76, &[&[at], words].concat());
    sh(0x207, &[64, 1, 1]);
    sh(0x20c, &[(program >> 8) as u32, (program >> 40) as u32]);
    sh(0x212, &[rundispatch::RSRC1_TITLE, 6 << 1]);
    sh(0x240, user);
    packet(cb, 0x15, &[groups, 1, 1, 0x41]);
}
/// The cache action of the labels: the L2's write-back (GL2_WB), what a title asks for when the CPU
/// reads a shader's output at the label.
const WRITE_BACK: u32 = 1 << 9;
/// Submits `cb` with a label at its end, and `after` behind the label.
fn send(cb: &[u32], after: &[u32]) -> (u64, u64, u32) {
    let label = guest(&[0], "race completion");
    let memory = rundispatch::guest(65536, "race command buffer").unwrap();
    // SAFETY: a fresh allocation, larger than any of these buffers.
    unsafe { std::ptr::copy_nonoverlapping(cb.as_ptr(), platform::guestspace::host(memory) as *mut u32, cb.len()) };
    let mut state = [memory, memory + 65536, memory + 4 * cb.len() as u64, memory + 65536, 0, 0, 0, 0];
    assert_ne!(unsafe { agc::sceAgcCbReleaseMem(state.as_mut_ptr() as u64, 0x28, WRITE_BACK, 0, 0, label, 1, 1, 0, 0, 0, 0) }, 0);
    // SAFETY: the same allocation, behind the label's packet.
    unsafe { std::ptr::copy_nonoverlapping(after.as_ptr(), platform::guestspace::host(state[2]) as *mut u32, after.len()) };
    let words = ((state[2] - memory) / 4) as u32 + after.len() as u32;
    submit(GFX, vec![(memory, words)]);
    (label, memory, words)
}

/// Adds one to the word of the buffer in s[0:3] in each of its 64 items.
fn adder() -> u64 {
    let mut a = Asm::new();
    a.vop1("v_mov_b32", 0, I(1));
    a.mubuf("buffer_atomic_add", 0, 0, 0, I(0), 0, false, false);
    a.end();
    guest(&a.words(), "race writer")
}

/// `rounds` times: a dispatch adds to `sum`, a label follows, long work of the same batch comes
/// behind the label. Returns the rounds whose sum was not there when the label was seen, and those
/// whose sum had not come 2 s later either.
fn run(program: u64, sum: u64, count: u64, rounds: u32) -> (u32, u32) {
    let (mut late, mut lost) = (0, 0);
    for _ in 0..rounds {
        let want = word(sum).wrapping_add(64);
        let (mut cb, mut after) = (Vec::new(), Vec::new());
        dispatch(&mut cb, program, &rdna::conformance::raw_buffer(sum, 4), 1);
        for _ in 0..2 {
            dispatch(&mut after, program, &rdna::conformance::raw_buffer(count, 4), 4096);
        }
        let label = send(&cb, &after);
        enqueue(GFX, Vec::new(), Some(Ctl::Finish));
        // (Looked at without a pause: `wait_label` looks every 200 us and misses most late sums.)
        let since = Instant::now();
        while word(label.0) == 0 && since.elapsed().as_secs() < 30 {
            std::hint::spin_loop();
        }
        let seen = word(sum);
        rundispatch::wait_label(label.0, label.1, label.2).unwrap();
        if seen != want {
            late += 1;
            let since = Instant::now();
            while word(sum) != want && since.elapsed().as_secs() < 2 {
                std::thread::yield_now();
            }
            lost += (word(sum) != want) as u32;
        }
    }
    (late, lost)
}

#[test]
#[ignore = "requires Vulkan and DS_SECTIONS=1; run alone under the GPU turn"]
fn results_are_there_with_their_label() {
    // (DS_FEED_GPU=0: when a batch goes to the card must not depend on how idle it is.)
    unsafe { for (k, v) in [("DS_GPU", "1"), ("DS_FE2", "1"), ("DS_TRACK", "1"), ("DS_GPU_CHECKPOINTS", "1"), ("DS_FEED_GPU", "0")] { std::env::set_var(k, v); } }
    mem::reserve_guest_range().unwrap();
    assert!(crate::sections::on() && tune::set("par", 0));
    let (program, sum, count) = (adder(), guest(&[0], "race sum"), guest(&[0], "race count"));
    assert!(tune::set("label_merges", 0));
    let off = run(program, sum, count, 100);
    assert_eq!(exec::LABELS_OPEN[2].load(Relaxed), 0, "switched off nothing is merged for a label");
    assert!(tune::set("label_merges", 1));
    let on = run(program, sum, count, 100);
    let merged = exec::LABELS_OPEN[2].load(Relaxed);
    // Every merge refused, at the label and at the batch's close: whole copies take their place.
    let before = exec::MERGES_REFUSED.load(Relaxed);
    exec::REFUSE_MERGES.store(true, Relaxed);
    let refused = run(program, sum, count, 20);
    exec::REFUSE_MERGES.store(false, Relaxed);
    let refusals = exec::MERGES_REFUSED.load(Relaxed) - before;
    eprintln!("LABEL RACE (late, lost) of 100 rounds: off {off:?}, on {on:?}; of 20 with merges refused {refused:?}; {merged} labels merged first, {refusals} merges refused");
    assert_eq!(off.1, 0, "switched off a sum comes late, not never");
    assert!(merged >= 100, "the labels took the way asked for");
    assert_eq!(on, (0, 0), "every sum is there with its label");
    assert!(refusals >= 20, "each round's merge was refused");
    assert_eq!(refused, (0, 0), "refused merges lose nothing");
}
