//! A window's page on the card, through the real command processor: what one program writes by a
//! binding, the next loads by an address it computes, and the game's memory has it afterwards.
//! Two controls run the same programs without a window: `DS_BORROW_PLACES=0` at the same kind of
//! address (written through working copies), `DS_WINDOW_AT=span` at one the mirror always holds.
use super::*;
use crate::{hle::libs::agc_cmd as agc, mem};
use rdna::asm::{Asm, Src::*};

const SIZE: u64 = 0x1_0000;
/// The words of the page the writer stores, and one it does not.
const WRITTEN: [usize; 2] = [0, 5];
const LEFT: usize = 2;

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

/// Stores s4 to the `WRITTEN` words of the buffer in s0..3.
fn writer() -> u64 {
    let mut c = Asm::new();
    c.vop1("v_mov_b32", 1, S(4));
    for w in WRITTEN {
        c.mubuf("buffer_store_dword", 1, 0, 0, I(0), 4 * w as u16, false, false);
    }
    c.end();
    copy(&c.words(), "window fixture writer")
}
/// Takes an address from the buffer in s0..3, loads the words `WRITTEN` and `LEFT` from there and
/// stores them to the buffer in s4..7.
fn reader() -> u64 {
    let mut c = Asm::new();
    c.mubuf("buffer_load_dword", 0, 0, 0, I(0), 0, false, false);
    c.mubuf("buffer_load_dword", 1, 0, 0, I(0), 4, false, false);
    c.sopp("s_waitcnt", 0);
    for (k, w) in WRITTEN.into_iter().chain([LEFT]).enumerate() {
        c.global("global_load_dword", 2 + k as u16, 0, 0, None, 4 * w as i16);
    }
    c.sopp("s_waitcnt", 0);
    for k in 0..3 {
        c.mubuf("buffer_store_dword", 2 + k, 0, 4, I(0), 4 * k, false, false);
    }
    c.end();
    copy(&c.words(), "window fixture reader")
}
fn dispatch(cb: &mut Vec<u32>, program: u64, user: &[u32]) {
    for (at, words) in [(0x207, &[1, 1, 1][..]), (0x20c, &[(program >> 8) as u32, (program >> 40) as u32]), (0x212, &[rundispatch::RSRC1_TITLE, (user.len() as u32) << 1]), (0x240, user)] {
        packet(cb, 0x76, &[&[at], words].concat());
    }
    packet(cb, 0x15, &[1, 1, 1, 0x41]);
    // (The title's wait between two dispatches: CS_PARTIAL_FLUSH.)
    packet(cb, 0x46, &[0x407]);
}
/// Submits `cb` and returns once all of it is on the card, or done, with the label it sets at its end.
fn start(cb: &[u32]) -> (u64, u64, u32) {
    let memory = rundispatch::guest(1 << 20, "window fixture long command buffer").unwrap();
    assert!(4 * cb.len() + 4096 < 1 << 20);
    let label = copy(&[0], "window fixture completion");
    put(memory, cb);
    let mut state = [memory, memory + (1 << 20), memory + 4 * cb.len() as u64, memory + (1 << 20), 0, 0, 0, 0];
    let st = state.as_mut_ptr() as u64;
    assert_ne!(unsafe { agc::sceAgcCbReleaseMem(st, 0x28, 0, 0, 0, label, 1, 1, 0, 0, 0, 0) }, 0);
    let words = ((state[2] - memory) / 4) as u32;
    let before = exec::submitted_seq();
    submit(GFX, vec![(memory, words)]);
    let (q, t) = (queue(GFX), std::time::Instant::now());
    while q.done.load(std::sync::atomic::Ordering::SeqCst) < q.submitted.load(std::sync::atomic::Ordering::SeqCst) || exec::submitted_seq() == before {
        assert!(t.elapsed().as_secs() < 30, "not submitted");
        std::hint::spin_loop();
    }
    (label, memory, words)
}
fn finish(cb: &[u32]) {
    let memory = rundispatch::guest(65536, "window fixture command buffer").unwrap();
    let label = copy(&[0], "window fixture completion");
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
fn a_program_loads_by_address_what_the_card_wrote_in_a_window() {
    unsafe { for (k, v) in [("DS_GPU", "1"), ("DS_FE2", "1"), ("DS_TRACK", "1"), ("DS_GPU_CHECKPOINTS", "1")] { std::env::set_var(k, v); } }
    mem::reserve_guest_range().unwrap();
    // (What video memory holds is write-protected: the test's own writes fault, as a title's do.)
    #[cfg(unix)]
    let _stack = crate::platform::signals::SignalStack::new().unwrap();
    #[cfg(unix)]
    crate::platform::signals::ensure_installed().unwrap();
    assert!(tune::set("par", 0));
    // (None is made where pages are held: Windows.)
    let in_span = std::env::var("DS_WINDOW_AT").is_ok_and(|v| v == "span");
    let windowed = tune::borrow_places() && !fe2::c4_wanted() && !in_span;
    let chunk = 1u64 << resident::SLOT_SHIFT;
    let prot = mem::PROT_CPU_READ | mem::PROT_CPU_WRITE | mem::PROT_GPU_READ | mem::PROT_GPU_WRITE;
    // The title reserves a gigabyte past the span and maps a little of it.
    let block = {
        let mut m = mem::MEM.lock();
        let at = m.find_free(if in_span { resident::MIRROR_BASE + 512 * chunk } else { resident::MIRROR_END + 64 * chunk }, 16 * chunk, chunk, rdna::translate::PT_SPACE).unwrap();
        m.map(at, 16 * chunk, mem::VmaKind::Reserved, 0, 0, 0, "reserved").unwrap()
    };
    borrowed::made_for(block, 16 * chunk);
    let a = block + 2 * chunk + 0x3_0000;
    let map = || mem::MEM.lock().map(a, SIZE, mem::VmaKind::Internal, prot, 0, 0, "window fixture").unwrap();
    map();
    assert_eq!(borrowed::get().is_some(), windowed);
    if windowed {
        assert_eq!(fe2::in_span(a, SIZE), tune::borrow_open() == 2, "open before anything asked for it, or not");
        assert!(pagetable::open_borrowed(a, SIZE) && fe2::in_span(a, SIZE));
        assert!(borrowed::get().unwrap().borrowed().1 <= resident::TESTS_FROM, "not the self-tests' pages");
    }
    let (write, read) = (writer(), reader());
    let pointer = copy(&[a as u32, (a >> 32) as u32], "window fixture pointer");
    let out = copy(&[0; 16], "window fixture output");
    let by_binding = |v: u32| [&rdna::conformance::raw_buffer(a, SIZE as u32)[..], &[v]].concat();
    let by_address = [rdna::conformance::raw_buffer(pointer, 8), rdna::conformance::raw_buffer(out, 16)].concat();
    let seen = || [word(out), word(out + 4), word(out + 8)];
    let page = || WRITTEN.into_iter().chain([LEFT]).map(|w| word(a + 4 * w as u64)).collect::<Vec<_>>();
    let fill = |v: u32| put(a, &(0..1024).map(|i| v + i).collect::<Vec<_>>());
    let run = |parts: &[(u64, &[u32])]| {
        put(out, &[0xdead_beef; 4]);
        let mut cb = Vec::new();
        for (p, user) in parts {
            dispatch(&mut cb, *p, user);
        }
        finish(&cb);
    };
    // (Memory no binding names is brought in after a read of it missed: here before one does.)
    let bring = || {
        exec::import_missed(a);
        assert!(exec::window_of(a).is_some(), "imported");
    };
    // (The card is up once something ran.)
    run(&[(write, &[&rdna::conformance::raw_buffer(out, 64)[..], &[1]].concat())]);
    assert_eq!(word(out), 1);
    // Memory the driver would not import: what the card wrote is stored by the CPU after the batch
    // (`fe2::record_fallback`). Forced for every range not imported yet, so this alone runs then.
    if std::env::var("DS_FB_FORCE").is_ok_and(|v| v == "1") {
        let stored = || fe2::UNIMPORTED_WB[0].load(std::sync::atomic::Ordering::Relaxed);
        for round in 0..4u32 {
            let (old, v) = (0x7A00_0000 + (round << 12), 0x7B00_0000 + round);
            // (Memory of its own each time: once remapped, an address is imported again at once.)
            let at = a + (8 << 20) * (round as u64 + 1);
            mem::MEM.lock().map(at, SIZE, mem::VmaKind::Internal, prot, 0, 0, "window fixture").unwrap();
            put(at, &(0..1024).map(|i| old + i).collect::<Vec<_>>());
            let before = stored();
            run(&[(write, &[&rdna::conformance::raw_buffer(at, SIZE as u32)[..], &[v]].concat())]);
            assert_eq!([0, 5, 2].map(|w| word(at + 4 * w)), [v, v, old + 2], "round {round}: stored without an import");
            assert!(stored() > before, "round {round}: by the fallback");
        }
        eprintln!("WINDOW_CARD_EQUAL windowed={windowed} in_span={in_span} without an import");
        return;
    }
    bring();
    fill(0xAAAA_0000);
    run(&[(read, &by_address)]);
    assert_eq!(seen(), [0xAAAA_0000, 0xAAAA_0005, 0xAAAA_0002], "the CPU's words, before anything was written");
    // Written by a binding, loaded by address, in one batch.
    run(&[(write, &by_binding(0x1111)), (read, &by_address)]);
    assert_eq!(seen(), [0x1111, 0x1111, 0xAAAA_0002], "in the writer's batch");
    assert_eq!(page(), [0x1111, 0x1111, 0xAAAA_0002], "in the game's memory: the marked words alone");
    // (Where the card wrote: only the window's place in video memory shows it went there. The
    // write-back's own counters are copied from the card once in many batches.)
    let in_mirror = |want: u32| {
        if windowed || in_span {
            eprintln!("WINDOW asks video memory for {want:x}");
            let m = resident::readback_now(a, 4).unwrap();
            assert_eq!(u32::from_le_bytes(m[..4].try_into().unwrap()), want, "written in video memory");
        }
    };
    in_mirror(0x1111);
    run(&[(read, &by_address)]);
    assert_eq!(seen(), [0x1111, 0x1111, 0xAAAA_0002], "in a later batch");
    eprintln!("WINDOW the CPU writes");
    // (What programs read by address in the span is learned once a flip: a flip's step. Until then
    // such a read can find old words. A window's pages count as read from the start.)
    if in_span {
        pagetable::note_regions();
    }
    // The CPU's own words after that, and the card's over them again.
    fill(0xBBBB_0000);
    run(&[(read, &by_address)]);
    assert_eq!(seen(), [0xBBBB_0000, 0xBBBB_0005, 0xBBBB_0002], "what the CPU wrote since");
    run(&[(read, &by_address), (write, &by_binding(0x2222)), (read, &by_address)]);
    assert_eq!((seen(), page()), ([0x2222, 0x2222, 0xBBBB_0002], vec![0x2222, 0x2222, 0xBBBB_0002]));
    in_mirror(0x2222);
    // The command processor's own writes, each between a program's and a load by address, in one
    // batch: a word, a fill, a copy into the page and one out of it (the newest words, which the
    // write-back has not brought to the game's memory yet).
    eprintln!("WINDOW the command processor writes");
    let halves = |a: u64| [a as u32, (a >> 32) as u32];
    let word_to = |cb: &mut Vec<u32>, at: u64, v: u32| packet(cb, 0x37, &[&[5 << 8][..], &halves(at), &[v]].concat());
    let fill_with = |cb: &mut Vec<u32>, at: u64, v: u32, n: u32| packet(cb, 0x50, &[&[2 << 29, v, 0][..], &halves(at), &[n]].concat());
    let copy_to = |cb: &mut Vec<u32>, from: u64, to: u64, n: u32| packet(cb, 0x50, &[&[0][..], &halves(from), &halves(to), &[n]].concat());
    // (Memory of a title's, in the span: from elsewhere the CPU copies, after the batch.)
    let title = |name: &str| {
        let mut m = mem::MEM.lock();
        let at = m.find_free(resident::MIRROR_BASE + 256 * chunk, SIZE, chunk, resident::MIRROR_END).unwrap();
        m.map(at, SIZE, mem::VmaKind::Internal, prot, 0, 0, name).unwrap()
    };
    let (source, target) = (title("window fixture source"), title("window fixture target"));
    put(source, &(0..1024).map(|i| 0x5A00_0000 + i).collect::<Vec<_>>());
    for round in 0..4u32 {
        let v = 0x6000_0000 + (round << 8);
        let go = |what: &str, middle: &dyn Fn(&mut Vec<u32>), want: [u32; 3]| {
            put(out, &[0xdead_beef; 4]);
            let mut cb = Vec::new();
            dispatch(&mut cb, write, &by_binding(v));
            middle(&mut cb);
            dispatch(&mut cb, read, &by_address);
            finish(&cb);
            assert_eq!((seen(), page()), (want, want.to_vec()), "round {round}: {what}");
            in_mirror(want[0]);
        };
        go("a word", &|cb| word_to(cb, a + 4 * LEFT as u64, v + 1), [v, v, v + 1]);
        go("a word over the program's", &|cb| word_to(cb, a, v + 2), [v + 2, v, v + 1]);
        go("a fill", &|cb| fill_with(cb, a, v + 3, 4096), [v + 3; 3]);
        go("a copy into it", &|cb| copy_to(cb, source, a, 4096), [0x5A00_0000, 0x5A00_0005, 0x5A00_0002]);
        go("a copy out of it", &|cb| copy_to(cb, a, target, 4096), [v, v, 0x5A00_0002]);
        assert_eq!([0, 5, 2].map(|w| word(target + 4 * w)), [v, v, 0x5A00_0002], "round {round}: what was copied out");
    }
    eprintln!("WINDOW other memory at the address");
    // Other memory at the same address.
    map();
    bring();
    fill(0xCCCC_0000);
    run(&[(read, &by_address)]);
    assert_eq!(seen(), [0xCCCC_0000, 0xCCCC_0005, 0xCCCC_0002], "the new memory");
    run(&[(write, &by_binding(0x3333)), (read, &by_address)]);
    assert_eq!((seen(), page()), ([0x3333, 0x3333, 0xCCCC_0002], vec![0x3333, 0x3333, 0xCCCC_0002]));
    in_mirror(0x3333);
    // Again, and the very words the card wrote to the memory before: the new memory gets them too.
    map();
    bring();
    fill(0xDDDD_0000);
    run(&[(write, &by_binding(0x3333)), (read, &by_address)]);
    assert_eq!((seen(), page()), ([0x3333, 0x3333, 0xDDDD_0002], vec![0x3333, 0x3333, 0xDDDD_0002]), "the same words into new memory");
    in_mirror(0x3333);
    // Other memory at the address while work with the old one runs: what that work stores belongs
    // into the old memory, nothing of it into the new. (Two blocks of physical memory: mapped anew
    // without one, the address may get the very memory it had.)
    let blocks = [0; 2].map(|_: u64| mem::MEM.lock().dmem_allocate(0, mem::DMEM_SIZE, SIZE, SIZE, 3).unwrap());
    assert_ne!(blocks[0], blocks[1]);
    // (As a title's calls change a mapping. Whether work was still running then.)
    let to = |k: usize| {
        let mut m = mem::lock_image_mapping_write(&[(a, SIZE)]);
        let running = exec::completed_seq() < exec::submitted_seq();
        m.map(a, SIZE, mem::VmaKind::Direct, prot, blocks[k], 0, "window fixture").unwrap();
        running
    };
    let mut caught = 0;
    for round in 0..8u32 {
        let (old, new) = (0xEE00_0000 + (round << 12), 0xEF00_0000 + (round << 12));
        to(0);
        fill(old);
        bring();
        let mut cb = Vec::new();
        for _ in 0..4000 {
            dispatch(&mut cb, write, &by_binding(0x4444));
        }
        let (label, memory, words) = start(&cb);
        caught += to(1) as u32;
        fill(new);
        rundispatch::wait_label(label, memory, words).unwrap();
        enqueue(GFX, Vec::new(), Some(Ctl::Finish));
        bring();
        run(&[(read, &by_address)]);
        let clean = [new, new + 5, new + 2];
        assert_eq!((seen(), page()), (clean, clean.to_vec()), "round {round}, {caught} caught: old work stored into the new memory");
        run(&[(write, &by_binding(0x5555)), (read, &by_address)]);
        assert_eq!((seen(), page()), ([0x5555, 0x5555, new + 2], vec![0x5555, 0x5555, new + 2]), "round {round}: the new memory is used");
        in_mirror(0x5555);
        to(0);
        assert_eq!(page(), [0x4444, 0x4444, old + 2], "round {round}, {caught} caught: the old work's words in the old memory");
    }
    eprintln!("WINDOW remapped with old work on the card in {caught} of 8 rounds");
    // By the borrowed address itself: the same memory, and the runtime knows of it.
    if let Some(w) = borrowed::get() {
        let s = w.span_of(a).unwrap();
        put(pointer, &[s as u32, (s >> 32) as u32]);
        run(&[(read, &by_address)]);
        pagetable::note_regions();
        eprintln!("WINDOW borrowed address read: {:x?}, noted {}", seen(), pagetable::programs_read(s, s + 4096));
        assert!(pagetable::programs_read(s, s + 4096), "noted");
        eprintln!("WINDOW {}", pagetable::audit_outside());
    }
    eprintln!("WINDOW_CARD_EQUAL windowed={windowed} in_span={in_span}");
}
