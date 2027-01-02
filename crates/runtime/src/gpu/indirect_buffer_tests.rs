//! The real command processor: one shader writes a record outside the mirror, the next draw uses it.
use super::*;
use crate::{hle::libs::agc_cmd as agc, mem};
use rdna::asm::{Asm, Mods, Src::*};
use std::sync::atomic::Ordering::Relaxed;

const SIDE: usize = 16;
/// Of 64 atomic adds to one word each, in `busy_dispatches()` dispatches: the producer's batch has
/// to outlast the recording of a draw whose pipelines may still have to be made.
const BUSY_GROUPS: u32 = 60_000;
fn busy_dispatches() -> u32 {
    std::env::var("DS_TEST_BUSY").ok().and_then(|v| v.parse().ok()).unwrap_or(60)
}
fn packet(cb: &mut Vec<u32>, op: u32, words: &[u32]) {
    cb.push(0xc000_0000 | ((words.len() as u32 - 1) << 16) | op << 8);
    cb.extend_from_slice(words);
}
fn export(a: &mut Asm, target: u32, pixel: bool) {
    a.raw(&[0xf800_000f | target << 4 | 1 << 11 | (pixel as u32) << 12, 0x0302_0100]);
}
fn copy(words: &[u32], name: &str) -> u64 {
    let at = rundispatch::guest(4 * words.len() as u64, name).unwrap();
    // SAFETY: fresh mapped guest allocation of this size.
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), platform::guestspace::host(at) as *mut u32, words.len()) };
    at
}
fn put(at: u64, words: &[u32]) {
    // SAFETY: every caller uses its allocation, after the previous request completed.
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), platform::guestspace::host(at) as *mut u32, words.len()) };
}
fn programs() -> ((u64, u64), u64, u64) {
    let mut v = Asm::new();
    v.vop2("v_lshlrev_b32", 0, I(1), 5);
    v.vop2("v_and_b32", 0, I(2), 0);
    v.vop2("v_and_b32", 1, I(2), 5);
    for r in [0, 1] {
        v.vop1("v_cvt_f32_u32", r, V(r));
        v.vop2("v_mul_f32", r, L(2f32.to_bits()), r);
        v.vop2("v_add_f32", r, L((-1f32).to_bits()), r);
    }
    // (The start instance, in the first user word: four screens down for each.)
    v.vop1("v_cvt_f32_u32", 4, S(8));
    v.vop2("v_mul_f32", 4, L(4f32.to_bits()), 4);
    v.vop2("v_add_f32", 1, V(4), 1);
    v.vop1("v_mov_b32", 2, L(0.5f32.to_bits()));
    v.vop1("v_mov_b32", 3, L(1f32.to_bits()));
    export(&mut v, 12, false);
    v.end();
    let vs = copy(&v.words(), "indirect fixture vertex program");
    let mut p = Asm::new();
    p.vop1("v_cvt_u32_f32", 4, V(0));
    p.vop1("v_cvt_u32_f32", 5, V(1));
    p.vop3("v_mad_u32_u24", 5, &[V(5), I(SIDE as i32), V(4)], Mods::default());
    p.vop2("v_lshlrev_b32", 6, I(2), 5);
    p.vop1("v_mov_b32", 0, I(1));
    p.mubuf("buffer_atomic_add", 0, 6, 0, I(0), 0, true, false);
    for r in 0..4 { p.vop1("v_mov_b32", r, L(1f32.to_bits())); }
    export(&mut p, 0, true);
    p.end();
    let ps = copy(&p.words(), "indirect fixture pixel program");
    let mut c = Asm::new();
    c.vop1("v_mov_b32", 0, I(3));
    for r in 1..4 { c.vop1("v_mov_b32", r, I(0)); }
    c.mubuf("buffer_store_dwordx4", 0, 0, 0, I(0), 0, false, false);
    c.sopp("s_waitcnt", 0);
    c.vop1("v_mov_b32", 0, S(4));
    c.mubuf("buffer_atomic_add", 0, 0, 0, I(0), 4, false, false);
    // (Behind the plain record, unread by its draw: the rest of two indexed ones, 20 bytes each,
    // whose first is the plain one with a zero more.)
    for (at, r) in [(16, 1), (20, 4), (28, 1), (32, 1)] {
        c.vop1("v_mov_b32", 4, I(3));
        c.mubuf("buffer_store_dword", r, 0, 0, I(0), at, false, false);
    }
    c.mubuf("buffer_store_dword", 1, 0, 0, I(0), 24, false, false);
    c.sopp("s_waitcnt", 0);
    c.vop1("v_mov_b32", 5, S(4));
    c.mubuf("buffer_atomic_add", 5, 0, 0, I(0), 24, false, false);
    // (The second indexed record's start instance.)
    c.vop1("v_mov_b32", 6, S(5));
    c.mubuf("buffer_store_dword", 6, 0, 0, I(0), 36, false, false);
    c.end();
    let mut b = Asm::new();
    b.vop1("v_mov_b32", 0, I(1));
    b.mubuf("buffer_atomic_add", 0, 0, 0, I(0), 0, false, false);
    b.end();
    ((copy(&c.words(), "indirect fixture record writer"), copy(&b.words(), "indirect fixture busy program")), vs, ps)
}
/// `indexed`: two indexed records behind the plain one's place, both from the same dispatch (each
/// `instances`; the second draw finds its producer handed over by the first, and still running:
/// `busy` counts long after the records are written, in the same batch).
fn draw(programs: (u64, u64), vs: u64, ps: u64, args: u64, instances: u32, indexed: bool) -> Vec<u32> {
    draw_as(programs, vs, ps, args, instances, indexed, None)
}
/// `bundle`: the two indexed records by one multi-draw packet: (the second's start instance, which
/// the vertex program reads, the indices the bound buffer holds).
fn draw_as((writer, busy): (u64, u64), vs: u64, ps: u64, args: u64, instances: u32, indexed: bool, bundle: Option<(u32, u32)>) -> Vec<u32> {
    put(args, &[0xdead_beef; 10]);
    let indices = copy(&[0, 1, 2, 0], "indirect fixture indices");
    let out = copy(&vec![0; SIDE * SIDE], "indirect fixture pixel counts");
    let target = rundispatch::guest(1 << 20, "indirect fixture target").unwrap();
    let label = copy(&[0], "indirect fixture completion");
    let mut cb = Vec::new();
    let sh = |cb: &mut Vec<u32>, at, words: &[u32]| packet(cb, 0x76, &[&[at], words].concat());
    let mut make = Vec::new();
    sh(&mut make, 0x207, &[1, 1, 1]);
    sh(&mut make, 0x20c, &[(writer >> 8) as u32, (writer >> 40) as u32]);
    sh(&mut make, 0x212, &[rundispatch::RSRC1_TITLE, 6 << 1]);
    let mut user = rdna::conformance::raw_buffer(args, 40).to_vec();
    user.push(instances);
    user.push(bundle.map_or(0, |b| b.0));
    sh(&mut make, 0x240, &user);
    packet(&mut make, 0x15, &[1, 1, 1, 0x41]);
    let count = copy(&[0], "indirect fixture count");
    if indexed {
        sh(&mut make, 0x207, &[64, 1, 1]);
        sh(&mut make, 0x20c, &[(busy >> 8) as u32, (busy >> 40) as u32]);
        sh(&mut make, 0x240, &rdna::conformance::raw_buffer(count, 4));
        for _ in 0..busy_dispatches() {
            packet(&mut make, 0x15, &[BUSY_GROUPS, 1, 1, 0x41]);
        }
    }
    if !indexed {
        cb.append(&mut make);
    }
    let half = (SIDE as f32 / 2.0).to_bits();
    let whole = (SIDE as u32) << 16 | SIDE as u32;
    for (at, value) in [
        (0x28c60, (target >> 8) as u32), (0x28e40, (target >> 40) as u32),
        (0x28c6c, 0), (0x28c70, 10 << 2), (0x28c74, 0),
        (0x28ec0, (SIDE as u32 - 1) << 14 | (SIDE as u32 - 1)), (0x28ee0, 1 << 24),
        (0x28238, 15), (0x2823c, 15), (0x28808, 0xcc0010), (0x28780, 0),
        (0x28800, 0), (0x2880c, 0), (0x28040, 0), (0x28044, 0),
        (0x28714, 9), (0x286cc, 0x300), (0x286d0, 0x300), (0x286d8, 0),
        (0x28b54, 0x2002000), (0x28818, 0x43f), (0x28810, 1 << 19), (0x28814, 0),
        (0x28408, 0), (0x2843c, half), (0x28440, half),
        (0x28444, half | 0x80000000), (0x28448, half), (0x2844c, 1f32.to_bits()), (0x28450, 0),
        (0x28030, 0), (0x28034, whole), (0x28204, 1 << 31), (0x28208, whole),
        (0x28240, 1 << 31), (0x28244, whole), (0x28250, 1 << 31), (0x28254, whole),
        (0x282d0, 0), (0x282d4, 1f32.to_bits()),
    ] { packet(&mut cb, 0x69, &[(at - 0x28000) / 4, value]); }
    sh(&mut cb, 0xc8, &[(vs >> 8) as u32, (vs >> 40) as u32]);
    sh(&mut cb, 0x88, &[0, 0, rundispatch::RSRC1_TITLE, 1 << 1]);
    sh(&mut cb, 0x8c, &[0]);
    sh(&mut cb, 0x08, &[(ps >> 8) as u32, (ps >> 40) as u32, rundispatch::RSRC1_TITLE, 4 << 1]);
    sh(&mut cb, 0x0c, &rdna::conformance::raw_buffer(out, (SIDE * SIDE * 4) as u32));
    packet(&mut cb, 0x79, &[0x242, 4]);
    packet(&mut cb, 0x2f, &[1]);
    if indexed {
        // (One direct draw before the producer: a new target is loaded at its first use, and that
        // waits for the open batch. The producer's batch must not be that one.)
        packet(&mut cb, 0x2d, &[3, 2]);
        cb.append(&mut make);
    }
    packet(&mut cb, 0x11, &[1, args as u32, (args >> 32) as u32]);
    if indexed {
        packet(&mut cb, 0x79, &[0x243, 1]);
        packet(&mut cb, 0x26, &[indices as u32, (indices >> 32) as u32]);
        packet(&mut cb, 0x13, &[bundle.map_or(3, |b| b.1)]);
        if bundle.is_some() {
            packet(&mut cb, 0x38, &[0, 0, 0x8c, 0, 2, 0, 0, 20, 0]);
        } else {
            packet(&mut cb, 0x25, &[0, 0, 0, 0]);
            packet(&mut cb, 0x25, &[20, 0, 0, 0]);
        }
    } else {
        packet(&mut cb, 0x24, &[0, 0, 0, 2]);
    }
    let used = cb.len();
    let memory = rundispatch::guest(65536, "indirect fixture command buffer").unwrap();
    put(memory, &cb);
    let mut state = [memory, memory + 65536, memory + 4 * used as u64, memory + 65536, 0, 0, 0, 0];
    let st = state.as_mut_ptr() as u64;
    assert_ne!(unsafe { agc::sceAgcCbReleaseMem(st, 0x28, 0, 0, 0, label, 1, 1, 0, 0, 0, 0) }, 0);
    let words = ((state[2] - memory) / 4) as u32;
    submit(GFX, vec![(memory, words)]);
    enqueue(GFX, Vec::new(), Some(Ctl::Finish));
    rundispatch::wait_label(label, memory, words).unwrap();
    // SAFETY: as below.
    let counted = unsafe { std::ptr::read_volatile(platform::guestspace::host(count) as *const u32) };
    assert_eq!(counted, if indexed { (64 * BUSY_GROUPS).wrapping_mul(busy_dispatches()) } else { 0 }, "the work that keeps the producer's batch running");
    // SAFETY: completion includes the shader's write-back into this allocation.
    unsafe { std::slice::from_raw_parts(platform::guestspace::host(out) as *const u32, SIDE * SIDE) }.to_vec()
}

#[test]
#[ignore = "requires Vulkan, DS_SECTIONS=1 and DS_TRACK=1; run alone under the GPU turn"]
fn a_plain_record_outside_the_mirror_draws_the_producers_output() {
    // (DS_FEED_GPU=0: an idle card gets the open batch early, and its record is then not the open one's.)
    unsafe { for (k, v) in [("DS_GPU", "1"), ("DS_FE2", "1"), ("DS_TRACK", "1"), ("DS_GPU_CHECKPOINTS", "1"), ("DS_FEED_GPU", "0")] { std::env::set_var(k, v); } }
    mem::reserve_guest_range().unwrap();
    assert!(crate::sections::on());
    assert!(tune::set("par", 0));
    assert!(tune::set("draw_args_gpu", 1));
    let args = {
        let mut m = mem::MEM.lock();
        let from = resident::MIRROR_END + mem::PAGE;
        let at = m.find_free(from, mem::PAGE, mem::PAGE, rdna::translate::PT_SPACE).unwrap();
        let prot = mem::PROT_CPU_READ | mem::PROT_CPU_WRITE | mem::PROT_GPU_READ | mem::PROT_GPU_WRITE;
        m.map(at, mem::PAGE, mem::VmaKind::Internal, prot, 0, 0, "indirect fixture record").unwrap();
        at
    };
    assert!(!fe2::in_span(args, 16));
    let (writer, vs, ps) = programs();
    let mut hits = 0;
    for instances in [1, 0, 3] {
        assert!(tune::set("draw_args_buffer", 0));
        let baseline = draw(writer, vs, ps, args, instances, false);
        assert_eq!(baseline, vec![instances; SIDE * SIDE], "CPU path, instances {instances}");
        let before = exec::ARGS_BUFFER_RECORDS.load(Relaxed);
        assert!(tune::set("draw_args_buffer", 1));
        let fast = draw(writer, vs, ps, args, instances, false);
        assert_eq!(fast, baseline, "complete raster output, instances {instances}");
        hits += exec::ARGS_BUFFER_RECORDS.load(Relaxed) - before;
        eprintln!("INDIRECT_OUTPUT_EQUAL instances={instances} bytes={}", 4 * fast.len());
    }
    assert_eq!(hits, 3, "all switched-on draws must use the actual buffer argument path");
    for instances in [1, 0, 3] {
        let mut taken = [0; 3];
        let refused = || exec::ARGS_BUFFER_REFUSED.each_ref().map(|c| c.load(Relaxed));
        let refused_before = refused();
        for (way, t) in taken.iter_mut().enumerate() {
            assert!(tune::set("draw_args_buffer", way as u64));
            let before = exec::ARGS_BUFFER_RECORDS.load(Relaxed);
            let at = std::time::Instant::now();
            assert_eq!(draw(writer, vs, ps, args, instances, true), vec![1 + 2 * instances; SIDE * SIDE], "two indexed records, instances {instances}, way {way}");
            *t = exec::ARGS_BUFFER_RECORDS.load(Relaxed) - before;
            let cpu = |c: &[[std::sync::atomic::AtomicU64; 2]]| c.iter().map(|c| [c[0].load(Relaxed), c[1].load(Relaxed)]).collect::<Vec<_>>();
            eprintln!("INDEXED way={way} instances={instances} taken={t} in {:.2} ms; so far refused {:?}, read by the CPU after a wait [count, us], by why {:?} and {:?}", at.elapsed().as_secs_f64() * 1e3, refused(), cpu(&exec::ARGS_REFUSED), cpu(&exec::ARGS_REFUSED_BY));
        }
        assert_eq!(refused(), refused_before, "no record refused, instances {instances}");
        assert_eq!(taken, [0, 0, 2], "both records from the producer's buffer with 2 alone, instances {instances}");
        eprintln!("INDEXED_OUTPUT_EQUAL instances={instances}");
    }
}

/// A multi-draw packet with a fixed count: the same pixels with its records read by the processor,
/// draw after draw, and taken by the GPU as one command: with no instances in them, with a start
/// instance of its own for the second draw, and with more indices than the bound buffer holds.
#[test]
#[ignore = "requires Vulkan, DS_SECTIONS=1 and DS_TRACK=1; run alone under the GPU turn"]
fn a_bundle_of_draws_taken_by_the_gpu_draws_what_single_ones_do() {
    unsafe { for (k, v) in [("DS_GPU", "1"), ("DS_FE2", "1"), ("DS_TRACK", "1"), ("DS_GPU_CHECKPOINTS", "1"), ("DS_FEED_GPU", "0")] { std::env::set_var(k, v); } }
    mem::reserve_guest_range().unwrap();
    // (The records' page is watched for writes once the mirror holds it: this thread's next write
    // to it faults, and the program's own handler lets it through.)
    #[cfg(unix)]
    crate::platform::signals::install(2).unwrap();
    assert!(crate::sections::on());
    assert!(tune::set("par", 0));
    assert!(tune::set("draw_args_gpu", 1));
    // (Records in the mirror, and above it, where the GPU reads them from their producer's buffer.)
    let places = {
        let within = rundispatch::title_memory(mem::PAGE, "bundle fixture records").unwrap();
        let mut m = mem::MEM.lock();
        let above = m.find_free(resident::MIRROR_END + mem::PAGE, mem::PAGE, mem::PAGE, rdna::translate::PT_SPACE).unwrap();
        let prot = mem::PROT_CPU_READ | mem::PROT_CPU_WRITE | mem::PROT_GPU_READ | mem::PROT_GPU_WRITE;
        m.map(above, mem::PAGE, mem::VmaKind::Internal, prot, 0, 0, "bundle fixture records above").unwrap();
        [within, above]
    };
    assert_eq!(places.map(|a| fe2::in_span(a, 40)), [true, false]);
    let (writer, vs, ps) = programs();
    let counts = || cp::BUNDLES.each_ref().map(|c| c.load(Relaxed));
    for (args, (instances, start, indices, pixels)) in places.into_iter().flat_map(|a| [(1, 0, 3, 3), (0, 0, 3, 1), (3, 0, 3, 7), (3, 1, 3, 4), (1, 0, 2, 1)].map(|c| (a, c))) {
        for way in 0..4 {
            assert!(tune::set("bundle_draws", way));
            let before = counts();
            let got = draw_as(writer, vs, ps, args, instances, true, Some((start, indices)));
            let after = counts();
            assert_eq!(got, vec![pixels; SIDE * SIDE], "instances {instances}, start {start}, {indices} indices, way {way}; {:?}", cp::bundles_line());
            assert_eq!((after[0] - before[0], after[9] - before[9]), if way > 1 { (1, 2) } else { (0, 0) }, "one command, way {way}: {}", cp::bundles_line());
            eprintln!("BUNDLE_OUTPUT_EQUAL records {args:#x} instances={instances} start={start} indices={indices} way={way}");
        }
    }
    assert!(tune::set("bundle_draws", if cfg!(target_os = "macos") { 0 } else { 3 }));
}
