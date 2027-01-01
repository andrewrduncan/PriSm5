//! A switch's successors are narrowed only while its table proves them, and everything kept of a
//! program says which form it was made for.

use super::*;
use crate::gpu::cp::{Cp, Space};

/// s_getpc_b64 s[4:5]; + 0x100; s_min_u32 s0, s0, 2; s_lshl_b32 s0, s0, 2; s_load_dword s2, s[4:5], 0x10 + s0;
/// s[4:5] - s2; s_setpc_b64 s[4:5]; three cases that meet at 0x40; an if with an else at 0x4c.
const CODE: [u32; 21] = [
    0xBE84_1F00, 0x8004_04FF, 0x100, 0x8205_0580, 0x8380_8200, 0x8F00_8200, 0xF400_0082, 0x10, 0x8084_0204, 0x8285_8005, 0xBE80_2004, 0x7E00_0280, 0xBF82_0003, 0x7E00_0281, 0xBF82_0001,
    0x7E00_0282, 0xBF84_0002, 0x7E02_0280, 0xBF82_0001, 0x7E02_0281, 0xBF81_0000,
];
const TABLE: u64 = 0x114;
const INSIDE: [u32; 3] = [0x2c, 0x34, 0x40];
const OUTSIDE: [u32; 3] = [0x2c, 0x34, 0x4c];
const NARROW: [u32; 4] = [0x2c, 0x34, 0x3c, 0x40];
const WIDE: [u32; 4] = [0x2c, 0x34, 0x3c, 0x4c];

fn distances(to: [u32; 3]) -> Vec<u32> {
    to.iter().map(|t| 0x104 - t).collect()
}

/// Where the jump leads for whoever reads these instructions.
fn leads(insts: &[rdna::Inst]) -> Vec<u32> {
    let jump = insts.iter().find(|i| i.pc == 0x28).unwrap();
    rdna::pcflow::PcFlow::of(insts).unwrap().successors(jump, None).unwrap()
}

fn put(a: u64, words: &[u32]) {
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), ::platform::guestspace::host(a) as *mut u32, words.len()) };
}

/// The program with its table in guest memory, as one the title made a shader object of: only
/// those are kept without hashing their code again.
fn program_in_memory(to: [u32; 3]) -> u64 {
    crate::mem::reserve_guest_range().unwrap();
    let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ;
    let a = {
        let mut m = crate::mem::MEM.lock();
        let a = m.find_free(crate::mem::MMAP_BASE, crate::mem::PAGE, crate::mem::PAGE, crate::mem::TITLE_END).unwrap();
        m.map(a, crate::mem::PAGE, crate::mem::VmaKind::Internal, prot, 0, 0, "switch proof test").unwrap();
        a
    };
    put(a, &CODE);
    put(a + TABLE, &distances(to));
    guest_gpu::shader_metadata::register_shader(a, 0, 4 * CODE.len(), Default::default);
    a
}

#[test]
fn a_switch_is_narrow_only_when_its_table_was_read_and_leads_nowhere_else() {
    let raw = hash_words(&CODE);
    let named = |table: Option<Vec<u32>>| {
        let mut insts = rdna::decode_program(&CODE).unwrap();
        let (hash, _) = name_program(0, &mut insts, raw, |at, n| {
            assert_eq!((at as u64, n), (TABLE, 3));
            table.clone()
        });
        (hash, leads(&insts))
    };
    assert_eq!(named(Some(distances(INSIDE))), (proven_hash(raw), NARROW.to_vec()));
    assert_eq!(named(Some(distances(OUTSIDE))), (raw, WIDE.to_vec()), "a target outside");
    assert_eq!(named(None), (raw, WIDE.to_vec()), "a table that cannot be read");
    assert_eq!(named(Some(distances(INSIDE)[..2].to_vec())), (raw, WIDE.to_vec()), "a table read in part");
}

/// The kept words of both forms are the same; the hash they are kept under says which it was.
#[test]
fn kept_code_is_decoded_as_its_hash_names_it() {
    let raw = hash_words(&CODE);
    assert!(names_code(&CODE, raw) && names_code(&CODE, proven_hash(raw)) && !names_code(&CODE, raw ^ 1));
    assert_eq!(leads(&decode_named(&CODE, raw).unwrap()), WIDE);
    assert_eq!(leads(&decode_named(&CODE, proven_hash(raw)).unwrap()), NARROW);
}

#[test]
fn a_table_changed_after_a_hit_widens_the_program() {
    let raw = hash_words(&CODE);
    let a = program_in_memory(INSIDE);
    let (first, hash) = program_local(a).unwrap();
    assert_eq!((hash, leads(&first)), (proven_hash(raw), NARROW.to_vec()));
    let (again, _) = program_local(a).unwrap();
    assert!(Arc::ptr_eq(&first, &again), "kept while the table stands");
    // The program's code and its registration stay as they are.
    put(a + TABLE, &distances(OUTSIDE));
    assert!(!switch_holds(a, hash) && switch_holds(a, raw));
    let (wide, now) = program_local(a).unwrap();
    assert_eq!((now, leads(&wide)), (raw, WIDE.to_vec()));
    assert_eq!((program_hash_uncached(a).unwrap(), program_code(a).unwrap().1, program_copy(a).unwrap().2), (raw, raw, raw));
    // Another thread, which kept the narrow form too.
    let other = std::thread::spawn(move || program_local(a).map(|p| p.1)).join().unwrap();
    assert_eq!(other, Ok(raw));
}

/// A table the title unmaps, with the program's words and registration left: no fault, and wide.
#[test]
fn a_table_unmapped_after_a_hit_widens_the_program() {
    let raw = hash_words(&CODE);
    // The program at the end of a page, so that its table lies in the next.
    crate::mem::reserve_guest_range().unwrap();
    let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ;
    let page = crate::mem::PAGE;
    let start = {
        let mut m = crate::mem::MEM.lock();
        let a = m.find_free(crate::mem::MMAP_BASE, 2 * page, page, crate::mem::TITLE_END).unwrap();
        for k in 0..2 {
            m.map(a + k * page, page, crate::mem::VmaKind::Internal, prot, 0, 0, "switch proof test").unwrap();
        }
        a
    };
    let a = start + page - 0x100;
    put(a, &CODE);
    put(a + TABLE, &distances(INSIDE));
    guest_gpu::shader_metadata::register_shader(a, 0, 4 * CODE.len(), Default::default);
    assert_eq!(program_local(a).unwrap().1, proven_hash(raw));
    crate::mem::MEM.lock().unmap_range(start + page, start + 2 * page);
    assert!(!switch_holds(a, proven_hash(raw)));
    let (wide, now) = program_local(a).unwrap();
    assert_eq!((now, leads(&wide)), (raw, WIDE.to_vec()));
}

/// The same through whole preparations, whose templates by address ask no program again.
#[test]
fn a_preparation_kept_by_address_follows_the_table() {
    let raw = hash_words(&CODE);
    let a = program_in_memory(INSIDE);
    let mut cp = Cp::new("switch proof", false);
    for (r, v) in [(0x20C, (a >> 8) as u32), (0x20D, (a >> 40) as u32), (0x212, crate::gpu::rundispatch::RSRC1_TITLE), (0x213, 1 << 1), (0x207, 64), (0x208, 1), (0x209, 1)] {
        cp.write_reg(Space::Sh, r, v);
    }
    let prepared = || prepare_compute(&cp, false).unwrap();
    for _ in 0..3 {
        assert_eq!(prepared().code_hash, proven_hash(raw));
    }
    let narrow = prepared();
    put(a + TABLE, &distances(OUTSIDE));
    let wide = prepared();
    assert_eq!(wide.code_hash, raw);
    assert!(!Arc::ptr_eq(&narrow.found.tr, &wide.found.tr), "a translation of its own");
    assert_eq!(leads(&wide.insts), WIDE);
}
