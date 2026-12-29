//! STAR WARS: Galactic Racer's memory range where the host holds part of it.
//!
//! Unreal places all the title's memory in one range of addresses built into its code,
//! [0x10_0000_0000, 0x8F_C000_0000). A native Apple silicon process holds the lower ~430 GiB of
//! it, so each of the title's accesses went the long way (relocated, `platform::guestspace`),
//! until the room for those ran out. The range's end is free: the title is given the range from
//! where the host's part ends. Nothing is changed where the host holds none of it.

use crate::mem::{MemState, MEM};

const GIB: u64 = 1 << 30;
/// The least that may be left of the range: twice the console's memory, since Unreal keeps
/// address ranges for what it may map later. (macOS places its own part at random: 63.7 GiB were
/// left in starts that faulted when 64 were asked for, 2026-12-28.)
const LEAST: u64 = 32 * GIB;

/// Where the title's range [start, end) begins once what the host holds of it is left out; None
/// where the host holds none, or too little would remain.
fn start_past_host(st: &MemState, start: u64, end: u64) -> Option<u64> {
    let held = st.vmas_over(start, end).filter(|v| v.host_hole()).map(|v| v.end()).max()?;
    let from = held.next_multiple_of(GIB);
    (from.checked_add(LEAST)? <= end).then_some(from)
}

fn moved(regs: *const u64, start: usize, end: usize) {
    let (s, e) = unsafe { (*regs.add(start), *regs.add(end)) };
    if s >= e {
        return;
    }
    let (from, held) = {
        let st = MEM.lock();
        (start_past_host(&st, s, e), st.vmas_over(s, e).any(|v| v.host_hole()))
    };
    if let Some(from) = from {
        crate::info!("Unreal's memory range: [{from:#x}, {e:#x}) instead of from {s:#x}: the host holds what lies below");
        unsafe { (regs as *mut u64).add(start).write(from) };
    } else if held {
        crate::warn!("Unreal's memory range: [{s:#x}, {e:#x}) left as it is, too little of it lies above what the host holds: the title may fault");
    }
}

guest! {
/// eboot+0x80866, the constructor of a range's page allocator: rsi its start, rdx its end.
pub extern "sysv64" fn allocator_made(regs: *const u64, _arg: u32) {
    moved(regs, 6, 2);
}
}

guest! {
/// eboot+0x131065a and +0x13106cf, before the range is stored in the platform's memory
/// constants: rax its start, rcx its end.
pub extern "sysv64" fn constants_stored(regs: *const u64, _arg: u32) {
    moved(regs, 0, 1);
}
}

#[test]
fn the_range_starts_past_what_the_host_holds() {
    use crate::mem::{Vma, VmaKind};
    // (Far above what other tests map.)
    let base = 0x600_0000_0000u64;
    let end = base + 200 * GIB;
    let mut st = MEM.lock();
    assert_eq!(start_past_host(&st, base, end), None);
    let mut hole = |start: u64, size: u64| {
        st.vmas.insert(start, Vma { start, size, kind: VmaKind::Reserved, prot: 0, phys: 0, mtype: 0, name: ::platform::guestmem::HOST_HOLE_NAME.into(), slots: 0, off: 0, born: 0 });
    };
    hole(base, 10 * GIB);
    hole(base + 20 * GIB, GIB / 2);
    assert_eq!(start_past_host(&st, base, end), Some(base + 21 * GIB));
    assert_eq!(start_past_host(&st, base + 21 * GIB, end), None);
    // (About what macOS leaves at worst.)
    assert_eq!(start_past_host(&st, base, base + 84 * GIB), Some(base + 21 * GIB));
    // Too little left.
    assert_eq!(start_past_host(&st, base, base + 50 * GIB), None);
    st.vmas.remove(&base);
    st.vmas.remove(&(base + 20 * GIB));
}
