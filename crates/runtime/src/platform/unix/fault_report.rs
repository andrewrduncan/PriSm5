//! Additional page-fault evidence, collected by the recovery service, never the signal handler.
//! Reserved host memory alone does not establish a guest allocation or permission to commit it.

fn read_words(address: u64, words: &mut [u64]) -> bool {
    let len = std::mem::size_of_val(words);
    if address.checked_add(len as u64).is_none() { return false; }
    unsafe { crate::platform::sys::read_memory(address, words.as_mut_ptr().cast(), len) == len as isize }
}

pub(super) fn unrecovered(address: u64, rip: u64, pointers: [u64; 4]) {
    let locations = [("fault", address), ("rbx", pointers[0]), ("rsi", pointers[1]),
        ("rdi", pointers[2]), ("rsp", pointers[3])];
    if let Some(memory) = crate::mem::MEM.try_lock() {
        for (name, at) in locations {
            crate::error!("fault context {name} {at:#x}: guest VMA {:?}", memory.find(at));
        }
        let before = memory.vmas.range(..=address).next_back().map(|(_, v)| v);
        let after = memory.vmas.range(address..).next().map(|(_, v)| v);
        crate::error!("fault neighboring VMAs: before={before:?}; after={after:?}");
    } else {
        crate::error!("fault guest VMAs unavailable: memory map lock busy (not evidence of an unmapped guest range)");
    }
    // Windows already includes these notes in its fatal report. The Linux signal handler
    // cannot lock or symbolize; the service can, before releasing the faulting thread.
    for (name, at) in locations {
        if !(crate::mem::GUEST_BASE..crate::mem::GUEST_END).contains(&at) { continue; }
        crate::error!("fault context {name} {at:#x}: file-read history {:?}", crate::platform::file_hooks::read_history(at));
        let notes = crate::mem::unmaps_covering(at);
        crate::error!("fault context {name} {at:#x}: recent unmap/protection notes {notes:?}");
        if let Some(history) = crate::gpu::resident::writeback_history(at) {
            crate::error!("fault context {name} {at:#x}: mirror write-backs {history}");
        }
    }
    // PPSA01341 01.007.000's four-byte stream read. This is observation only: a zero
    // available length may be an unchecked-stream sentinel, not necessarily corruption.
    // In the tour fault cursor=0x55fffe and available=0; the unsigned remaining count
    // wrapped, bypassing the refill branch. Do not recover by inventing zero-filled data.
    if rip == crate::mem::MODULE_BASE + 0x813a72 {
        let mut fields = [0u64; 7];
        if let Some(at) = pointers[0].checked_add(0x108) {
            if read_words(at, &mut fields) {
                let [cursor, available, refill, buffer, field128, consumed, field138] = fields;
                crate::error!("fault stream object {:#x}: cursor={cursor:#x} available={available:#x} remaining_unsigned={:#x} cursor_past_available={} refill_arg={refill:#x} buffer={buffer:#x} computed_source={:?} field128={field128:#x} consumed={consumed:#x} field138={field138:#x}",
                    pointers[0], available.wrapping_sub(cursor), cursor > available, buffer.checked_add(cursor));
                crate::error!("fault stream buffer: {}", crate::mem::describe_host(buffer, 1));
                let mut vtable = [0];
                if read_words(pointers[0], &mut vtable) {
                    let mut methods = [0u64; 4];
                    if read_words(vtable[0], &mut methods) {
                        crate::error!("fault stream vtable {:#x}: methods {methods:#x?}", vtable[0]);
                    }
                }
            } else {
                crate::error!("fault stream object unreadable at {:#x}", pointers[0]);
            }
        }
    }
}

/// The names of a request's further registers.
const OTHERS: [&str; 12] = ["rax", "rcx", "rdx", "rbp", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];

/// For every register that points into the guest's memory: the words there and the GPU work that
/// wrote them (`DS_WRITE_HIST=1`). A pointer or a vtable changed under the title's code shows as a
/// value of another kind among its neighbours.
pub(super) fn written(fault: u64, pointers: [u64; 4], others: [u64; 12]) {
    if !crate::gpu::writehist::on() {
        return;
    }
    let named = ["rbx", "rsi", "rdi", "rsp"].into_iter().zip(pointers).chain(OTHERS.into_iter().zip(others));
    for (name, at) in named {
        if !(crate::mem::GUEST_BASE..crate::mem::GUEST_END).contains(&at) {
            continue;
        }
        let from = (at & !7).saturating_sub(0x20);
        let mut words = [0u64; 12];
        if !read_words(::platform::guestspace::host(from), &mut words) {
            continue;
        }
        crate::error!("fault words {name} {at:#x}: from {from:#x} {words:x?}; GPU writes over them {}", crate::gpu::writehist::near(from, 96));
        let before = crate::mem::MEM.try_lock().map(|m| crate::mem::addresses_of_the_page(&m, from)).unwrap_or_default();
        for (a, how) in before {
            crate::error!("fault words {name}: the same memory at {how}: file reads {:?}; GPU writes there {}", crate::platform::file_hooks::read_history(a), crate::gpu::writehist::near(a, 96));
        }
    }
    // (What lies around: an overwrite of many pages shows where it starts, and whose it is.)
    let mut saved: Vec<u64> = Vec::new();
    for at in pointers.into_iter().chain(others).filter(|a| (crate::mem::GUEST_BASE..crate::mem::GUEST_END).contains(a)) {
        let from = (at & !0xf_ffff).saturating_sub(8 << 20);
        if saved.len() < 4 && !saved.iter().any(|&s| s.abs_diff(from) < 8 << 20) {
            saved.push(from);
            save_window(from, 16 << 20);
        }
    }
    let read = |at: u64, words: &mut [u64]| (crate::mem::GUEST_BASE..crate::mem::GUEST_END).contains(&at) && read_words(::platform::guestspace::host(at), words);
    let roots: Vec<u64> = pointers.into_iter().chain(others).collect();
    let held = holders(fault, &roots, &read);
    if held.is_empty() {
        crate::error!("fault value {fault:#x}: in no memory near what the registers point to");
    }
    for (at, path) in held {
        let from = at.saturating_sub(0x40);
        let mut words = [0u64; 16];
        read(from, &mut words);
        crate::error!(
            "fault value {fault:#x} held at {at:#x} (reached by {path:x?}): from {from:#x} {words:x?}; GPU writes over it {}; unmaps {:?}",
            crate::gpu::writehist::near(at, 8),
            crate::mem::unmaps_covering(at)
        );
    }
}

/// Writes guest [from, from + n) to the run's folder (`fault-<address>.bin`, zeros where nothing is
/// mapped), with the mappings, GPU writes and file reads there (`fault-<address>.txt`).
fn save_window(from: u64, n: u64) {
    let Some(dir) = crate::run_dir() else { return };
    const PIECE: u64 = 0x4000;
    let mut bytes = Vec::with_capacity(n as usize);
    let mut words = [0u64; PIECE as usize / 8];
    for a in (from..from + n).step_by(PIECE as usize) {
        if !read_words(::platform::guestspace::host(a), &mut words) {
            words.fill(0);
        }
        bytes.extend(words.iter().flat_map(|w| w.to_le_bytes()));
    }
    let mut lines: Vec<String> = Vec::new();
    if let Some(m) = crate::mem::MEM.try_lock() {
        lines.extend(m.vmas.values().filter(|v| v.start < from + n && from < v.end()).map(|v| format!("map {:#x}..{:#x} {:?} phys {:#x} prot {:#x} flip {} '{}'", v.start, v.end(), v.kind, v.phys, v.prot, v.born, v.name)));
    }
    lines.extend(crate::gpu::writehist::within(from, n));
    lines.extend(crate::platform::file_hooks::reads_within(from, n));
    let _ = std::fs::write(dir.join(format!("fault-{from:x}.bin")), bytes);
    let _ = std::fs::write(dir.join(format!("fault-{from:x}.txt")), lines.join("\n"));
    crate::error!("fault window {from:#x}+{n:#x} saved to fault-{from:x}.bin and .txt");
}

/// Where the faulting address came from: words that hold it, or one up to a page before it (the
/// access added a field's offset), in what the registers point to and what that points to, up to
/// eight pointers away (a list's links), with the way there. The first four, the nearest first.
fn holders(fault: u64, roots: &[u64], read: &dyn Fn(u64, &mut [u64]) -> bool) -> Vec<(u64, Vec<u64>)> {
    const OBJECTS: usize = 1 << 14;
    let mut seen: std::collections::HashSet<u64> = Default::default();
    let mut queue: std::collections::VecDeque<(u64, Vec<u64>)> = roots.iter().map(|&r| (r & !7, Vec::new())).collect();
    let mut found = Vec::new();
    while let Some((at, path)) = queue.pop_front() {
        if seen.len() >= OBJECTS || found.len() >= 4 {
            break;
        }
        if !seen.insert(at) {
            continue;
        }
        // (A register may point into a table: more of it than of an object a link leads to.)
        let mut words = [0u64; 256];
        let n = if path.is_empty() && read(at, &mut words) { 256 } else { 16 };
        if n == 16 && !read(at, &mut words[..16]) {
            continue;
        }
        let mut way = path.clone();
        way.push(at);
        for (k, &w) in words[..n].iter().enumerate() {
            if w != 0 && w <= fault && fault - w < 0x1000 && fault >= 0x1000 {
                found.push((at + 8 * k as u64, way.clone()));
            } else if way.len() < 8 && w & 7 == 0 {
                queue.push_back((w, way.clone()));
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    /// A list whose third link was written over: the link is found from the table's register.
    #[test]
    fn the_word_that_held_a_bad_link_is_found() {
        let mem: std::collections::HashMap<u64, u64> = [(0x10_0040, 0x20_0000), (0x20_0010, 0x30_0000), (0x30_0010, 0x1_0000_0003)].into();
        let read = |at: u64, words: &mut [u64]| {
            let there = (0x10_0000..0x40_0000).contains(&at);
            if there {
                words.iter_mut().enumerate().for_each(|(k, w)| *w = mem.get(&(at + 8 * k as u64)).copied().unwrap_or(0));
            }
            there
        };
        let held = super::holders(0x1_0000_0003, &[5, 0x10_0000], &read);
        assert_eq!(held, [(0x30_0010, vec![0x10_0000, 0x20_0000, 0x30_0000])]);
        assert!(super::holders(0x7777_0000, &[0x10_0000], &read).is_empty());
    }

    use super::*;

    #[test]
    fn diagnostic_reads_do_not_fault_on_reserved_pages() {
        const PAGE: usize = crate::platform::vm::PAGE;
        let memory = crate::platform::vm::Reservation::new_at(0, 2 * PAGE).unwrap();
        memory.protect(0, PAGE, crate::platform::vm::READ | crate::platform::vm::WRITE).unwrap();
        let mut words = [0; 2];
        assert!(read_words(memory.base() as u64, &mut words), "at {:#x}: {}", memory.base() as u64, std::io::Error::last_os_error());
        assert_eq!(words, [0, 0]);
        assert!(!read_words(memory.base() as u64 + PAGE as u64, &mut words));
        assert!(!read_words(memory.base() as u64 + PAGE as u64 - 8, &mut words));
        assert!(!read_words(u64::MAX, &mut words));
    }
}
