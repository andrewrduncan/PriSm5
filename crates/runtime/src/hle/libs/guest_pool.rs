//! Guest-visible memory for HLE objects that titles hold pointers to (Json2
//! reference blocks and strings, libSceFont handles and text records):
//! power-of-two classes from 16 bytes, freed blocks reused, carved from the
//! HLE arena.

use std::collections::HashMap;

#[derive(Default)]
pub struct Pool {
    free: HashMap<u64, Vec<u64>>,
    class: HashMap<u64, u64>,
}

impl Pool {
    /// A zeroed block of at least `size` bytes, 16-byte aligned.
    pub fn alloc(&mut self, size: u64) -> u64 {
        let c = size.max(16).next_power_of_two();
        let p = match self.free.get_mut(&c).and_then(|v| v.pop()) {
            Some(p) => p,
            None => carve(c),
        };
        self.class.insert(p, c);
        unsafe { std::ptr::write_bytes(::platform::guestspace::host(p as u64) as *mut u8, 0, c as usize) };
        p
    }

    /// Returns a block from `alloc` (anything else is ignored).
    pub fn release(&mut self, p: u64) {
        if let Some(c) = self.class.remove(&p) {
            self.free.entry(c).or_default().push(p);
        }
    }
}

#[cfg(not(test))]
fn carve(size: u64) -> u64 {
    crate::mem::arena_alloc(size, 16)
}

/// (Unit tests have no guest range: host memory stands in.)
#[cfg(test)]
fn carve(size: u64) -> u64 {
    unsafe { std::alloc::alloc(std::alloc::Layout::from_size_align(size as usize, 16).unwrap()) as u64 }
}
