//! libSceRandom: random bytes from the host OS's secure generator.

use crate::hle::Registry;
use crate::{reg, sysv};

/// The most bytes one call gives (SCE_RANDOM_MAX_SIZE).
const MAX_SIZE: usize = 64;
/// SCE_RANDOM_ERROR_INVALID: a null buffer or a size over `MAX_SIZE`.
const ERR_INVALID: i32 = 0x817C_0016u32 as i32;

sysv! {
    fn sceRandomGetRandomNumber(buf: *mut u8, size: usize) -> i32 {
        if buf.is_null() || size > MAX_SIZE {
            return ERR_INVALID;
        }
        let out = std::slice::from_raw_parts_mut(buf, size);
        match getrandom::fill(out) {
            Ok(()) => 0,
            Err(_) => ERR_INVALID,
        }
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceRandom", [sceRandomGetRandomNumber]);
}
