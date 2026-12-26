//! Guest TLS on macOS. GS there is the thread's pthread TSD base, set by the kernel and not
//! changeable from user space, so patched guest code reads its thread pointer from a pthread
//! key's own slot: `gs:[key * 8]` is `pthread_getspecific(key)` on x86-64 macOS (also under
//! Rosetta 2). The slot number handed to the patcher is the key (`gs_offset`).

/// A pthread key for the guest thread pointer.
pub fn alloc_slot() -> Result<u32, String> {
    let mut key: libc::pthread_key_t = 0;
    let rc = unsafe { libc::pthread_key_create(&mut key, None) };
    if rc != 0 {
        return Err(format!("pthread_key_create: {rc}"));
    }
    // The patcher encodes a 32-bit displacement; keys are small.
    Ok(key as u32)
}

pub fn set(slot: u32, tp: u64) {
    let rc = unsafe { libc::pthread_setspecific(slot as libc::pthread_key_t, ::platform::guestspace::host(tp as u64) as *const libc::c_void) };
    assert_eq!(rc, 0, "pthread_setspecific({slot})");
}

pub fn get(slot: u32) -> u64 {
    unsafe { libc::pthread_getspecific(slot as libc::pthread_key_t) as u64 }
}

/// The GS offset patched guest code reads slot `slot` (a pthread key) at.
pub fn gs_offset(slot: u32) -> u32 {
    slot * 8
}
