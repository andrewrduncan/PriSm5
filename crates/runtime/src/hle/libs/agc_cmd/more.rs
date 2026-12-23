//! libSceAgc functions the games import that the writers above lacked (`refs/LIBRARIES-VS-ANYPS5.tsv`,
//! 2026-12-23): sizes of packets the titles lay out ahead, patches of packets already written, and
//! the semaphore memory and shader instrumentation state. Their behaviour is restated from the
//! AnyPS5 reference in `refs/AGC-MISSING-SPEC.md`; nothing here is copied. Each function names the
//! games that import it. A patch edits the packet as *our* writer laid it out.

use super::*;

/// A patch given a packet of another kind.
const ERR_WRONG_PACKET: i32 = 0x8A6C_000Cu32 as i32;
const ERR_ALIGNMENT: i32 = 0x8A6C_0002u32 as i32;
const ERR_RANGE: i32 = 0x8A6C_000Bu32 as i32;
const ERR_REGISTERED: i32 = 0x8A6C_0048u32 as i32;
const ERR_UNREGISTERED: i32 = 0x8A6C_0049u32 as i32;

/// The PM4 opcode of the type-3 packet at `cmd` (None for a null one or another type).
unsafe fn opcode(cmd: u64) -> Option<u32> {
    if cmd == 0 {
        return None;
    }
    let h = unsafe { *dw(cmd, 0) };
    (h >> 30 == 3).then_some((h >> 8) & 0xFF)
}

/// GL2 invalidate without its write-back gains the write-back (`sceAgcQueueEndOfPipeActionPatchGcrCntl`).
fn gcr_with_writeback(gcr: u32) -> u32 {
    if gcr & 0x300 == 0x100 { gcr | 0x200 } else { gcr }
}

/// The occlusion query's begin packets in bytes by query type: a plain query 16, a full pipeline
/// statistics one 288, others none.
fn begin_occlusion_size(kind: i32) -> u64 {
    match kind {
        0 => 16,
        1 => 288,
        _ => 0,
    }
}

/// The semaphore memory a title registers (`sceAgcSetSemaphoreMemory`, `sceAgcSetAmmSemaphoreMemory`:
/// one slot for both): (address, bytes); bytes 0 none.
static SEMAPHORE_MEMORY: parking_lot::Mutex<(u64, u64)> = parking_lot::Mutex::new((0, 0));

/// Registers `bytes` at `memory` as the semaphore memory, zero-filled; `amm` lifts the 1 GiB limit.
unsafe fn set_semaphore_memory(slot: &mut (u64, u64), memory: u64, bytes: u64, amm: bool) -> i32 {
    if slot.1 != 0 {
        return ERR_REGISTERED;
    }
    if bytes % (16 << 10) != 0 {
        return ERR_ALIGNMENT;
    }
    if !amm && bytes > 1 << 30 {
        return ERR_RANGE;
    }
    if memory % (16 << 10) != 0 {
        return ERR_ALIGNMENT;
    }
    if bytes == 0 {
        return OK;
    }
    if memory == 0 || memory.checked_add(bytes).is_none() {
        return ERR_INVALID;
    }
    unsafe { std::ptr::write_bytes(memory as *mut u8, 0, bytes as usize) };
    *slot = (memory, bytes);
    OK
}

/// The 32-byte semaphore label `index` of the registered memory.
fn semaphore_label(slot: (u64, u64), index: u32) -> Result<u64, i32> {
    if slot.1 == 0 {
        return Err(ERR_UNREGISTERED);
    }
    if index as u64 >= slot.1 / 32 {
        return Err(ERR_RANGE);
    }
    Ok(slot.0 + index as u64 * 32)
}

/// A WRITE_DATA's cache policy at bits 25-26, as `write_data` puts it.
unsafe fn write_data_cache_policy(cmd: u64, policy: u32) -> i32 {
    if unsafe { opcode(cmd) } != Some(op::WRITE_DATA) {
        return ERR_WRONG_PACKET;
    }
    if policy > 3 {
        return ERR_INVALID;
    }
    let c = unsafe { dw(cmd, 1) };
    unsafe { *c = (*c & !(3 << 25)) | (policy << 25) };
    OK
}

/// `sceAgcSetShaderInstrumentation`'s flags; nothing else reads them.
static INSTRUMENTATION: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

sysv! {
    // ---- sizes titles lay out ahead (DeS, GR, NBA, Ratchet, SAROS, SM2, Silent Hill: the Acb ones
    // and the end-of-shader actions; DeS and Silent Hill the Dcb ones)
    /// A RELEASE_MEM, as `sceAgcCbQueueEndOfPipeActionGetSize`.
    fn sceAgcAcbQueueEndOfShaderActionGetSize() -> u64 { 32 }
    fn sceAgcDcbQueueEndOfShaderActionGetSize() -> u64 { 32 }
    /// PRIME_UTCL2: header and four dwords.
    fn sceAgcAcbPrimeUtcl2GetSize() -> u64 { 20 }
    fn sceAgcDcbPrimeUtcl2GetSize() -> u64 { 20 }
    /// ATOMIC_GDS: header and ten dwords.
    fn sceAgcAcbAtomicGdsGetSize() -> u64 { 44 }
    fn sceAgcDcbAtomicGdsGetSize() -> u64 { 44 }
    /// SET_BASE, as `sceAgcDcbSetBaseIndirectArgs` writes it (DeS, GR, SAROS, Silent Hill).
    fn sceAgcDcbSetBaseDrawIndirectArgsGetSize() -> u64 { 16 }
    fn sceAgcDcbSetBaseDispatchIndirectArgsGetSize() -> u64 { 16 }
    /// SET_PREDICATION of four dwords (DeS, GR, SAROS, Silent Hill).
    fn sceAgcDcbSetPredicationDisableGetSize() -> u64 { 16 }
    fn sceAgcDcbSetZPassPredicationEnableGetSize() -> u64 { 16 }
    fn sceAgcDcbSetBoolPredicationEnableGetSize() -> u64 { 16 }
    /// Occlusion queries (DeS, Silent Hill).
    fn sceAgcDcbEndOcclusionQueryGetSize() -> u64 { 16 }
    fn sceAgcDcbBeginOcclusionQueryGetSize(kind: i32) -> u64 { begin_occlusion_size(kind) }

    // ---- state (DeS, GR, NBA, Ratchet, SAROS, SM2)
    fn sceAgcSetShaderInstrumentation(flags: u32) -> i32 {
        INSTRUMENTATION.store(flags, std::sync::atomic::Ordering::Relaxed);
        OK
    }
    fn sceAgcGetShaderInstrumentation() -> u32 { INSTRUMENTATION.load(std::sync::atomic::Ordering::Relaxed) }
    /// (DeS, GR, NBA.)
    fn sceAgcSetSemaphoreMemory(memory: u64, bytes: u64) -> i32 { set_semaphore_memory(&mut SEMAPHORE_MEMORY.lock(), memory, bytes, false) }
    /// (DeS, GR, NBA, Ratchet, SAROS, SM2.)
    fn sceAgcSetAmmSemaphoreMemory(memory: u64, bytes: u64) -> i32 { set_semaphore_memory(&mut SEMAPHORE_MEMORY.lock(), memory, bytes, true) }
    fn sceAgcGetSemaphoreLabel(index: u32, label: *mut u64) -> i32 {
        if label.is_null() { return ERR_INVALID; }
        match semaphore_label(*SEMAPHORE_MEMORY.lock(), index) {
            Ok(a) => { *label = a; OK }
            Err(e) => e,
        }
    }

    // ---- patches of written packets
    /// The asynchronous forms patch the same packets (DeS, GTA6, Silent Hill); the upper bits of the
    /// count dword stay.
    fn sceAgcAsyncCondExecPatchSetEnd(cmd: u64, end: u64) -> i32 {
        if opcode(cmd) != Some(op::COND_EXEC) { return ERR_WRONG_PACKET; }
        if end < cmd + 20 { return ERR_INVALID; }
        let c = dw(cmd, 4);
        *c = (*c & !0x3FFF) | (((end - (cmd + 20)) / 4) as u32 & 0x3FFF);
        OK
    }
    /// (DeS, Silent Hill.)
    fn sceAgcAsyncCondExecPatchSetCommandAddress(cmd: u64, addr: u64) -> i32 {
        if opcode(cmd) != Some(op::COND_EXEC) { return ERR_WRONG_PACKET; }
        let c = dw(cmd, 1);
        *c = (*c & 3) | (lo(addr) & !3);
        *dw(cmd, 2) = hi(addr);
        OK
    }
    /// (DeS.)
    fn sceAgcAsyncWriteDataPatchSetAddressOrOffset(cmd: u64, addr: u64) -> i32 {
        if opcode(cmd) != Some(op::WRITE_DATA) { return ERR_WRONG_PACKET; }
        *dw(cmd, 2) = lo(addr);
        *dw(cmd, 3) = hi(addr);
        OK
    }
    /// (DeS.) As `sceAgcWriteDataPatchSetDst`: `dst` in the encoding our writers take.
    fn sceAgcAsyncWriteDataPatchSetDst(cmd: u64, dst: u32) -> i32 {
        if opcode(cmd) != Some(op::WRITE_DATA) { return ERR_WRONG_PACKET; }
        let (sel, engine) = agc_sel(dst);
        let c = dw(cmd, 1);
        *c = (*c & !(0xF00 | (1 << 30))) | (sel << 8) | (engine << 30);
        if sel == 0 { *c &= !(1 << 20); }
        OK
    }
    /// The cache policy at bits 25-26, as `write_data` puts it (DeS).
    fn sceAgcWriteDataPatchSetCachePolicy(cmd: u64, policy: u32) -> i32 { write_data_cache_policy(cmd, policy) }
    fn sceAgcAsyncWriteDataPatchSetCachePolicy(cmd: u64, policy: u32) -> i32 { write_data_cache_policy(cmd, policy) }
    /// The engine at dword 1 bit 31, as `acquire_mem` puts it (DeS, GTA6).
    fn sceAgcAcquireMemSetEngine(cmd: u64, engine: u32) -> i32 {
        if opcode(cmd) != Some(op::ACQUIRE_MEM) { return ERR_WRONG_PACKET; }
        let c = dw(cmd, 1);
        *c = (*c & 0x7FFF_FFFF) | ((engine & 1) << 31);
        OK
    }
    /// The event of a RELEASE_MEM and its index, as `release_mem` sets them (DeS, Silent Hill).
    fn sceAgcQueueEndOfPipeActionPatchType(cmd: u64, action: u32) -> i32 {
        if opcode(cmd) != Some(op::RELEASE_MEM) { return ERR_WRONG_PACKET; }
        if action > 0x3F { return ERR_INVALID; }
        let index = if action >= 0x2F { 6 } else { 5 };
        let c = dw(cmd, 1);
        *c = (*c & !0xF3F) | action | (index << 8);
        OK
    }
    /// Its cache actions at bits 12-23 (DeS, Silent Hill).
    fn sceAgcQueueEndOfPipeActionPatchGcrCntl(cmd: u64, gcr: u32) -> i32 {
        if opcode(cmd) != Some(op::RELEASE_MEM) { return ERR_WRONG_PACKET; }
        if gcr > 0xFFF { return ERR_INVALID; }
        let c = dw(cmd, 1);
        *c = (*c & !(0xFFF << 12)) | (gcr_with_writeback(gcr) << 12);
        OK
    }
    /// A wait's compare function at dword 1 bits 0-2, our WAIT_REG_MEM written plain at `cmd` (DeS,
    /// Silent Hill).
    fn sceAgcWaitRegMemPatchCompareFunction(cmd: u64, function: u32) -> i32 {
        if !matches!(opcode(cmd), Some(op::WAIT_REG_MEM | op::WAIT_REG_MEM64)) { return ERR_WRONG_PACKET; }
        if function > 6 { return ERR_INVALID; }
        let c = dw(cmd, 1);
        *c = (*c & !7) | function;
        OK
    }
}

pub(super) fn register(r: &mut Registry) {
    reg!(r, "libSceAgc", [
        sceAgcAcbQueueEndOfShaderActionGetSize, sceAgcDcbQueueEndOfShaderActionGetSize, sceAgcAcbPrimeUtcl2GetSize, sceAgcDcbPrimeUtcl2GetSize,
        sceAgcAcbAtomicGdsGetSize, sceAgcDcbAtomicGdsGetSize, sceAgcDcbSetBaseDrawIndirectArgsGetSize, sceAgcDcbSetBaseDispatchIndirectArgsGetSize,
        sceAgcDcbSetPredicationDisableGetSize, sceAgcDcbSetZPassPredicationEnableGetSize, sceAgcDcbSetBoolPredicationEnableGetSize,
        sceAgcDcbEndOcclusionQueryGetSize, sceAgcDcbBeginOcclusionQueryGetSize,
        sceAgcSetShaderInstrumentation, sceAgcGetShaderInstrumentation, sceAgcSetSemaphoreMemory, sceAgcSetAmmSemaphoreMemory, sceAgcGetSemaphoreLabel,
        sceAgcAsyncCondExecPatchSetEnd, sceAgcAsyncCondExecPatchSetCommandAddress, sceAgcAsyncWriteDataPatchSetAddressOrOffset,
        sceAgcAsyncWriteDataPatchSetDst, sceAgcWriteDataPatchSetCachePolicy, sceAgcAsyncWriteDataPatchSetCachePolicy, sceAgcAcquireMemSetEngine,
        sceAgcQueueEndOfPipeActionPatchType, sceAgcQueueEndOfPipeActionPatchGcrCntl, sceAgcWaitRegMemPatchCompareFunction,
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet(opcode: u32, n: usize) -> Vec<u32> {
        let mut v = vec![0u32; n];
        v[0] = hdr(opcode, n as u32 - 1, false);
        v
    }

    #[test]
    fn sizes_are_those_titles_lay_out() {
        assert_eq!(begin_occlusion_size(0), 16);
        assert_eq!(begin_occlusion_size(1), 288);
        assert_eq!(begin_occlusion_size(2), 0);
        assert_eq!(begin_occlusion_size(-1), 0);
    }

    #[test]
    fn semaphore_memory_is_registered_once_aligned_and_zeroed() {
        let mut buf = vec![0xFFu8; 64 << 10];
        // (A 16 KiB aligned part of the buffer.)
        let base = (buf.as_mut_ptr() as u64).next_multiple_of(16 << 10);
        let mut slot = (0, 0);
        unsafe {
            assert_eq!(set_semaphore_memory(&mut slot, base, 1000, false), ERR_ALIGNMENT);
            assert_eq!(set_semaphore_memory(&mut slot, base + 4, 16 << 10, false), ERR_ALIGNMENT);
            assert_eq!(set_semaphore_memory(&mut slot, base, 2 << 30, false), ERR_RANGE);
            assert_eq!(set_semaphore_memory(&mut slot, base, 0, false), OK);
            assert_eq!(slot.1, 0);
            assert_eq!(semaphore_label(slot, 0), Err(ERR_UNREGISTERED));
            assert_eq!(set_semaphore_memory(&mut slot, base, 16 << 10, false), OK);
            assert!(std::slice::from_raw_parts(base as *const u8, 16 << 10).iter().all(|&b| b == 0));
            assert_eq!(set_semaphore_memory(&mut slot, base, 16 << 10, true), ERR_REGISTERED);
        }
        assert_eq!(semaphore_label(slot, 3), Ok(base + 96));
        assert_eq!(semaphore_label(slot, 511), Ok(base + 511 * 32));
        assert_eq!(semaphore_label(slot, 512), Err(ERR_RANGE));
        drop(buf);
    }

    #[test]
    fn patches_edit_their_own_packets_only() {
        unsafe {
            let mut cond = packet(op::COND_EXEC, 5);
            cond[4] = 0xC000;
            let c = cond.as_mut_ptr() as u64;
            assert_eq!(sceAgcAsyncCondExecPatchSetEnd(c, c + 20 + 4 * 7), OK);
            assert_eq!(cond[4], 0xC007);
            cond[1] = 3;
            assert_eq!(sceAgcAsyncCondExecPatchSetCommandAddress(c, 0x1_2345_6788), OK);
            assert_eq!((cond[1], cond[2]), (0x2345_678B, 1));

            let mut rel = packet(op::RELEASE_MEM, 8);
            rel[1] = 0x0200_0000;
            let r = rel.as_mut_ptr() as u64;
            assert_eq!(sceAgcQueueEndOfPipeActionPatchType(r, 0x30), OK);
            assert_eq!(rel[1], 0x0200_0000 | 0x30 | 6 << 8);
            assert_eq!(sceAgcQueueEndOfPipeActionPatchType(r, 0x14), OK);
            assert_eq!(rel[1] & 0xF3F, 0x14 | 5 << 8);
            assert_eq!(sceAgcQueueEndOfPipeActionPatchGcrCntl(r, 0x100), OK);
            assert_eq!((rel[1] >> 12) & 0xFFF, 0x300);
            assert_eq!(sceAgcQueueEndOfPipeActionPatchGcrCntl(r, 0x1000), ERR_INVALID);
            assert_eq!(sceAgcQueueEndOfPipeActionPatchType(c, 0x14), ERR_WRONG_PACKET);

            let mut wd = packet(op::WRITE_DATA, 5);
            let w = wd.as_mut_ptr() as u64;
            wd[1] = 1 << 20;
            assert_eq!(sceAgcWriteDataPatchSetCachePolicy(w, 2), OK);
            assert_eq!(wd[1], 1 << 20 | 2 << 25);
            assert_eq!(sceAgcAsyncWriteDataPatchSetCachePolicy(w, 4), ERR_INVALID);
            assert_eq!(sceAgcAsyncWriteDataPatchSetDst(w, 5 << 1 | 1), OK);
            assert_eq!(wd[1] & (0xF00 | 1 << 30 | 1 << 20), 5 << 8 | 1 << 30 | 1 << 20);
            // (Register destination: no write confirm.)
            assert_eq!(sceAgcAsyncWriteDataPatchSetDst(w, 0), OK);
            assert_eq!(wd[1] & (0xF00 | 1 << 20), 0);
            assert_eq!(sceAgcAsyncWriteDataPatchSetAddressOrOffset(w, 0x5_0000_0010), OK);
            assert_eq!((wd[2], wd[3]), (0x10, 5));

            let mut acq = packet(op::ACQUIRE_MEM, 8);
            acq[1] = 0x1234;
            let a = acq.as_mut_ptr() as u64;
            assert_eq!(sceAgcAcquireMemSetEngine(a, 3), OK);
            assert_eq!(acq[1], 0x8000_1234);
            assert_eq!(sceAgcAcquireMemSetEngine(w, 1), ERR_WRONG_PACKET);

            let mut wait = packet(op::WAIT_REG_MEM64, 9);
            wait[1] = 0x13;
            let k = wait.as_mut_ptr() as u64;
            assert_eq!(sceAgcWaitRegMemPatchCompareFunction(k, 6), OK);
            assert_eq!(wait[1], 0x16);
            assert_eq!(sceAgcWaitRegMemPatchCompareFunction(k, 7), ERR_INVALID);
            assert_eq!(sceAgcWaitRegMemPatchCompareFunction(0, 3), ERR_WRONG_PACKET);
        }
    }

    #[test]
    fn instrumentation_flags_read_back() {
        unsafe {
            assert_eq!(sceAgcSetShaderInstrumentation(0x15), OK);
            assert_eq!(sceAgcGetShaderInstrumentation(), 0x15);
            sceAgcSetShaderInstrumentation(0);
        }
    }
}
