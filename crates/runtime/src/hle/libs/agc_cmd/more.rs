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
    unsafe { std::ptr::write_bytes(::platform::guestspace::host(memory as u64) as *mut u8, 0, bytes as usize) };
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

/// The text of a marker span: `length` bytes at `text`, not NUL-terminated (at most 255
/// characters kept, as `marker` keeps them).
unsafe fn span_text(text: *const u8, length: u32) -> String {
    if text.is_null() || length == 0 {
        return String::new();
    }
    let bytes = unsafe { std::slice::from_raw_parts(text, length as usize) };
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).chars().take(255).collect()
}

/// ATOMIC_MEM's dwords after the header: op, command, cache policy and engine, then the address,
/// source and compare data and the loop interval in 64-cycle units.
#[allow(clippy::too_many_arguments)]
fn atomic_mem_body(engine: u32, atomic: u32, command: u32, cache_policy: u32, addr: u64, src: u64, cmp: u64, interval: u32) -> [u32; 8] {
    [(atomic & 0x7F) | ((command & 0xF) << 8) | ((cache_policy & 3) << 25) | ((engine & 3) << 30), lo(addr), hi(addr), lo(src), hi(src), lo(cmp), hi(cmp), ((interval & 0xFFFF) >> 6) & 0x3FF]
}

/// ATOMIC_GDS's dwords after the header (a bit layout from public sources, not measured on a
/// console; our command processor leaves the packet unexecuted).
#[allow(clippy::too_many_arguments)]
fn atomic_gds_body(engine: u32, control: u32, mode: u32, gds_op: u32, src: u32, offset: u32, index: u32, mask: u32, data: u32, cmp: u64, extra: u64) -> [u32; 10] {
    let mut c = (control & 0xFF) | (((control >> 9) & 1) << 16) | (((control >> 5) & 1) << 18) | (((control >> 6) & 1) << 20) | ((engine & 3) << 30);
    if control & (1 << 5) == 0 && mode == 1 {
        c |= 1 << 17;
    }
    [c, ((gds_op & 1) << 8) | (src & 0x3F), offset & 0xFFFF, index & 0xFFFF, mask & 0x00FF_00FF, data, lo(cmp), hi(cmp), lo(extra), hi(extra)]
}

/// PRIME_UTCL2's dwords after the header: permission and mode (graphics engine on the graphics
/// queue), the 16 KiB page and the page count.
fn prime_utcl2_body(compute: bool, permission: u32, mode: u32, addr: u64, pages: u32) -> [u32; 4] {
    [(permission & 7) | ((mode & 1) << 3) | if compute { 0 } else { 1 << 30 }, lo(addr) & !0x3FFF, hi(addr), pages & 0x3FFF]
}

/// The memory semaphore as the console's library writes it, 11 dwords: a user-data tag naming the
/// semaphore (SET_UCONFIG_REG 0x342), then for a signal a 3-dword NOP and the MEM_SEMAPHORE, for a
/// wait the MEM_SEMAPHORE and a closing tag; other operations the tag and the packet alone.
fn mem_semaphore_packets(compute: bool, addr: u64, mailbox: u32, signal_type: u32, operation: u32) -> Vec<u32> {
    let operation = operation & 7;
    let tag = match operation {
        6 => 0xC901_0000,
        7 => 0xC902_0000,
        _ => 0xC900_0000,
    } | (hi(addr) & 0xFFFF);
    let mut v = vec![0xC002_7900, 0x342, tag, lo(addr)];
    if operation == 6 {
        v.extend_from_slice(&[0xC001_1000, 0, 0]);
    }
    v.extend_from_slice(&[0xC002_3900, lo(addr) & !7, hi(addr), (operation << 29) | ((signal_type & 1) << 20) | ((mailbox & 1) << 16)]);
    if operation == 7 {
        v.extend_from_slice(&[if compute { 0xC001_7900 } else { 0xC001_7904 }, 0x342, 0xC900_0000]);
    }
    v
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
        let words = (end - (cmd + 20)) / 4;
        if words > 0x3FFF {
            // (The field holds 14 bits, as on the console, which keeps the low ones too; said
            // once, R3's N2.)
            crate::hle::stub_log("sceAgcAsyncCondExecPatchSetEnd: a block longer than 0x3FFF dwords cut to 14 bits", words as i64);
        }
        let c = dw(cmd, 4);
        *c = (*c & !0x3FFF) | (words as u32 & 0x3FFF);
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
        // (As `sceAgcWriteDataPatchSetDst`, write confirmation left as it is, R3's N1.)
        *c = (*c & !(0xF00 | (1 << 30))) | (sel << 8) | (engine << 30);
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

    // ---- packets (the Acb ones DeS, GR, NBA, Ratchet, SAROS, SM2, Silent Hill; the Dcb ones DeS
    // and Silent Hill, the marker spans as listed)
    #[allow(clippy::too_many_arguments)]
    fn sceAgcAcbAtomicMem(cb: u64, atomic: u32, command: u32, addr: u64, cache_policy: u32, src: u64, cmp: u64, interval: u32) -> u64 {
        let mut v = vec![hdr(op::ATOMIC_MEM, 8, ACB)];
        v.extend_from_slice(&atomic_mem_body(0, atomic, command, cache_policy, addr, src, cmp, interval));
        emit(cb, &v)
    }
    /// (The graphics form takes the cache policy before the address, and an engine first.)
    #[allow(clippy::too_many_arguments)]
    fn sceAgcDcbAtomicMem(cb: u64, engine: u32, atomic: u32, command: u32, cache_policy: u32, addr: u64, src: u64, cmp: u64, interval: u32) -> u64 {
        let mut v = vec![hdr(op::ATOMIC_MEM, 8, DCB)];
        v.extend_from_slice(&atomic_mem_body(engine, atomic, command, cache_policy, addr, src, cmp, interval));
        emit(cb, &v)
    }
    #[allow(clippy::too_many_arguments)]
    fn sceAgcAcbAtomicGds_0900(cb: u64, control: u32, mode: u32, gds_op: u32, src: u32, offset: u32, index: u32, mask: u32, data: u32, cmp: u64, extra: u64) -> u64 {
        let mut v = vec![hdr(op::ATOMIC_GDS, 10, ACB)];
        v.extend_from_slice(&atomic_gds_body(0, control, mode, gds_op, src, offset, index, mask, data, cmp, extra));
        emit(cb, &v)
    }
    #[allow(clippy::too_many_arguments)]
    fn sceAgcDcbAtomicGds_0900(cb: u64, engine: u32, control: u32, mode: u32, gds_op: u32, src: u32, offset: u32, index: u32, mask: u32, data: u32, cmp: u64, extra: u64) -> u64 {
        let mut v = vec![hdr(op::ATOMIC_GDS, 10, DCB)];
        v.extend_from_slice(&atomic_gds_body(engine, control, mode, gds_op, src, offset, index, mask, data, cmp, extra));
        emit(cb, &v)
    }
    fn sceAgcAcbPrimeUtcl2(cb: u64, permission: u32, mode: u32, addr: u64, pages: u32) -> u64 {
        let mut v = vec![hdr(op::PRIME_UTCL2, 4, ACB)];
        v.extend_from_slice(&prime_utcl2_body(ACB, permission, mode, addr, pages));
        emit(cb, &v)
    }
    fn sceAgcDcbPrimeUtcl2(cb: u64, permission: u32, mode: u32, addr: u64, pages: u32) -> u64 {
        let mut v = vec![hdr(op::PRIME_UTCL2, 4, DCB)];
        v.extend_from_slice(&prime_utcl2_body(DCB, permission, mode, addr, pages));
        emit(cb, &v)
    }
    /// (A signal is operation 6, a wait 7; the semaphore a label of `sceAgcGetSemaphoreLabel`.)
    fn sceAgcAcbMemSemaphore(cb: u64, addr: u64, mailbox: u32, signal_type: u32, operation: u32) -> u64 { emit(cb, &mem_semaphore_packets(ACB, addr, mailbox, signal_type, operation)) }
    fn sceAgcDcbMemSemaphore(cb: u64, addr: u64, mailbox: u32, signal_type: u32, operation: u32) -> u64 { emit(cb, &mem_semaphore_packets(DCB, addr, mailbox, signal_type, operation)) }
    /// Marker spans: `length` bytes of text, as the pushed and set markers (DeS, GR, NBA, Ratchet,
    /// SAROS, SM2 the Acb ones; DeS the Dcb ones).
    fn sceAgcDcbPushMarkerSpan(cb: u64, text: *const u8, length: u32, color: u32) -> u64 { private(cb, DCB, pop::PUSH_MARKER, &marker_payload(color, &span_text(text, length))) }
    fn sceAgcDcbSetMarkerSpan(cb: u64, text: *const u8, length: u32, color: u32) -> u64 { private(cb, DCB, pop::SET_MARKER, &marker_payload(color, &span_text(text, length))) }
    fn sceAgcAcbPushMarkerSpan(cb: u64, text: *const u8, length: u32, color: u32) -> u64 { private(cb, ACB, pop::PUSH_MARKER, &marker_payload(color, &span_text(text, length))) }
    fn sceAgcAcbSetMarkerSpan(cb: u64, text: *const u8, length: u32, color: u32) -> u64 { private(cb, ACB, pop::SET_MARKER, &marker_payload(color, &span_text(text, length))) }
    /// A workload stream gone inactive: nothing to do here, as for the active and complete ones
    /// (9 dwords, the console driver's packet size).
    fn sceAgcDcbSetWorkloadStreamInactive(cb: u64, stream: u32) -> u64 { private(cb, DCB, pop::WORKLOAD_INACTIVE, &[stream, 0, 0, 0, 0, 0]) }
    fn sceAgcAcbSetWorkloadStreamInactive(cb: u64, stream: u32) -> u64 { private(cb, ACB, pop::WORKLOAD_INACTIVE, &[stream, 0, 0, 0, 0, 0]) }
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
        sceAgcAcbAtomicMem, sceAgcDcbAtomicMem, sceAgcAcbAtomicGds_0900, sceAgcDcbAtomicGds_0900, sceAgcAcbPrimeUtcl2, sceAgcDcbPrimeUtcl2,
        sceAgcAcbMemSemaphore, sceAgcDcbMemSemaphore, sceAgcDcbPushMarkerSpan, sceAgcDcbSetMarkerSpan, sceAgcAcbPushMarkerSpan,
        sceAgcAcbSetMarkerSpan, sceAgcDcbSetWorkloadStreamInactive, sceAgcAcbSetWorkloadStreamInactive,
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
            assert!(std::slice::from_raw_parts(::platform::guestspace::host(base as u64) as *const u8, 16 << 10).iter().all(|&b| b == 0));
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
            // (Register destination: write confirmation left as it was, as the plain form does.)
            assert_eq!(sceAgcAsyncWriteDataPatchSetDst(w, 0), OK);
            assert_eq!(wd[1] & (0xF00 | 1 << 20), 1 << 20);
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
    fn packets_fill_their_fields() {
        let a = atomic_mem_body(1, 0x8F, 0x12, 5, 0x1_0000_0004, 0x2_0000_0003, 0x3_0000_0002, 0x1FC0);
        assert_eq!(a, [0x0F | 2 << 8 | 1 << 25 | 1 << 30, 4, 1, 3, 2, 2, 3, 0x7F]);
        let g = atomic_gds_body(2, 0x2FF | 1 << 9, 1, 3, 0x7F, 0x1_0010, 7, 0xFFFF_FFFF, 9, 0x1_0000_0002, 0x3_0000_0004);
        // (Control bit 5 set: no bit 17 from the mode.)
        assert_eq!(g[0], 0xFF | 1 << 16 | 1 << 18 | 1 << 20 | 2 << 30);
        assert_eq!(&g[1..], &[1 << 8 | 0x3F, 0x10, 7, 0x00FF_00FF, 9, 2, 1, 4, 3]);
        assert_eq!(atomic_gds_body(0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0)[0], 1 << 17);
        assert_eq!(prime_utcl2_body(false, 0xF, 3, 0x1_0000_7FFF, 0x5_0001), [7 | 1 << 3 | 1 << 30, 0x4000, 1, 1]);
        assert_eq!(prime_utcl2_body(true, 2, 0, 0, 3)[0], 2);
    }

    #[test]
    fn a_memory_semaphore_is_eleven_dwords_with_its_tags() {
        let s = mem_semaphore_packets(false, 0x2_0000_1238, 1, 1, 6);
        assert_eq!(s.len(), 11);
        assert_eq!(&s[..4], &[0xC002_7900, 0x342, 0xC901_0002, 0x1238]);
        assert_eq!(&s[4..7], &[0xC001_1000, 0, 0]);
        assert_eq!(&s[7..], &[0xC002_3900, 0x1238, 2, 6 << 29 | 1 << 20 | 1 << 16]);
        let w = mem_semaphore_packets(true, 0x2_0000_1238, 0, 0, 7);
        assert_eq!(w.len(), 11);
        assert_eq!(w[2], 0xC902_0002);
        assert_eq!(&w[4..8], &[0xC002_3900, 0x1238, 2, 7 << 29]);
        assert_eq!(&w[8..], &[0xC001_7900, 0x342, 0xC900_0000]);
        assert_eq!(mem_semaphore_packets(false, 0x1000, 0, 0, 7)[8], 0xC001_7904);
        assert_eq!(mem_semaphore_packets(false, 0x1000, 0, 0, 2).len(), 8);
        // (Every header's count matches the dwords that follow, as the command processor reads them.)
        for v in [s, w] {
            let mut i = 0;
            while i < v.len() {
                i += 2 + ((v[i] >> 16) & 0x3FFF) as usize;
            }
            assert_eq!(i, v.len());
        }
    }

    #[test]
    fn a_span_takes_its_length_not_a_terminator() {
        let t = b"frame passXYZ";
        unsafe {
            assert_eq!(span_text(t.as_ptr(), 10), "frame pass");
            assert_eq!(span_text(t.as_ptr(), 0), "");
            assert_eq!(span_text(std::ptr::null(), 4), "");
            assert_eq!(span_text(b"ab\0cd".as_ptr(), 5), "ab");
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
