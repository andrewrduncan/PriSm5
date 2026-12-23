//! Start values kept per command buffer (`exec::push_translated`): every translated layout has the
//! same one push-constant range (`exec::bases_range`), so its layouts are compatible for push
//! constants and the base addresses pushed once stay valid through every translated bind and
//! draw that follows in that command buffer. They are pushed again only after something else
//! changed the push-constant state: a push through another layout (our own kernels, the
//! presenter, the upscalers), or the command buffer beginning anew. This module sees both at the
//! device's own functions (`install`, outermost, above deferred recording), so no caller can
//! forget it. Steps recorded by another function table (the vendor upscalers, through
//! `defer::external`) forget it there (`forget`). Before the first pushed bases (`activate`) it
//! only passes the calls on.
//!
//! Replayed lists (`defer`) are spliced into one command buffer and cut at seams; the order the
//! record saw isn't the order played. So replay pushes the bases itself (`replay_bases`, bytes
//! from the bases' offset only, the heads untouched) where that order breaks: at each list's
//! start, after each cut and after each step recorded by another function table (R2).
//!
//! The record is a table of atomics by the command buffer's handle, no lock in the draw path (R2:
//! a shared lock on the parallel recorders cost NBA dearly today): a slot holds the handle whose
//! bases are valid; two handles in one slot only push once more than needed.

use ash::vk;
use ash::vk::Handle;
use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static NEXT_PUSH: OnceLock<vk::PFN_vkCmdPushConstants> = OnceLock::new();
static NEXT_BEGIN: OnceLock<vk::PFN_vkBeginCommandBuffer> = OnceLock::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);
static DEVICE: OnceLock<ash::Device> = OnceLock::new();

/// What replay pushes: a layout of the shared range alone, its stages, the bases' offset and bytes.
struct Replay {
    layout: vk::PipelineLayout,
    stages: vk::ShaderStageFlags,
    offset: u32,
    bases: super::super::exec::BaseBytes,
}
static REPLAY: OnceLock<Replay> = OnceLock::new();
/// Command buffers whose pushed bases are valid now, by a hash of the handle.
const SLOTS: usize = 4096;
static VALID: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];

fn slot(raw: u64) -> &'static AtomicU64 {
    &VALID[((raw ^ (raw >> 17) ^ (raw >> 31)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52) as usize % SLOTS]
}

thread_local! {
    /// A translated push in progress (`ours`): it doesn't disturb the bases.
    static OURS: Cell<bool> = const { Cell::new(false) };
}

/// The device's push and begin functions noted here, the rest as they are.
pub fn install(device: ash::Device) -> ash::Device {
    let _ = DEVICE.set(device.clone());
    let mut f0 = device.fp_v1_0().clone();
    let _ = NEXT_PUSH.set(f0.cmd_push_constants);
    let _ = NEXT_BEGIN.set(f0.begin_command_buffer);
    f0.cmd_push_constants = push_constants;
    f0.begin_command_buffer = begin_command_buffer;
    ash::Device::from_parts_1_3(device.handle(), f0, device.fp_v1_1().clone(), device.fp_v1_2().clone(), device.fp_v1_3().clone())
}

/// From the first pushed bases on, pushes and begins are noted; replay gets a layout of the shared
/// range (`stages`, bytes 0..`size`) to push `bases` at `offset` with.
pub fn activate(bases: super::super::exec::BaseBytes, stages: vk::ShaderStageFlags, offset: u32, size: u32) {
    if let Some(d) = DEVICE.get() {
        REPLAY.get_or_init(|| {
            let range = [vk::PushConstantRange { stage_flags: stages, offset: 0, size }];
            let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None) }.unwrap_or_else(|e| {
                // (Without it replay can't push them where its order breaks, and programs would
                // read stale bases after a cut: the session stops at start, said, R2.)
                panic!("gpu: no pipeline layout for replay to push the start values with ({e:?}); the session can't run safely without it");
            });
            Replay { layout, stages, offset, bases }
        });
    }
    ACTIVE.store(true, Ordering::Release);
}

/// Replay's push of the bases into `cb` (`defer`), straight to the driver, where the recorded
/// order breaks: a list's start, after a cut, after another table's step.
pub fn replay_bases(cb: vk::CommandBuffer) {
    if !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    if let Some(r) = REPLAY.get().filter(|r| r.layout != vk::PipelineLayout::null()) {
        REPLAYED.fetch_add(1, Ordering::Relaxed);
        unsafe { (NEXT_PUSH.get().expect("installed"))(cb, r.layout, r.stages, r.offset, r.bases.len() as u32, r.bases.as_ptr().cast()) };
    }
}

/// Replay's pushes of the bases (the status line).
pub static REPLAYED: AtomicU64 = AtomicU64::new(0);

/// Whether `cmd`'s pushed bases are valid now.
pub fn valid(cmd: vk::CommandBuffer) -> bool {
    let raw = cmd.as_raw();
    raw != 0 && slot(raw).load(Ordering::Acquire) == raw
}

/// `cmd`'s bases were just pushed.
pub fn set_valid(cmd: vk::CommandBuffer) {
    slot(cmd.as_raw()).store(cmd.as_raw(), Ordering::Release);
}

/// `cmd`'s bases are no longer valid (another layout's push, a new begin, a step recorded by
/// another function table).
pub fn forget(cmd: vk::CommandBuffer) {
    forget_by(cmd, EXTERNAL);
}

/// Forgets that dropped valid bases, by cause [another layout's push, a begin, an external step].
pub static FORGOT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const PUSH: usize = 0;
const BEGIN: usize = 1;
const EXTERNAL: usize = 2;

/// Pushes through another layout that dropped valid bases, by (graphics or compute stages, size in
/// words): which of our kernels pushes between translated draws.
pub static FOREIGN: [AtomicU64; 128] = [const { AtomicU64::new(0) }; 128];

fn forget_by(cmd: vk::CommandBuffer, cause: usize) -> bool {
    if !ACTIVE.load(Ordering::Relaxed) {
        return false;
    }
    let raw = cmd.as_raw();
    let dropped = slot(raw).compare_exchange(raw, 0, Ordering::AcqRel, Ordering::Relaxed).is_ok();
    if dropped {
        FORGOT[cause].fetch_add(1, Ordering::Relaxed);
    }
    dropped
}

/// The status line's words for what dropped the bases (empty before any).
pub fn forgot_line() -> String {
    let n = |i: usize| FORGOT[i].load(Ordering::Relaxed);
    if n(PUSH) + n(BEGIN) + n(EXTERNAL) == 0 {
        return String::new();
    }
    let mut top: Vec<(u64, usize)> = FOREIGN.iter().enumerate().map(|(k, c)| (c.load(Ordering::Relaxed), k)).filter(|c| c.0 > 0).collect();
    top.sort_unstable_by(|a, b| b.cmp(a));
    let top: Vec<String> = top.iter().take(4).map(|&(c, k)| format!("{} {} bytes {c}", if k >= 64 { "compute" } else { "graphics" }, 4 * (k % 64))).collect();
    format!("start values dropped by: another layout's push {}, a begin {}, an external step {} (pushes: {})", n(PUSH), n(BEGIN), n(EXTERNAL), top.join(", "))
}

/// Runs a translated push (`f`): it leaves the bases as they are.
pub fn ours<R>(f: impl FnOnce() -> R) -> R {
    OURS.with(|o| o.set(true));
    let r = f();
    OURS.with(|o| o.set(false));
    r
}

unsafe extern "system" fn push_constants(cb: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, off: u32, size: u32, p: *const std::ffi::c_void) {
    if !OURS.with(|o| o.get()) && forget_by(cb, PUSH) {
        let compute = stages == vk::ShaderStageFlags::COMPUTE;
        FOREIGN[usize::from(compute) * 64 + (size as usize / 4).min(63)].fetch_add(1, Ordering::Relaxed);
    }
    unsafe { (NEXT_PUSH.get().expect("installed"))(cb, layout, stages, off, size, p) }
}

unsafe extern "system" fn begin_command_buffer(cb: vk::CommandBuffer, info: *const vk::CommandBufferBeginInfo<'_>) -> vk::Result {
    forget_by(cb, BEGIN);
    unsafe { (NEXT_BEGIN.get().expect("installed"))(cb, info) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pushed_bases_stay_valid_until_another_push_or_a_new_begin() {
        let a = vk::CommandBuffer::from_raw(0x5eed_0001);
        let b = vk::CommandBuffer::from_raw(0x5eed_0002);
        activate([0; 8], vk::ShaderStageFlags::COMPUTE, 32, 40);
        set_valid(a);
        set_valid(b);
        assert!(valid(a) && valid(b));
        // A translated push leaves them; another one forgets its own command buffer's only.
        let _ = NEXT_PUSH.set(noop_push);
        let _ = NEXT_BEGIN.set(noop_begin);
        ours(|| unsafe { push_constants(a, vk::PipelineLayout::null(), vk::ShaderStageFlags::COMPUTE, 0, 0, std::ptr::null()) });
        assert!(valid(a));
        unsafe { push_constants(a, vk::PipelineLayout::null(), vk::ShaderStageFlags::COMPUTE, 0, 0, std::ptr::null()) };
        assert!(!valid(a) && valid(b));
        // A command buffer begun anew has none.
        unsafe { begin_command_buffer(b, std::ptr::null()) };
        assert!(!valid(b));
        // A step recorded by another function table forgets them (`defer::external`, run at once
        // for a command buffer no thread claimed), so the next translated push carries them.
        set_valid(a);
        super::super::defer::external(a, Box::new(|_| {}));
        assert!(!valid(a));
        // Two handles in one slot: the later one holds it, the earlier pushes again; forgetting
        // the earlier leaves the later.
        let c = (1..u64::MAX).map(vk::CommandBuffer::from_raw).find(|&c| c != a && std::ptr::eq(slot(c.as_raw()), slot(a.as_raw()))).unwrap();
        set_valid(a);
        set_valid(c);
        assert!(!valid(a) && valid(c));
        forget(a);
        assert!(valid(c));
    }

    unsafe extern "system" fn noop_push(_: vk::CommandBuffer, _: vk::PipelineLayout, _: vk::ShaderStageFlags, _: u32, _: u32, _: *const std::ffi::c_void) {}
    unsafe extern "system" fn noop_begin(_: vk::CommandBuffer, _: *const vk::CommandBufferBeginInfo<'_>) -> vk::Result {
        vk::Result::SUCCESS
    }
}
