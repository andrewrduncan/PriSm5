//! Start values kept per command buffer (`exec::push_translated`): every translated layout has the
//! same one push-constant range (`exec::bases_range`), so its layouts are compatible for push
//! constants and the base addresses pushed once stay valid through every translated bind and
//! draw that follows in that command buffer. They are pushed again only after something else
//! changed the push-constant state: a push through another layout (our own kernels, the
//! presenter, the upscalers), or the command buffer beginning anew. This module sees both at the
//! device's own functions (`install`, outermost, above deferred recording), so no caller can
//! forget it. Before the first pushed bases (`activate`) it only passes the calls on.

use ash::vk;
use ash::vk::Handle;
use std::cell::Cell;
use std::collections::HashSet;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static NEXT_PUSH: OnceLock<vk::PFN_vkCmdPushConstants> = OnceLock::new();
static NEXT_BEGIN: OnceLock<vk::PFN_vkBeginCommandBuffer> = OnceLock::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// Command buffers whose pushed bases are valid now.
static VALID: parking_lot::Mutex<Option<HashSet<u64>>> = parking_lot::Mutex::new(None);

thread_local! {
    /// A translated push in progress (`ours`): it doesn't disturb the bases.
    static OURS: Cell<bool> = const { Cell::new(false) };
}

/// The device's push and begin functions noted here, the rest as they are.
pub fn install(device: ash::Device) -> ash::Device {
    let mut f0 = device.fp_v1_0().clone();
    let _ = NEXT_PUSH.set(f0.cmd_push_constants);
    let _ = NEXT_BEGIN.set(f0.begin_command_buffer);
    f0.cmd_push_constants = push_constants;
    f0.begin_command_buffer = begin_command_buffer;
    ash::Device::from_parts_1_3(device.handle(), f0, device.fp_v1_1().clone(), device.fp_v1_2().clone(), device.fp_v1_3().clone())
}

/// From the first pushed bases on, pushes and begins are noted.
pub fn activate() {
    ACTIVE.store(true, Ordering::Release);
}

/// Whether `cmd`'s pushed bases are valid now.
pub fn valid(cmd: vk::CommandBuffer) -> bool {
    VALID.lock().as_ref().is_some_and(|s| s.contains(&cmd.as_raw()))
}

/// `cmd`'s bases were just pushed.
pub fn set_valid(cmd: vk::CommandBuffer) {
    VALID.lock().get_or_insert_with(HashSet::new).insert(cmd.as_raw());
}

fn forget(cmd: vk::CommandBuffer) {
    if let Some(s) = VALID.lock().as_mut() {
        s.remove(&cmd.as_raw());
    }
}

/// Runs a translated push (`f`): it leaves the bases as they are.
pub fn ours<R>(f: impl FnOnce() -> R) -> R {
    OURS.with(|o| o.set(true));
    let r = f();
    OURS.with(|o| o.set(false));
    r
}

unsafe extern "system" fn push_constants(cb: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, off: u32, size: u32, p: *const std::ffi::c_void) {
    if ACTIVE.load(Ordering::Relaxed) && !OURS.with(|o| o.get()) {
        forget(cb);
    }
    unsafe { (NEXT_PUSH.get().expect("installed"))(cb, layout, stages, off, size, p) }
}

unsafe extern "system" fn begin_command_buffer(cb: vk::CommandBuffer, info: *const vk::CommandBufferBeginInfo<'_>) -> vk::Result {
    if ACTIVE.load(Ordering::Relaxed) {
        forget(cb);
    }
    unsafe { (NEXT_BEGIN.get().expect("installed"))(cb, info) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pushed_bases_stay_valid_until_another_push_or_a_new_begin() {
        let a = vk::CommandBuffer::from_raw(0x5eed_0001);
        let b = vk::CommandBuffer::from_raw(0x5eed_0002);
        activate();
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
    }

    unsafe extern "system" fn noop_push(_: vk::CommandBuffer, _: vk::PipelineLayout, _: vk::ShaderStageFlags, _: u32, _: u32, _: *const std::ffi::c_void) {}
    unsafe extern "system" fn noop_begin(_: vk::CommandBuffer, _: *const vk::CommandBufferBeginInfo<'_>) -> vk::Result {
        vk::Result::SUCCESS
    }
}
