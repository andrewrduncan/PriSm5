//! Runtime logging for the host floating-point entry controls.
pub use ::platform::fpu::{Controls, GUEST, controls, set};

pub fn enter() {
    ::platform::fpu::enter(|before| {
        crate::info!("Linux guest FP entry: x87 {:#x} MXCSR {:#x} -> x87 {:#x} MXCSR {:#x}", before.x87, before.mxcsr, GUEST.x87, GUEST.mxcsr);
    });
}
