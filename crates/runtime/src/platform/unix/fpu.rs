//! Runtime logging for the host floating-point entry controls.
use ::platform::fpu::GUEST;
#[cfg(test)]
pub use ::platform::fpu::{Controls, controls, set};

pub fn enter() {
    ::platform::fpu::enter(|before| {
        crate::info!("Linux guest FP entry: x87 {:#x} MXCSR {:#x} -> x87 {:#x} MXCSR {:#x}", before.x87, before.mxcsr, GUEST.x87, GUEST.mxcsr);
    });
}
