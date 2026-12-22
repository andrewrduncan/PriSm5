//! Runtime logging for the host floating-point entry controls.
pub use ::platform::fpu::{Controls, HOST, controls, guest, set};

pub fn enter() {
    ::platform::fpu::enter(|before| {
        let mxcsr = if ::platform::fpu::inherit() { ::platform::fpu::modes(before.mxcsr) } else { guest().mxcsr };
        crate::info!("Linux guest FP entry: x87 {:#x} MXCSR {:#x} -> x87 {:#x} MXCSR {:#x}", before.x87, before.mxcsr, guest().x87, mxcsr);
    });
}
