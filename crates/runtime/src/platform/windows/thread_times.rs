pub use ::platform::thread_times::thread_times;

/// Scheduled CPU time estimated from the same cycle counter as the renderer census.
pub fn own_ns() -> u64 {
    (crate::gpu::threadcpu::ms(crate::gpu::threadcpu::own_cycles()) * 1_000_000.0) as u64
}
