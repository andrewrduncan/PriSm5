//! `DS_GPU_LIST_CENSUS=1` (diagnosis, ARCH for MAIN 09:17: GR's card-built list in Vulkan): of
//! the compute dispatches inside a command list the GPU wrote (a taken branch of at least 4,096
//! dwords on the main graphics queue), which could be generated on the GPU with
//! VK_EXT_device_generated_commands. A dispatch qualifies only if its translation needs no CPU work
//! per dispatch: no images or samplers (VkImageViews the CPU picks), every load and buffer GPU
//! resolved (`Spec::addresses`, `gpu_loads`, `gpu_res`), no learning, not partial. Every 600
//! list dispatches (the first ten times) one line a program: dispatches, resources, why not.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

use rdna::translate::{Learn, ResSpec, Spec};

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_GPU_LIST_CENSUS").as_deref() == Ok("1"))
}

/// Why a dispatch of this translation could not be generated on the GPU (empty: it could).
pub fn blockers(spec: &Spec, loads: usize) -> Vec<&'static str> {
    let mut why = Vec::new();
    if spec.resources.iter().any(|r| matches!(r, ResSpec::Image { .. })) {
        why.push("images");
    }
    if spec.resources.iter().any(|r| matches!(r, ResSpec::Sampler)) {
        why.push("samplers");
    }
    if !spec.addresses {
        why.push("buffers bound");
    }
    let buffers = spec.resources.iter().filter(|r| matches!(r, ResSpec::Buffer { .. } | ResSpec::Global)).count();
    let all = |mask: u64, n: usize| n == 0 || (n <= 64 && mask.count_ones() as usize >= n);
    if !all(spec.gpu_loads, loads) {
        why.push("CPU loads");
    }
    if !all(spec.gpu_res, buffers) {
        why.push("CPU buffers");
    }
    if spec.learn != Learn::No {
        why.push("learns");
    }
    if spec.partial {
        why.push("partial");
    }
    why
}

#[derive(Default)]
struct Census {
    programs: BTreeMap<u64, (u64, String)>,
    dispatches: u64,
    ok: u64,
    reports: u32,
}

pub fn note(program: u64, spec: &Spec, loads: usize, frame: u64) {
    static C: OnceLock<Mutex<Census>> = OnceLock::new();
    let mut c = C.get_or_init(Default::default).lock().unwrap();
    let why = blockers(spec, loads);
    c.dispatches += 1;
    c.ok += why.is_empty() as u64;
    let images = spec.resources.iter().filter(|r| matches!(r, ResSpec::Image { .. })).count();
    let line = format!("res {} (images {images}) loads {loads} gpu_loads {:#x} gpu_res {:#x} addresses {}: {}",
        spec.resources.len(), spec.gpu_loads, spec.gpu_res, spec.addresses,
        if why.is_empty() { "DGC ok".to_string() } else { why.join(", ") });
    let e = c.programs.entry(program).or_default();
    e.0 += 1;
    e.1 = line;
    if c.dispatches % 600 == 0 && c.reports < 10 {
        c.reports += 1;
        crate::info!("gpu list census (flip {frame}): {} dispatches in GPU-built lists, {} could be generated on the GPU; {} programs:",
            c.dispatches, c.ok, c.programs.len());
        for (a, (n, l)) in &c.programs {
            crate::info!("  cs {a:#x}: {n} dispatches, {l}");
        }
    }
}
