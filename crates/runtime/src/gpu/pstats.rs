//! Driver statistics of compiled pipelines (`DS_PIPELINE_STATS=1`).
//!
//! With VK_KHR_pipeline_executable_properties enabled, pipelines are created
//! with CAPTURE_STATISTICS and each new one logs what the driver reports per
//! executable (register use, spills, instruction counts; names and meaning
//! are the driver's), labelled with the guest shader addresses. The flag
//! changes the pipeline cache key, so such runs compile their pipelines anew.
//!
//! `DS_PIPELINE_ISA=8085b9900,...` (with it): the driver's own forms of the programs whose label
//! holds one of these addresses, their machine code last, go to `isa-<label>-<n>.txt` in the run
//! directory; `all` writes every program's.

use super::vk::ctx;
use ash::vk;
use std::{ffi::CStr, sync::OnceLock};

/// Whether statistics are captured (extension enabled at device creation).
pub fn enabled() -> bool {
    ctx().exec_props.is_some()
}

/// `DS_PIPELINE_ISA`'s addresses.
fn isa_of() -> &'static [String] {
    static OF: OnceLock<Vec<String>> = OnceLock::new();
    OF.get_or_init(|| std::env::var("DS_PIPELINE_ISA").map(|v| v.split(',').filter(|x| !x.is_empty()).map(str::to_owned).collect()).unwrap_or_default())
}

/// Creation flags for captured statistics.
pub fn flags() -> vk::PipelineCreateFlags {
    if enabled() {
        let isa = if isa_of().is_empty() { vk::PipelineCreateFlags::empty() } else { vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR };
        vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR | isa
    } else {
        vk::PipelineCreateFlags::empty()
    }
}

/// Logs the statistics of each executable of `pipeline`.
pub fn report(pipeline: vk::Pipeline, label: &str) {
    let Some(ep) = ctx().exec_props.as_ref() else { return };
    let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
    let execs = match unsafe { ep.get_pipeline_executable_properties(&info) } {
        Ok(v) => v,
        Err(e) => {
            crate::warn!("pipeline stats {label}: {e}");
            return;
        }
    };
    for (i, x) in execs.iter().enumerate() {
        let name = unsafe { CStr::from_ptr(x.name.as_ptr()) }.to_string_lossy().into_owned();
        let ei = vk::PipelineExecutableInfoKHR::default().pipeline(pipeline).executable_index(i as u32);
        let stats = unsafe { ep.get_pipeline_executable_statistics(&ei) }.unwrap_or_default();
        let list: Vec<String> = stats
            .iter()
            .map(|s| {
                let n = unsafe { CStr::from_ptr(s.name.as_ptr()) }.to_string_lossy();
                let v = unsafe {
                    match s.format {
                        vk::PipelineExecutableStatisticFormatKHR::BOOL32 => (s.value.b32 != 0).to_string(),
                        vk::PipelineExecutableStatisticFormatKHR::INT64 => s.value.i64.to_string(),
                        vk::PipelineExecutableStatisticFormatKHR::UINT64 => s.value.u64.to_string(),
                        _ => format!("{:.3}", s.value.f64),
                    }
                };
                format!("{n}={v}")
            })
            .collect();
        crate::info!("pipeline stats {label} [{name}, subgroup {}]: {}", x.subgroup_size, list.join(", "));
        if isa_of().iter().any(|a| a == "all" || label.contains(a.as_str())) {
            write_forms(ep, &ei, label, i);
        }
    }
}

/// Writes the driver's textual forms of one executable (`DS_PIPELINE_ISA`).
fn write_forms(ep: &ash::khr::pipeline_executable_properties::Device, ei: &vk::PipelineExecutableInfoKHR, label: &str, n: usize) {
    // SAFETY: asked for the sizes first, then given buffers of those sizes that live over the call.
    let forms = unsafe {
        let Ok(mut forms) = ep.get_pipeline_executable_internal_representations(ei) else { return };
        let mut bufs: Vec<Vec<u8>> = forms.iter().map(|f| vec![0; f.data_size]).collect();
        for (f, b) in forms.iter_mut().zip(&mut bufs) {
            f.p_data = b.as_mut_ptr().cast();
        }
        let mut count = forms.len() as u32;
        if (ep.fp().get_pipeline_executable_internal_representations_khr)(ep.device(), ei, &mut count, forms.as_mut_ptr()) != vk::Result::SUCCESS {
            return;
        }
        forms.iter().zip(bufs).map(|(f, b)| (CStr::from_ptr(f.name.as_ptr()).to_string_lossy().into_owned(), b)).collect::<Vec<_>>()
    };
    let mut out = String::new();
    for (name, text) in forms {
        out += &format!("==== {name}\n{}\n", String::from_utf8_lossy(&text).trim_end_matches('\0'));
    }
    let Some(dir) = crate::run_dir() else { return };
    let file = format!("isa-{}-{n}.txt", label.replace(' ', "-"));
    if let Err(e) = std::fs::write(dir.join(&file), out) {
        crate::warn!("{file}: {e}");
    }
}
