//! No-game native compile race: unchanged SPIR-V, unchanged AMD executable bytes, live-memory
//! admission input. Real title programs are only compiled, never dispatched.
use super::*;
use std::path::PathBuf;
use std::time::Instant;

fn machine_code(pipeline: hal::Pipeline) -> Vec<Vec<u8>> {
    use ash::vk;
    let ep = super::vk::ctx()
        .exec_props
        .as_ref()
        .expect("pipeline executable properties");
    let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
    let execs = unsafe { ep.get_pipeline_executable_properties(&info) }.unwrap();
    let mut output = Vec::new();
    for i in 0..execs.len() {
        let ei = vk::PipelineExecutableInfoKHR::default()
            .pipeline(pipeline)
            .executable_index(i as u32);
        let mut forms =
            unsafe { ep.get_pipeline_executable_internal_representations(&ei) }.unwrap();
        let mut buffers: Vec<Vec<u8>> = forms.iter().map(|f| vec![0; f.data_size]).collect();
        for (form, bytes) in forms.iter_mut().zip(&mut buffers) {
            form.p_data = bytes.as_mut_ptr().cast();
        }
        let mut count = forms.len() as u32;
        assert_eq!(
            unsafe {
                (ep.fp().get_pipeline_executable_internal_representations_khr)(
                    ep.device(),
                    &ei,
                    &mut count,
                    forms.as_mut_ptr(),
                )
            },
            vk::Result::SUCCESS
        );
        for (form, bytes) in forms.iter().zip(buffers) {
            let name = unsafe { std::ffi::CStr::from_ptr(form.name.as_ptr()) }.to_string_lossy();
            let name = name.to_ascii_lowercase();
            // RADV exposes the machine representation as "Assembly" (retained card logs),
            // while other supported executable-property implementations call it ISA.
            if name == "assembly" || name.contains("isa") {
                output.push(bytes);
            }
        }
    }
    assert!(
        !output.is_empty(),
        "oracle must compare the driver's actual ISA"
    );
    output
}

#[test]
#[ignore = "Vulkan compile-only supplied corpus, sixteen threads; exclusive GPU/evo turn"]
fn live_memory_queue_preserves_machine_code_and_dispatch_output() {
    let input = PathBuf::from(std::env::var("ADMISSION_CORPUS").expect("provided .tr fixtures"));
    let mut paths: Vec<_> = std::fs::read_dir(&input)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "tr"))
        .collect();
    paths.sort();
    assert_eq!(paths.len(), 8, "the eight calibrated programs only");
    unsafe {
        std::env::set_var("DS_PIPELINE_STATS", "1");
        std::env::set_var("DS_PIPELINE_ISA", "all");
    }
    crate::mem::reserve_guest_range().unwrap();
    hal::init().unwrap();
    assert!(compile::BIG_MEASURED.load(std::sync::atomic::Ordering::Relaxed), "the oracle must use the calibrated driver family");
    exec::FORCE_NONCE.store(true, std::sync::atomic::Ordering::Relaxed);
    let outputs: Vec<_> = paths.iter().map(|p| trcache::oracle_output(p)).collect();
    for (path, out) in paths.iter().zip(&outputs) {
        let native = exec::module_code(&out.spirv);
        assert!(compile::by_memory(native.len(), true),
            "calibrated module {} must remain measured after backend declarations: {} -> {} words",
            path.display(), out.spirv.len(), native.len());
    }
    let sources = [
        26_284, 26_223, 26_325, 26_240, 26_218, 26_237, 26_258, 26_211,
    ]
    .repeat(2);
    let mut reference: Option<Vec<Vec<Vec<u8>>>> = None;
    let mut rows = Vec::new();
    for pair in 0..6 {
        for fast in if pair % 2 == 0 {
            [false, true]
        } else {
            [true, false]
        } {
            admission::test_mode(if fast { 2 } else { 1 });
            let compiled = parking_lot::Mutex::new((0..16).map(|_| None).collect::<Vec<_>>());
            let began = Instant::now();
            buildfirst::test_jobs(&sources, 11 << 30, 16, |job| {
                let out = &outputs[job % outputs.len()];
                let bindings: Vec<_> = exec::descriptor_bindings(out)
                    .map(|b| hal::BindingDesc {
                        binding: b.binding,
                        kind: relative_corpus_tests::kind(b.kind),
                        count: b.count,
                        stages: hal::ShaderStages::COMPUTE,
                    })
                    .collect();
                let built = hal::build_compute(&hal::ComputeBuild {
                    spirv: &out.spirv,
                    bindings: &bindings,
                    push_mode: false,
                    push_constants: &[hal::PushRange {
                        stages: hal::ShaderStages::COMPUTE,
                        offset: 0,
                        size: 40,
                    }],
                    cache_key: None,
                    program_hash: None,
                    temporary: None,
                })
                .unwrap();
                compiled.lock()[job] = Some(built);
            });
            let seconds = began.elapsed().as_secs_f64();
            let native_end_ns = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64;
            // Verification is outside the timed interval and holds no result mutex. Otherwise
            // a serialized ISA download would be mistaken for idle compiler workers.
            let result: Vec<_> = compiled.into_inner().into_iter().map(|built| {
                let built = built.unwrap();
                let code = machine_code(built.pipeline);
                hal::destroy_pipeline(built.pipeline);
                hal::destroy_pipeline_layout(built.layout);
                hal::destroy_bind_layout(built.set_layout);
                code
            }).collect();
            if let Some(reference) = &reference {
                assert_eq!(&result, reference, "ALL ISA bytes in every arm");
            } else {
                assert!(!fast);
                reference = Some(result);
            }
            let row = serde_json::json!({"pair":pair,"fast":fast,"seconds":seconds,"native_end_ns":native_end_ns,"programs":16,"available_input_gib":11,"same_isa":true});
            eprintln!("ADMISSION_RACE {row}");
            rows.push(row);
        }
    }
    // Also execute a synthetic canary through both admission paths and compare every byte.
    let case = rdna::conformance::relative_mixed_case(false, 250, 3, 2, 0);
    let expected: Vec<u8> = case.expect.iter().flat_map(|w| w.to_le_bytes()).collect();
    for mode in [1, 2] {
        admission::test_mode(mode);
        assert_eq!(relative_register_tests::execute(&case), expected);
    }
    admission::test_mode(0);
    std::fs::write(
        std::env::var("ADMISSION_RACE_OUT").expect("output receipt"),
        serde_json::to_vec_pretty(&rows).unwrap(),
    )
    .unwrap();
}

/// Compile exactly one supplied translation in a memory-limited child. No title code is run.
#[test]
#[ignore = "supplied native module; exclusive evo turn and external cgroup memory limit"]
fn supplied_native_module_peak() {
    let path = PathBuf::from(std::env::var("NATIVE_PEAK_INPUT").expect("supplied translation"));
    admission::test_mode(1); // external cgroup bounds this calibration, not the model being measured
    let out = trcache::oracle_output(&path);
    crate::mem::reserve_guest_range().unwrap();
    hal::init().unwrap();
    exec::FORCE_NONCE.store(true, std::sync::atomic::Ordering::Relaxed);
    let words = exec::module_code(&out.spirv).len();
    let bindings: Vec<_> = exec::descriptor_bindings(&out).map(|b| hal::BindingDesc {
        binding: b.binding, kind: relative_corpus_tests::kind(b.kind), count: b.count,
        stages: hal::ShaderStages::COMPUTE,
    }).collect();
    println!("NATIVE_PEAK_BEGIN input={} words={words}", path.display());
    let began = Instant::now();
    let pipeline = hal::build_compute(&hal::ComputeBuild {
        spirv: &out.spirv, bindings: &bindings, push_mode: false,
        push_constants: &[hal::PushRange { stages: hal::ShaderStages::COMPUTE, offset: 0, size: 40 }],
        cache_key: None, program_hash: None, temporary: None,
    }).unwrap();
    println!("NATIVE_PEAK_END words={words} seconds={:.6}", began.elapsed().as_secs_f64());
    hal::destroy_pipeline(pipeline.pipeline);
    hal::destroy_pipeline_layout(pipeline.layout);
    hal::destroy_bind_layout(pipeline.set_layout);
}
