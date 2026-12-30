//! Backend admission rules for the single-stage modules the runtime generates.
//! Compute has no graphics outputs. Such a module must not enter a driver compiler.

pub(super) fn compute(words: &[u32]) -> Result<(), String> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return Err("compute module has no SPIR-V header".into());
    }
    let mut at = 5;
    let mut entry = false;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 || count > words.len() - at {
            return Err(format!("compute module has a truncated instruction at word {at}"));
        }
        let op = words[at] & 0xffff;
        let args = &words[at+1..at+count];
        if op == 15 { // OpEntryPoint
            if args.len() < 3 || args[0] != 5 { // GLCompute
                return Err("a graphics entry point was supplied as a compute module".into());
            }
            entry = true;
        }
        if op == 59 && args.get(2) == Some(&3) { // OpVariable, Output
            return Err(format!("graphics output %{} in a compute module; wrong shader stage", args[1]));
        }
        at += count;
    }
    if !entry { return Err("compute module has no compute entry point".into()); }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rspirv::{binary::Assemble, dr::Builder, spirv::*};

    fn output_module(model: ExecutionModel) -> Vec<u32> {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
        let void=b.type_void(); let function=b.type_function(void,[]);
        let f=b.type_float(32, None); let vector=b.type_vector(f,4);
        let pointer=b.type_pointer(None,StorageClass::Output,vector);
        let output=b.variable(pointer,None,StorageClass::Output,None);
        b.decorate(output,Decoration::BuiltIn,[rspirv::dr::Operand::BuiltIn(BuiltIn::Position)]);
        let zero=b.constant_bit32(f,0);
        let value=b.constant_composite(vector,[zero;4]);
        let main=b.begin_function(void,None,FunctionControl::NONE,function).unwrap();
        b.begin_block(None).unwrap(); b.store(output,value,None,[]).unwrap();
        b.ret().unwrap(); b.end_function().unwrap();
        b.entry_point(model,main,"main",[output]);
        if model==ExecutionModel::GLCompute {b.execution_mode(main,ExecutionMode::LocalSize,[64,1,1]);}
        b.module().assemble()
    }
    #[test]
    fn rejects_vector_graphics_exports_before_compute_driver_admission() {
        let words=output_module(ExecutionModel::GLCompute);
        assert!(compute(&words).unwrap_err().contains("graphics output"));
        let build=super::super::ComputeBuild{spirv:&words,bindings:&[],push_mode:false,push_constants:&[],cache_key:None,program_hash:None,temporary:None};
        assert!(super::super::build_compute(&build).err().unwrap().contains("graphics output"),"must reject before asking for a Vulkan context");
        assert!(compute(&output_module(ExecutionModel::Vertex)).is_err());
    }
    #[test]
    fn accepts_real_compute_storage_writes_and_rejects_broken_framing() {
        assert!(compute(&rdna::kernels::timestamp_store_many()).is_ok());
        assert!(compute(&[]).is_err());
        let mut words=vec![0x0723_0203,0x0001_0300,0,1,0];words.push(0);
        assert!(compute(&words).is_err());
    }
    #[test]
    #[ignore="provided program; translate four switch combinations without a device or driver"]
    fn exports_remain_with_both_new_optimizations_disabled() {
        unsafe{std::env::set_var("DS_LANE_SPILLS","0");}
        let bytes=std::fs::read(std::env::var_os("PRISM_COMPUTE_CODE_WITNESS").unwrap()).unwrap();
        let code=bytes.chunks_exact(4).map(|w|u32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<_>>();
        let hash=crate::gpu::shaders::hash_words(&code);assert_eq!(hash,0xdffff8842b69499f);
        let insts=rdna::decode_program(&code).unwrap();let plan=rdna::analysis::analyze(&insts,14,0);
        let base=crate::gpu::shaders::guess_compute_spec(0,&insts,&plan,hash,0x9c,[64,1,1],Some(false));
        use rdna::translate::tr_set as bit;
        for mixed in [false,true]{for waves in [false,true]{
            let mut spec=base.clone();spec.tr_set=bit::GIVEN|bit::TABLE_DIM_KEYS
                |if mixed{bit::RELATIVE_MIXED}else{bit::RELATIVE_ARRAYS}
                |if waves{bit::NATIVE_WAVES|bit::NATIVE_MASKS}else{bit::NO_WHOLE_WAVES};
            let out=rdna::translate::translate(&insts,&plan,&spec).unwrap();
            assert!(compute(&out.spirv).unwrap_err().contains("graphics output"));
            eprintln!("EXPORT_STAGE_MATRIX mixed={mixed} native_waves_masks_and_whole_waves={waves} words={} output_in_compute=true",out.spirv.len());
        }}
    }
    #[test]
    #[ignore="provided crash module, parser only; no device or driver"]
    fn rejects_the_provided_compute_output_module_without_a_device() {
        let path=std::env::var_os("PRISM_COMPUTE_ADMISSION_WITNESS").unwrap();
        let bytes=std::fs::read(path).unwrap();
        let words=bytes.chunks_exact(4).map(|w|u32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<_>>();
        assert!(compute(&words).unwrap_err().contains("graphics output"));
    }
}
