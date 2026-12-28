use super::*;
use rspirv::{dr::{Builder, Operand}, spirv::{self, *}};

// A small actual image-fetch program using the renderer's shared directory and image set.
// Its push constants are [hash start, key low, key high, stage generation]. Two independent
// pipelines use the same set. The shader deliberately retains old-generation lookup support.
fn sample_program() -> Vec<u32> {
    use rspirv::binary::Assemble;
    let mut b = Builder::new();
    b.set_version(1, 5);
    b.capability(Capability::Shader);
    b.capability(Capability::ShaderNonUniform);
    b.capability(Capability::SampledImageArrayNonUniformIndexing);
    b.extension("SPV_EXT_descriptor_indexing");
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void(); let u = b.type_int(32, 0); let si = b.type_int(32, 1); let f = b.type_float(32, None); let bt = b.type_bool();
    let f4 = b.type_vector(f, 4); let i2 = b.type_vector(si, 2);
    let z = b.constant_bit32(u, 0); let iz = b.constant_bit32(si, 0); let eight = b.constant_bit32(u, 8);
    let c = |b: &mut Builder, x| b.constant_bit32(u, x);
    let storage_u = b.type_pointer(None, StorageClass::StorageBuffer, u);
    let arr = b.type_runtime_array(u); b.decorate(arr, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
    let ds = b.type_struct([arr]); b.decorate(ds, Decoration::Block, []); b.member_decorate(ds, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    let dp = b.type_pointer(None, StorageClass::StorageBuffer, ds);
    let dir = b.variable(dp, None, StorageClass::StorageBuffer, None); b.decorate(dir, Decoration::DescriptorSet, [Operand::LiteralBit32(RUNTIME_SET)]); b.decorate(dir, Decoration::Binding, [Operand::LiteralBit32(0)]);
    let image = b.type_image(f, Dim::Dim2D, 0, 0, 0, 1, ImageFormat::Unknown, None);
    let len = c(&mut b, RUNTIME_HEAP_LEN); let ia = b.type_array(image, len); let ip = b.type_pointer(None, StorageClass::UniformConstant, ia);
    let heap = b.variable(ip, None, StorageClass::UniformConstant, None); b.decorate(heap, Decoration::DescriptorSet, [Operand::LiteralBit32(RUNTIME_SET)]); b.decorate(heap, Decoration::Binding, [Operand::LiteralBit32(1)]);
    let os = b.type_struct([f4]); b.decorate(os, Decoration::Block, []); b.member_decorate(os, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    let op = b.type_pointer(None, StorageClass::StorageBuffer, os); let out = b.variable(op, None, StorageClass::StorageBuffer, None);
    b.decorate(out, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]); b.decorate(out, Decoration::Binding, [Operand::LiteralBit32(0)]);
    let ps = b.type_struct([u,u,u,u]); b.decorate(ps, Decoration::Block, []);
    for i in 0..4 { b.member_decorate(ps, i, Decoration::Offset, [Operand::LiteralBit32(4*i)]); }
    let pp = b.type_pointer(None, StorageClass::PushConstant, ps); let push = b.variable(pp, None, StorageClass::PushConstant, None);
    let pu = b.type_pointer(None, StorageClass::PushConstant, u);
    let ft = b.type_function(void, []); let main = b.begin_function(void, None, FunctionControl::NONE, ft).unwrap(); b.begin_block(None).unwrap();
    let mut words = Vec::new();
    for i in 0..4 { let k=c(&mut b,i); let p=b.access_chain(pu,None,push,[k]).unwrap(); words.push(b.load(u,None,p,None,[]).unwrap()); }
    let load = |b: &mut Builder, at| { let p=b.access_chain(storage_u,None,dir,[z,at]).unwrap(); b.load(u,None,p,None,[]).unwrap() };
    let (mut slot, mut latest) = (z,z);
    for i in 0..RUNTIME_DIR_PROBES {
        let ki=c(&mut b,i); let at=b.i_add(u,None,words[0],ki).unwrap(); let mask=c(&mut b,RUNTIME_DIR_ENTRIES-1); let at=b.bitwise_and(u,None,at,mask).unwrap();
        let prefix_mask=c(&mut b,!(RUNTIME_DIR_ENTRIES-1)); let prefix=b.bitwise_and(u,None,words[0],prefix_mask).unwrap(); let at=b.i_add(u,None,at,prefix).unwrap();
        let four=c(&mut b,4); let at=b.i_mul(u,None,at,four).unwrap();
        let mut v=Vec::new();
        for j in 0..4 { let k=c(&mut b,j); let p=b.i_add(u,None,at,k).unwrap(); v.push(load(&mut b,p)); }
        let a=b.i_equal(bt,None,v[0],words[1]).unwrap(); let d=b.i_equal(bt,None,v[1],words[2]).unwrap(); let hit=b.logical_and(bt,None,a,d).unwrap();
        let mask=c(&mut b,255); let cl=b.bitwise_and(u,None,v[3],mask).unwrap(); let same=b.i_equal(bt,None,cl,z).unwrap(); let hit=b.logical_and(bt,None,hit,same).unwrap();
        let generation=b.shift_right_logical(u,None,v[3],eight).unwrap(); let before=b.u_less_than_equal(bt,None,generation,words[3]).unwrap(); let hit=b.logical_and(bt,None,hit,before).unwrap();
        let newer=b.u_greater_than_equal(bt,None,generation,latest).unwrap(); let hit=b.logical_and(bt,None,hit,newer).unwrap();
        slot=b.select(u,None,hit,v[2],slot).unwrap(); latest=b.select(u,None,hit,generation,latest).unwrap();
    }
    b.decorate(slot, Decoration::NonUniform, []);
    let pi=b.type_pointer(None,StorageClass::UniformConstant,image); let p=b.access_chain(pi,None,heap,[slot]).unwrap(); b.decorate(p, Decoration::NonUniform, []);
    let sampled=b.load(image,None,p,None,[]).unwrap(); b.decorate(sampled, Decoration::NonUniform, []);
    let coord=b.constant_composite(i2,[iz,iz]); let rgba=b.image_fetch(f4,None,sampled,coord,Some(ImageOperands::LOD),[Operand::IdRef(z)]).unwrap();
    let po=b.type_pointer(None,StorageClass::StorageBuffer,f4); let p=b.access_chain(po,None,out,[z]).unwrap(); b.store(p,rgba,None,[]).unwrap();
    b.ret().unwrap(); b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute,main,"main",[dir,heap,out,push]); b.execution_mode(main,ExecutionMode::LocalSize,[1,1,1]);
    b.module().assemble()
}

// Both algorithms execute on the card for every possible FORMAT, including reserved
// numbers. The mask side calls exactly the emitter used by production MIMG translation.
fn numeric_program() -> Vec<u32> {
    use rspirv::binary::Assemble;
    let mut b=Builder::new(); b.set_version(1,5); b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical,MemoryModel::GLSL450);
    let void=b.type_void(); let u=b.type_int(32,0); let bt=b.type_bool(); let u3=b.type_vector(u,3);
    let input=b.type_pointer(None,StorageClass::Input,u3); let gid=b.variable(input,None,StorageClass::Input,None);
    b.decorate(gid,Decoration::BuiltIn,[Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let arr=b.type_runtime_array(u); b.decorate(arr,Decoration::ArrayStride,[Operand::LiteralBit32(4)]);
    let os=b.type_struct([arr]); b.decorate(os,Decoration::Block,[]); b.member_decorate(os,0,Decoration::Offset,[Operand::LiteralBit32(0)]);
    let op=b.type_pointer(None,StorageClass::StorageBuffer,os); let out=b.variable(op,None,StorageClass::StorageBuffer,None);
    b.decorate(out,Decoration::DescriptorSet,[Operand::LiteralBit32(0)]); b.decorate(out,Decoration::Binding,[Operand::LiteralBit32(0)]);
    let masks=rdna::translate::resident_format_mask_vars(&mut b);
    let ft=b.type_function(void,[]); let main=b.begin_function(void,None,FunctionControl::NONE,ft).unwrap(); b.begin_block(None).unwrap();
    let ids=b.load(u3,None,gid,None,[]).unwrap(); let fmt=b.composite_extract(u,None,ids,[0]).unwrap();
    let fast=rdna::translate::resident_format_conditions(&mut b,masks,fmt).unwrap();
    let mut reference=Vec::new();
    for num in [rdna::format::Num::Uint,rdna::format::Num::Sint] {
        let mut cond=b.constant_false(bt);
        for k in 0..512u16 {
            if rdna::format::gfx10(k).is_some_and(|f| f.num==num) {
                let k=b.constant_bit32(u,k as u32); let eq=b.i_equal(bt,None,fmt,k).unwrap(); cond=b.logical_or(bt,None,cond,eq).unwrap();
            }
        }
        reference.push(cond);
    }
    let zero=b.constant_bit32(u,0); let one=b.constant_bit32(u,1); let two=b.constant_bit32(u,2);
    let at=b.i_mul(u,None,fmt,two).unwrap(); let ptr=b.type_pointer(None,StorageClass::StorageBuffer,u);
    for (i,conditions) in [fast,[reference[0],reference[1]]].into_iter().enumerate() {
        let signed=b.select(u,None,conditions[1],two,zero).unwrap(); let class=b.select(u,None,conditions[0],one,signed).unwrap();
        let i=b.constant_bit32(u,i as u32); let index=b.i_add(u,None,at,i).unwrap(); let p=b.access_chain(ptr,None,out,[zero,index]).unwrap(); b.store(p,class,None,[]).unwrap();
    }
    b.ret().unwrap(); b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute,main,"main",[gid,out,masks[0],masks[1]]); b.execution_mode(main,ExecutionMode::LocalSize,[64,1,1]); b.module().assemble()
}

fn check_numeric_masks() {
    use ash::vk;
    let spirv=numeric_program();
    let (buffer,mem,ptr)=hal::host_buffer(512*8,hal::BufUsage::STORAGE).unwrap();
    unsafe {
        std::ptr::write_bytes(ptr,0xff,512*8);
        let dev=&super::super::super::vk::ctx().device;
        let binding=[vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let own=dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),None).unwrap();
        let layout=dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[own]),None).unwrap();
        let module=dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spirv),None).unwrap();
        let stage=vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let pipeline=dev.create_compute_pipelines(vk::PipelineCache::null(),&[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],None).unwrap()[0];
        let sizes=[vk::DescriptorPoolSize{ty:vk::DescriptorType::STORAGE_BUFFER,descriptor_count:1}];
        let pool=dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes),None).unwrap();
        let set=dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[own])).unwrap()[0];
        let info=[vk::DescriptorBufferInfo{buffer,offset:0,range:512*8}];
        dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&info)],&[]);
        super::super::super::images::with(|im|im.one_shot(|cmd| {
            dev.cmd_bind_pipeline(cmd,vk::PipelineBindPoint::COMPUTE,pipeline); dev.cmd_bind_descriptor_sets(cmd,vk::PipelineBindPoint::COMPUTE,layout,0,&[set],&[]); dev.cmd_dispatch(cmd,8,1,1);
            let mb=hal::MemoryBarrier::new(hal::Access::SHADER_WRITE,hal::Access::HOST_READ); hal::Cmd::raw(cmd).barrier(hal::Stages::COMPUTE,hal::Stages::HOST,&[mb],&[]);
        }));
        let mut fast=Vec::new(); let mut reference=Vec::new(); let mut expected=Vec::new();
        for fmt in 0..512u16 {
            fast.extend_from_slice(&std::ptr::read_volatile((ptr as *const u32).add(2*fmt as usize)).to_le_bytes());
            reference.extend_from_slice(&std::ptr::read_volatile((ptr as *const u32).add(2*fmt as usize+1)).to_le_bytes());
            let class:u32=match rdna::format::gfx10(fmt).map(|f|f.num) { Some(rdna::format::Num::Uint)=>1, Some(rdna::format::Num::Sint)=>2, _=>0 };
            expected.extend_from_slice(&class.to_le_bytes());
        }
        assert_eq!(fast,reference,"all 512 GPU mask results must match the unchanged comparison chain byte for byte");
        assert_eq!(fast,expected,"all 512 GPU classes must match the format catalogue");
        eprintln!("format mask oracle: 512/512 classes byte-identical (2048 output bytes per path)");
        dev.destroy_pipeline(pipeline,None); dev.destroy_shader_module(module,None); dev.destroy_pipeline_layout(layout,None); dev.destroy_descriptor_pool(pool,None); dev.destroy_descriptor_set_layout(own,None);
        hal::free_buffer(buffer,mem);
    }
}

// Exercise the production translator as well as the independent directory probe above.
// Set 2 deliberately binds generation zero: this must use the stage's resource-info word.
fn translated_fetch(texture: &[u32; 8], publication: Publication) -> [f32; 4] { translated_read(texture, publication, false) }
fn translated_sample(texture: &[u32; 8], publication: Publication) -> [f32; 4] { translated_read(texture, publication, true) }
fn translated_read(texture: &[u32; 8], publication: Publication, sampled: bool) -> [f32; 4] {
    let reference = {
        let state = STATE.lock();
        let s = state.as_ref().unwrap();
        (s.publication == Some(publication)).then(|| s.entries[&native_key(*texture).unwrap()].view)
    };
    let unchanged = reference.map(|view| translated_fetch_path(texture, publication, Some(view), sampled));
    let resident = translated_fetch_path(texture, publication, None, sampled);
    if let Some(unchanged) = unchanged {
        assert_eq!(resident.map(f32::to_bits), unchanged.map(f32::to_bits), "same shader: resident and unchanged image-table paths must produce identical output bytes");
    }
    resident
}

fn translated_fetch_path(texture: &[u32; 8], publication: Publication, reference: Option<hal::ImageView>, sampled: bool) -> [f32; 4] {
    translated_fetch_dimension(texture, publication, reference, sampled, ImageDim::D2)
}

fn translated_fetch_dimension(texture: &[u32; 8], publication: Publication, reference: Option<hal::ImageView>, sampled: bool, dim: ImageDim) -> [f32; 4] {
    translated_fetch_config(texture, publication, reference, sampled, dim, dim, None, false).0
}

#[allow(clippy::too_many_arguments)]
struct DescriptorChoices<'a> {
    raw: &'a [[u32; 8]; 2],
    views: &'a [hal::ImageView; 3],
    selected: bool,
    mismatch: Option<usize>,
}

fn translated_fetch_config(texture: &[u32; 8], publication: Publication, reference: Option<hal::ImageView>, sampled: bool, dim: ImageDim, instruction_dim: ImageDim, query_mip: Option<u32>, keyed: bool) -> ([f32; 4], Vec<u32>) {
    translated_fetch_config_choices(texture, publication, reference, sampled, dim, instruction_dim, query_mip, keyed, None)
}

fn translated_fetch_config_choices(texture: &[u32; 8], publication: Publication, reference: Option<hal::ImageView>, sampled: bool, dim: ImageDim, instruction_dim: ImageDim, query_mip: Option<u32>, keyed: bool, choices: Option<DescriptorChoices<'_>>) -> ([f32; 4], Vec<u32>) {
    use ash::vk;
    use rdna::{analysis::{Prov, ResKind}, translate::{self as tr, BindingKind, ResSpec}};
    let store = rdna::tables::MUBUF.iter().find(|(_, n)| n.split('/').next() == Some("buffer_store_dwordx4")).unwrap().0 as u32;
    let image_op = if query_mip.is_some() { 0xe } else if sampled { rdna::tables::MIMG.iter().find(|(_, n)| n.split('/').next() == Some("image_sample_lz")).unwrap().0 as u32 } else { 0 };
    let original = vec![
        0x7e100300, 0x7e4c0280 | query_mip.unwrap_or(0), 0x7e4e0280, 0x7e500280, 0x7e180508, 0x8f0c850c, 0xf42c0502, 0x18000000,
        0x7e3c0280, 0x7e3e0280, 0x7e400280, 0x7e420280,
        (0x3c<<26) | (image_op<<18) | (0xf<<8) | ((match instruction_dim { ImageDim::D1 => 0, ImageDim::D2Array => 5, _ => 1 })<<3), 0x00051e26 | if sampled { 2<<21 } else { 0 },
        (0x38<<26) | (store<<18) | (1<<13), (30<<8) | (0x80<<24), 0xbf810000,
    ];
    let words = if choices.is_some() {
        let op = |table: &[(u16, &str)], name| table.iter().find(|(_, n)| n.split('/').next() == Some(name)).unwrap().0 as u32;
        let scalar = |name, d: u32, a: u32| 0xbe80_0000 | d << 16 | op(rdna::tables::SOP1, name) << 8 | a;
        let vector = |name, d: u32, a: u32| 0x7e00_0000 | d << 17 | op(rdna::tables::VOP1, name) << 9 | a;
        let mut w = vec![scalar("s_mov_b64", 106, 8), scalar("s_and_saveexec_b64", 12, 106)];
        w.extend([0xf42c_0502, 0xfa00_0000]);
        for k in 0..8 { w.push(vector("v_mov_b32", 17 + k, 20 + k)); }
        w.push(scalar("s_and_saveexec_b64", 14, 10));
        w.extend([0xf42c_0502, 0xfa00_0040]);
        for k in 0..8 { w.push(vector("v_mov_b32", 17 + k, 20 + k)); }
        w.push(scalar("s_mov_b64", 126, 14));
        for k in 0..8 { w.push(vector("v_readfirstlane_b32", 20 + k, 256 + 17 + k)); }
        w.extend([0x7e100300, 0x7e4c0280, 0x7e4e0280, 0x7e500280]);
        w.extend([0xf000_0f08, 0x0005_1e26]); // image_load v30..33, v38..39, s20..27
        w.extend([(0x38<<26) | (store<<18) | (1<<13), (30<<8) | (0x80<<24), 0xbf810000]);
        w
    } else { original };
    let code = rdna::decode_program(&words).unwrap();
    let plan = rdna::analysis::analyze(&code, 12, 0);
    if choices.is_some() { assert_eq!(plan.table_choices.values().collect::<Vec<_>>(), [&vec![0, 64]]); }
    assert!(plan.errors.is_empty(), "{:?}", plan.errors);
    let mut spec = tr::Spec::from_words("s1 c 12 0 0 0 614c01e1 64,1,1 152 0 - - - - 1 0 0 - 0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0 - b0.0,b20.4,b20.4").unwrap();
    spec.user_sgprs=12; spec.wave64=false; spec.cs_local_size=[1,1,1]; spec.addresses=false; spec.gpu_res=0; spec.gpu_loads=0; spec.sgpr_ubo=0; spec.write_marks=false;
    spec.resources=plan.resources.iter().map(|r|match r.kind {
        ResKind::ImageTable if reference.is_none() => ResSpec::ResidentImage { dim, class: NumClass::Float },
        ResKind::ImageTable => ResSpec::Image { dim, class: if instruction_dim == ImageDim::D1 { NumClass::Float } else { class_shape(native_key(*texture).unwrap().1).1 }, depth: false, order: 0 },
        ResKind::Buffer => ResSpec::Buffer { format: 0, dst_sel: 0 },
        ResKind::Sampler => ResSpec::Sampler,
        _ => panic!("unexpected fetch resource {:?}",r.kind),
    }).collect();
    if keyed { spec.tr_set |= tr::tr_set::TABLE_DIM_KEYS; }
    let shader=tr::translate(&code,&plan,&spec).unwrap();
    let mut data=vec![0u32; tr::sgpr_data_dwords(&plan) as usize];
    data[..12].copy_from_slice(&[0,16<<16,1,0xfac,0,0,32,0xfac,0,0,0,0]);
    if let Some(c) = &choices {
        data[6] = 96; // both constant descriptor loads fit the byte-addressed V#
        data[8..12].copy_from_slice(&[1, 0, u32::from(c.selected), 0]);
        for (load, at) in plan.loads.iter().zip(tr::load_offsets(&plan)) {
            assert_eq!(load.dwords, 8);
            let candidate = match load.offset { 0 => 0, 64 => 1, other => panic!("unexpected descriptor load {other}") };
            data[at as usize..at as usize + 8].copy_from_slice(&c.raw[candidate]);
        }
        let r = plan.resources.iter().position(|r| r.kind == ResKind::ImageTable).unwrap();
        let at = tr::pick_info_offset(&plan, r).unwrap() as usize;
        for k in 0..2 { data[at + 8*k..at + 8*k + 8].copy_from_slice(&c.raw[k]); }
        if let Some(word) = c.mismatch { data[at + 8 + word] ^= 1; }
    }
    let table_size = if choices.is_some() { 96 } else { 32 };
    let ri=tr::res_info_offset(&plan) as usize;
    let is_output=|i:usize| matches!(plan.resources[i].dwords.first(),Some(Prov::User(0)));
    for (i,r) in plan.resources.iter().enumerate() {
        let at=ri+i*tr::RES_INFO_DWORDS as usize;
        if r.kind==ResKind::ImageTable { data[at+1]=publication.generation; data[at+2]=publication.directory_offset; }
        else { data[at+1]=if is_output(i){16}else{0}; data[at+2]=if is_output(i){16}else{table_size}; data[at+3]=u32::MAX; }
    }
    let (out,om,op)=hal::host_buffer(16,hal::BufUsage::STORAGE).unwrap();
    let (table,tm,tp)=hal::host_buffer(table_size as u64,hal::BufUsage::STORAGE).unwrap();
    let (sgpr,sm,sp)=hal::host_buffer(4*data.len() as u64,hal::BufUsage::STORAGE).unwrap();
    let sampler=super::super::super::images::with(|im|im.sampler([0;4],false)).unwrap();
    unsafe {
        std::ptr::write_bytes(op,0,16); std::ptr::copy_nonoverlapping(texture.as_ptr(),tp as *mut u32,8); std::ptr::copy_nonoverlapping(data.as_ptr(),sp as *mut u32,data.len());
        if let Some(c) = &choices {
            std::ptr::write_bytes(tp, 0, table_size as usize);
            std::ptr::copy_nonoverlapping(c.raw[0].as_ptr(), tp as *mut u32, 8);
            std::ptr::copy_nonoverlapping(c.raw[1].as_ptr(), (tp as *mut u32).add(16), 8);
        }
        let dev=&super::super::super::vk::ctx().device;
        let bindings:Vec<_>=shader.bindings.iter().map(|b| {
            assert!(matches!(b.kind,BindingKind::SgprData|BindingKind::Buffer(_)|BindingKind::ImageArray(_)|BindingKind::Sampler(_)),"{:?}",b.kind);
            let ty=match b.kind { BindingKind::ImageArray(_)=>vk::DescriptorType::SAMPLED_IMAGE, BindingKind::Sampler(_)=>vk::DescriptorType::SAMPLER, _=>vk::DescriptorType::STORAGE_BUFFER };
            vk::DescriptorSetLayoutBinding::default().binding(b.binding).descriptor_type(ty).descriptor_count(b.count).stage_flags(vk::ShaderStageFlags::COMPUTE)
        }).collect();
        let own=dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),None).unwrap();
        let heap=super::super::layout().unwrap(); let layouts=[own,heap[0],heap[1]];
        let layout=dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),None).unwrap(); super::super::note_layout(layout);
        let module=dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&shader.spirv),None).unwrap();
        let stage=vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let pipeline=dev.create_compute_pipelines(vk::PipelineCache::null(),&[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],None).unwrap()[0];
        let sizes=[vk::DescriptorPoolSize{ty:vk::DescriptorType::STORAGE_BUFFER,descriptor_count:shader.bindings.len() as u32}, vk::DescriptorPoolSize{ty:vk::DescriptorType::SAMPLED_IMAGE,descriptor_count:tr::IMAGE_TABLE_LEN}, vk::DescriptorPoolSize{ty:vk::DescriptorType::SAMPLER,descriptor_count:1}];
        let pool=dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes),None).unwrap();
        let set=dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[own])).unwrap()[0];
        for b in &shader.bindings {
            if matches!(b.kind,BindingKind::Sampler(_)) {
                let info=[vk::DescriptorImageInfo::default().sampler(sampler)];
                dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(b.binding).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&info)],&[]);
                continue;
            }
            if matches!(b.kind,BindingKind::ImageArray(_)) {
                let mut info=vec![hal::image_binding(reference.unwrap());b.count as usize];
                if let Some(c) = &choices {
                    info.fill(hal::image_binding(c.views[2]));
                    info[0] = hal::image_binding(c.views[0]);
                    info[1] = hal::image_binding(c.views[1]);
                }
                dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(b.binding).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&info)],&[]);
                continue;
            }
            let (buffer,range)=match b.kind {
                BindingKind::SgprData=>(sgpr,4*data.len() as u64),
                BindingKind::Buffer(i) if is_output(i)=>(out,16),
                BindingKind::Buffer(_)=>(table,table_size as u64),
                _=>unreachable!(),
            };
            let info=[vk::DescriptorBufferInfo{buffer,offset:0,range}];
            dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(b.binding).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&info)],&[]);
        }
        super::super::super::images::with(|im|im.one_shot(|cmd| {
            dev.cmd_bind_pipeline(cmd,vk::PipelineBindPoint::COMPUTE,pipeline);
            dev.cmd_bind_descriptor_sets(cmd,vk::PipelineBindPoint::COMPUTE,layout,0,&[set],&[]);
            super::super::bind(cmd,hal::BindPoint::Compute,layout,0);
            dev.cmd_dispatch(cmd,1,1,1);
            let mb=hal::MemoryBarrier::new(hal::Access::SHADER_WRITE,hal::Access::HOST_READ); hal::Cmd::raw(cmd).barrier(hal::Stages::COMPUTE,hal::Stages::HOST,&[mb],&[]);
        }));
        let result=std::array::from_fn(|i|std::ptr::read_volatile((op as *const f32).add(i)));
        dev.destroy_pipeline(pipeline,None); dev.destroy_shader_module(module,None); super::super::forget_layout(layout); dev.destroy_pipeline_layout(layout,None); dev.destroy_descriptor_pool(pool,None); dev.destroy_descriptor_set_layout(own,None);
        hal::free_buffer(out,om); hal::free_buffer(table,tm); hal::free_buffer(sgpr,sm);
        (result, shader.spirv)
    }
}

#[test]
#[ignore = "requires a Vulkan GPU; run under the GPU lock"]
fn resident_images_are_present_on_first_use_and_keep_older_recordings_alive() {
    use ash::vk;
    crate::hle::kernel::time::init();
    super::super::super::vk::init().unwrap();
    assert!(resident_on(), "run with DS_RESIDENT_TABLES=1");
    check_numeric_masks();
    let layouts = super::super::layout().unwrap();
    crate::mem::reserve_guest_range().unwrap();
    #[cfg(unix)] crate::platform::signals::ensure_installed().unwrap();
    let base=crate::mem::MMAP_BASE+0x9e00_0000;
    crate::mem::MEM.lock().map(base,0x10000,crate::mem::VmaKind::Flexible,crate::mem::PROT_CPU_READ|crate::mem::PROT_CPU_WRITE|crate::mem::PROT_GPU_READ|crate::mem::PROT_GPU_WRITE,0,0,"resident image test").unwrap();
    let t = |a:u64| [(a>>8) as u32, ((a>>40) as u32) | 56<<20, 0, 9<<28 | 0xfac, 0, 0, 0, 0];
    let (red,green)=(t(base+0x4000),t(base+0x8000));
    let late=t(base+0x20000);
    let mut native_array=t(base+0xf000); native_array[3]=(native_array[3]&0x0fff_ffff)|(13<<28);
    let mut compressed=t(base+0xf800); compressed[1]=(compressed[1]&!(0x1ff<<20))|(181<<20);
    let mut integers=t(base+0xc000); integers[1]=(integers[1] & !(0x1ff<<20)) | 60<<20;
    let mut signed=t(base+0xe000); signed[1]=(signed[1] & !(0x1ff<<20)) | 61<<20;
    let write = |a:u64,w:&[u32]| { for (i,v) in w.iter().enumerate() { unsafe { std::ptr::write_volatile(::platform::guestspace::host(a+4*i as u64) as *mut u32,*v); } } };
    write(base+0x4000,&[0xff0000ff]); write(base+0x8000,&[0xff00ff00]); write(base,&red); write(base+48,&green); write(base+96,&integers); write(base+0xc000,&[0x04030201]); write(base+144,&late); write(base+192,&signed); write(base+0xe000,&[0xfcfdfeff]);
    write(base+240,&native_array); write(base+0xf000,&[0xff0000ff]);
    // BC7 mode 6: both endpoints are opaque white, all indices choose that colour.
    write(base+288,&compressed); write(base+0xf800,&[0xffffffc0,0xffffffff,0xffffffff,0xffffffff]);
    // Four tiled BC7 descriptor shapes, with independent generated solid blocks.
    // Preserve dimensions, level range, swizzle and resource flags; addresses are local.
    let mut bc7_cases=Vec::new();
    for (i,(side,last,color)) in [
        (256u32,4u32,[255u8,255,255,255]),
        (512,4,[1,255,255,255]),
        (256,4,[255,1,1,255]),
        (1024,5,[1,1,255,255]),
    ].into_iter().enumerate() {
        let addr=base+0x100_0000+(i as u64)*0x100_0000;
        let words=[(addr>>8) as u32,((addr>>40) as u32)|(181<<20)|(((side-1)&3)<<30),
            ((side-1)>>2)|((side-1)<<14),(9<<28)|(5<<20)|(last<<16)|0xfac,0,(7<<20)|(last<<4),0,0];
        let t=super::super::super::desc::Tsharp::decode(&words);
        assert_eq!((t.width,t.height,t.format,t.ty,t.depth,t.base_level,t.last_level,t.max_mip,t.sw_mode),(side,side,181,9,1,0,last,last,5));
        let size=super::super::super::images::guest_size(&t).unwrap();
        assert!(size>0 && size<=0x100_0000 && size%16==0);
        crate::mem::MEM.lock().map(addr,size.next_multiple_of(0x10000),crate::mem::VmaKind::Flexible,
            crate::mem::PROT_CPU_READ|crate::mem::PROT_CPU_WRITE|crate::mem::PROT_GPU_READ|crate::mem::PROT_GPU_WRITE,0,0,"array view compressed test").unwrap();
        let mut bits=1u128<<6; let mut shift=7;
        for c in color { for _ in 0..2 { bits|=((c>>1)as u128)<<shift; shift+=7; } }
        bits|=3u128<<63;
        let block=bits.to_le_bytes();
        for offset in (0..size).step_by(16) { unsafe { std::ptr::copy_nonoverlapping(block.as_ptr(),::platform::guestspace::host(addr+offset) as *mut u8,16); } }
        write(base+336+48*i as u64,&words);
        bc7_cases.push(words);
    }
    let table=Table::new(base,11,48).unwrap(); let tables=[(table,0)];
    let mut images=Vec::new();
    let g1=super::super::super::images::with(|im|prepare_resident(im,1,&tables,&mut images)).unwrap();
    assert_eq!(STATE.lock().as_ref().unwrap().entries.len(),10,"all places, before any shader use");
    let ctx=super::super::super::vk::ctx(); let dev=&ctx.device;
    let (buffer,mem,ptr)=hal::host_buffer(16,hal::BufUsage::STORAGE).unwrap();
    let spirv=sample_program();
    unsafe {
        let binding=[vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let own=dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),None).unwrap();
        let all=[own,layouts[0],layouts[1]]; let pushes=[vk::PushConstantRange{stage_flags:vk::ShaderStageFlags::COMPUTE,offset:0,size:16}];
        let layout=dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&all).push_constant_ranges(&pushes),None).unwrap();
        super::super::note_layout(layout);
        let module=dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spirv),None).unwrap();
        let stage=vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let desc=[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let a=dev.create_compute_pipelines(vk::PipelineCache::null(),&desc,None).unwrap()[0];
        let b=dev.create_compute_pipelines(vk::PipelineCache::null(),&desc,None).unwrap()[0];
        let sizes=[vk::DescriptorPoolSize{ty:vk::DescriptorType::STORAGE_BUFFER,descriptor_count:1}];
        let pool=dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes),None).unwrap();
        let set=dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[own])).unwrap()[0];
        let info=[vk::DescriptorBufferInfo{buffer,offset:0,range:16}];
        dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&info)],&[]);
        let sample=|pipeline,w:&[u32;8],publication: Publication| {
            let key=runtime_image_key(w); let push=[runtime_image_start(key)+publication.directory_offset/4,key.0,key.1,publication.generation];
            super::super::super::images::with(|im|im.one_shot(|cmd| {
                dev.cmd_bind_pipeline(cmd,vk::PipelineBindPoint::COMPUTE,pipeline);
                dev.cmd_bind_descriptor_sets(cmd,vk::PipelineBindPoint::COMPUTE,layout,0,&[set],&[]);
                super::super::bind(cmd,hal::BindPoint::Compute,layout,0);
                dev.cmd_push_constants(cmd,layout,vk::ShaderStageFlags::COMPUTE,0,std::slice::from_raw_parts(push.as_ptr() as *const u8,16));
                dev.cmd_dispatch(cmd,1,1,1);
                let mb=hal::MemoryBarrier::new(hal::Access::SHADER_WRITE,hal::Access::HOST_READ);
                hal::Cmd::raw(cmd).barrier(hal::Stages::COMPUTE,hal::Stages::HOST,&[mb],&[]);
            }));
            std::array::from_fn::<_,4,_>(|i|std::ptr::read_volatile((ptr as *const f32).add(i)))
        };
        assert_eq!(sample(a,&red,g1),[1.,0.,0.,1.]);
        assert_eq!(translated_fetch(&red,g1),[1.,0.,0.,1.]);
        assert_eq!(translated_fetch(&integers,g1).map(f32::to_bits),[1,2,3,4],"native integer class is present even though the discovering program requests float");
        assert_eq!(translated_fetch(&signed,g1).map(f32::to_bits),[u32::MAX,u32::MAX-1,u32::MAX-2,u32::MAX-3]);
        assert_eq!(translated_sample(&red,g1),[1.,0.,0.,1.]);
        assert_eq!(translated_sample(&integers,g1).map(f32::to_bits),[1,2,3,4]);
        assert_eq!(translated_sample(&signed,g1).map(f32::to_bits),[u32::MAX,u32::MAX-1,u32::MAX-2,u32::MAX-3]);
        assert_eq!(sample(b,&green,g1),[0.,1.,0.,1.]);
        let recording=super::super::super::exec::test_recorder(); recording.store(1,Ordering::SeqCst);
        let (old, old_array) = {
            let state=STATE.lock(); let entry=&state.as_ref().unwrap().entries[&(red,0)];
            (entry.image, entry.array_view.unwrap())
        };
        super::super::super::images::with(|im| { let (d,_,_)=im.evict(1_000_000,u64::MAX); assert!(d.iter().any(|e|e.image==old)); super::super::super::exec::bury_images(d); });
        write(base+0x4000,&[0xffff0000]);
        images.clear(); let g2=super::super::super::images::with(|im|prepare_resident(im,2,&tables,&mut images)).unwrap();
        assert!(g2.generation>g1.generation); assert!(super::super::super::residenttables::held(old));
        super::super::super::exec::reap_images_now();
        assert_eq!(sample(a,&red,g1),[1.,0.,0.,1.],"old recorded generation still samples old image");
        assert_eq!(sample(b,&red,g2),[0.,0.,1.,1.],"new generation samples remade image");
        assert_eq!(translated_fetch(&red,g1),[1.,0.,0.,1.]);
        assert_eq!(translated_fetch(&red,g2),[0.,0.,1.,1.]);
        assert_eq!(translated_sample(&red,g1),[1.,0.,0.,1.]);
        assert_eq!(translated_sample(&red,g2),[0.,0.,1.,1.]);
        for sampled in [false, true] {
            let accurate=translated_fetch_dimension(&red,g1,Some(old_array),sampled,ImageDim::D2Array);
            assert_eq!(accurate,[1.,0.,0.,1.]);
            assert_eq!(translated_fetch_dimension(&red,g1,None,sampled,ImageDim::D2Array).map(f32::to_bits),accurate.map(f32::to_bits),"old array view remains alive across the remake");
        }
        write(base,&[0;8]);
        let g3=super::super::super::images::with(|im|prepare_resident(im,3,&tables,&mut images)).unwrap();
        assert_eq!(sample(a,&[0;8],g3),[0.,0.,0.,0.]);
        assert_eq!(sample(b,&green,g3),[0.,1.,0.,1.]);
        write(base,&red);
        let next = { let mut h = HEAP.lock(); let h = h.as_mut().unwrap(); let n = h.next[0]; h.next[0] = RUNTIME_HEAP_LEN; n };
        assert!(super::super::super::images::with(|im|prepare_resident(im,4,&tables,&mut images)).is_err(), "a full class must refuse publication");
        assert_eq!(HEAP.lock().as_ref().unwrap().generation,g3.generation,"failed publication must not expose a new generation");
        HEAP.lock().as_mut().unwrap().next[0] = next;
        let retry = super::super::super::images::with(|im|prepare_resident(im,5,&tables,&mut images)).unwrap();
        assert_eq!(sample(a,&red,retry),[0.,0.,1.,1.],"retry without another table write publishes the pending descriptor");
        recording.store(u64::MAX,Ordering::SeqCst);
        super::super::super::images::with(|im|prepare_resident(im,6,&tables,&mut images)).unwrap();
        assert!(!super::super::super::residenttables::held(old));
        crate::mem::MEM.lock().map(base+0x20000,4096,crate::mem::VmaKind::Flexible,crate::mem::PROT_CPU_READ|crate::mem::PROT_CPU_WRITE,0,0,"late resident image").unwrap();
        write(base+0x20000,&[0xff00ffff]);
        let ready=super::super::super::images::with(|im|prepare_resident(im,7,&tables,&mut images)).unwrap();
        assert_eq!(translated_fetch(&late,ready),[1.,1.,0.,1.],"mapping a source publishes its unchanged table place before first use");
        super::super::super::exec::reap_images_now();
        // A native 2D descriptor used by an array instruction must agree with the
        // ordinary binding's single-layer array view. Run the ordinary path first.
        let t = super::super::super::desc::Tsharp::decode(&red);
        let (array_view, array_image) = super::super::super::images::with(|im|im.view_as(&t, false, 7, Some(hal::ViewDim::D2Array))).unwrap();
        assert_eq!(array_image, STATE.lock().as_ref().unwrap().entries[&native_key(red).unwrap()].image);
        for sampled in [false, true] {
            let accurate = translated_fetch_dimension(&red, ready, Some(array_view), sampled, ImageDim::D2Array);
            assert_eq!(accurate, [0.,0.,1.,1.]);
            let resident = translated_fetch_dimension(&red, ready, None, sampled, ImageDim::D2Array);
            assert_eq!(resident.map(f32::to_bits), accurate.map(f32::to_bits), "single-layer array: resident and ordinary output must match byte for byte");
        }
        let (native_view, compressed_view, unsigned_view, signed_view) = {
            let state=STATE.lock(); let entries=&state.as_ref().unwrap().entries;
            assert_ne!(entries[&native_key(red).unwrap()].slot,entries[&native_key(native_array).unwrap()].slot,"native array must not overwrite the compatible array view");
            (entries[&native_key(native_array).unwrap()].view,
             entries[&native_key(compressed).unwrap()].array_view.unwrap(),
             entries[&native_key(integers).unwrap()].array_view.unwrap(),
             entries[&native_key(signed).unwrap()].array_view.unwrap())
        };
        for (texture, view, expected) in [
            (&native_array,native_view,[1f32.to_bits(),0,0,1f32.to_bits()]),
            (&compressed,compressed_view,[1f32.to_bits();4]),
            (&integers,unsigned_view,[1,2,3,4]),
            (&signed,signed_view,[u32::MAX,u32::MAX-1,u32::MAX-2,u32::MAX-3]),
        ] {
            for sampled in [false,true] {
                let accurate=translated_fetch_dimension(texture,ready,Some(view),sampled,ImageDim::D2Array);
                assert_eq!(accurate.map(f32::to_bits),expected);
                assert_eq!(translated_fetch_dimension(texture,ready,None,sampled,ImageDim::D2Array).map(f32::to_bits),expected,"array load/sample must match ordinary output bytes");
            }
        }
        let mut outputs=std::collections::HashSet::new();
        for (i,texture) in bc7_cases.iter().enumerate() {
            let view=STATE.lock().as_ref().unwrap().entries[&native_key(*texture).unwrap()].array_view.unwrap();
            for sampled in [false,true] {
                let accurate=translated_fetch_dimension(texture,ready,Some(view),sampled,ImageDim::D2Array);
                assert_eq!(accurate[3],1.); assert!(accurate[..3].iter().any(|v|*v>0.));
                let resident=translated_fetch_dimension(texture,ready,None,sampled,ImageDim::D2Array);
                assert_eq!(resident.map(f32::to_bits),accurate.map(f32::to_bits),"tiled BC7 case {i}, sampled={sampled}: all 16 bytes must agree");
                if !sampled { assert!(outputs.insert(accurate.map(f32::to_bits)),"independent BC7 places must retain distinct contents"); }
                eprintln!("array BC7 case {i}, sampled={sampled}: ordinary={:08x?}, resident={:08x?}",accurate.map(f32::to_bits),resident.map(f32::to_bits));
            }
        }
        eprintln!("array oracle: four tiled BC7 cases, native and compatible views, float/uint/sint load+sample, old-generation lifetime byte-identical");
        check_budget_fallback(base);
        dev.destroy_pipeline(a,None); dev.destroy_pipeline(b,None); dev.destroy_shader_module(module,None); super::super::forget_layout(layout); dev.destroy_pipeline_layout(layout,None); dev.destroy_descriptor_pool(pool,None); dev.destroy_descriptor_set_layout(own,None);
    }
    hal::free_buffer(buffer,mem);
}

// Exercise the real command-preparation/binding/pipeline path. A forced budget refusal
// must issue exactly one dispatch using ordinary image-table bindings, with the same bytes
// as its resident control. The first attempt has not issued a dispatch or write notes.
fn check_budget_fallback(base: u64) {
    use crate::gpu::{cp::{Cp, Space}, exec, shaders};
    let write = |a:u64,w:&[u32]| { for (i,v) in w.iter().enumerate() { unsafe { std::ptr::write_volatile(::platform::guestspace::host(a+4*i as u64) as *mut u32,*v); } } };
    let store = rdna::tables::MUBUF.iter().find(|(_, n)| n.split('/').next() == Some("buffer_store_dwordx4")).unwrap().0 as u32;
    let code = [0x7e100300,0x7e4c0280,0x7e4e0280,0x7e180508,0x8f0c850c,0xf42c0502,0x18000000,
        (0x3c<<26)|(0xf<<8)|(1<<3),0x00051e26,(0x38<<26)|(store<<18)|(1<<13),(30<<8)|(0x80<<24),0xbf810000];
    let addr=base+0x2000;let output=base+0x3000;
    write(addr,&code);write(output,&[0;4]);
    let mut cp=Cp::new("gpu-resident-budget-test",true);
    for (reg,value) in [(0x20c,(addr>>8)as u32),(0x20d,(addr>>40)as u32),(0x213,12<<1),(0x207,1),(0x208,1),(0x209,1)] {cp.write_reg(Space::Sh,reg,value);}
    let users=[output as u32,((output>>32)as u32)|16<<16,1,0xfac,base as u32,(base>>32)as u32,32*256,0xfac,0,0,0,0];
    for (i,w) in users.into_iter().enumerate(){cp.write_reg(Space::Sh,0x240+i as u32,w);}
    let p=shaders::prepare_compute(&cp,false).unwrap();assert!(p.has_resident_tables(),"control must actually use resident specialization");
    let mut e=exec::Exec::new("gpu-resident-budget-test").unwrap();
    e.dispatch(&cp,[1,1,1],1<<15);e.flush();
    let read=|| std::array::from_fn::<_,4,_>(|i|unsafe {std::ptr::read_volatile(::platform::guestspace::host(output+4*i as u64)as *const u32)});
    let expected=read();assert_eq!(expected,[0f32.to_bits(),0f32.to_bits(),1f32.to_bits(),1f32.to_bits()],"control must write the blue sampled texel");
    let texture=std::array::from_fn(|i|unsafe{std::ptr::read_volatile(::platform::guestspace::host(base+4*i as u64)as *const u32)});
    let (publication,old_image)={let state=STATE.lock();let s=state.as_ref().unwrap();(s.publication.unwrap(),s.entries[&native_key(texture).unwrap()].image)};
    let old_recording=exec::test_recorder();old_recording.store(1,Ordering::SeqCst);
    write(output,&[0;4]);
    STATE.lock().as_mut().unwrap().admitted=false;
    REFUSE_NEXT.store(true,Ordering::Relaxed);
    let before=exec::test_command_counts();
    e.dispatch(&cp,[1,1,1],1<<15);e.flush();
    let after=exec::test_command_counts();
    assert!(admission_closed());assert_eq!(after.0-before.0,1,"only the ordinary dispatch is issued");assert_eq!(after.1,before.1,"budget refusal must not skip a command");
    assert_eq!(read(),expected,"budget refusal must keep the picture through ordinary bindings");
    let fallback=shaders::ordinary_after_refusal(p).unwrap();assert!(!fallback.has_resident_tables(),"cached resident preparations must also become ordinary");
    completed();
    assert!(STATE.lock().as_ref().unwrap().entries.is_empty(),"resident entries retire after fallback");
    assert!(super::super::super::residenttables::held(old_image),"an older recording still holds the refused resident views");
    assert_eq!(translated_fetch_path(&texture,publication,None,false).map(f32::to_bits),expected,"the older immutable publication still works after fallback");
    old_recording.store(u64::MAX,Ordering::SeqCst);
    completed();
    assert!(STATE.lock().as_ref().unwrap().retired.is_empty(),"retired resident pins release once the old recording and GPU are quiet");
    assert!(!super::super::super::residenttables::held(old_image));
    crate::info!("resident budget fallback: actual ordinary dispatch, one issued / zero skipped, output 16 bytes identical to resident control");
}

#[test]
#[ignore = "requires a Vulkan GPU; run under the GPU lock"]
fn dim0_tables_keep_texels_and_resource_queries_in_one_d2_key() {
    use crate::gpu::{desc::Tsharp, images, shaders};
    use ash::vk;
    crate::hle::kernel::time::init();
    crate::gpu::vk::init().unwrap();
    crate::mem::reserve_guest_range().unwrap();
    #[cfg(unix)] crate::platform::signals::ensure_installed().unwrap();
    let base = crate::mem::MMAP_BASE + 0x9d00_0000;
    crate::mem::MEM.lock().map(base, 0x10000, crate::mem::VmaKind::Flexible,
        crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE,
        0, 0, "one dimensional table test").unwrap();
    let raw = |ty: u32, height: u32| [(base >> 8) as u32, ((base >> 40) as u32) | (56 << 20) | (3 << 30),
        1 | ((height - 1) << 14), (ty << 28) | (2 << 16) | 0xfac, 0, 2 << 4, 0, 0];
    unsafe { std::ptr::write_volatile(::platform::guestspace::host(base) as *mut u32, 0xff204080); }
    let raws = [raw(8, 1), raw(9, 3), raw(8, 3), raw(11, 3), raw(13, 3)];
    let textures: Vec<_> = raws.iter().map(|w| Tsharp::decode(w)).map(Some).collect();
    let keyed = shaders::one_dim_table_test_entries(textures.clone());
    assert!(keyed[..3].iter().all(Option::is_some), "1D and 2D entries stay bound together");
    assert!(keyed[3..].iter().all(Option::is_none), "cube and array entries keep the old D2-table rule");
    let view = |t: &Tsharp| images::with(|im| im.view_as(t, false, 0, Some(hal::ViewDim::D2))).unwrap();
    let publication = Publication { generation: 0, directory_offset: 0 };
    for query in [None, Some(0), Some(1), Some(2)] {
        let mut first_spirv = None;
        for (i, t) in textures[..3].iter().enumerate() {
            let t = t.as_ref().unwrap();
            let (v, image) = view(t);
            // This oracle compares views and instructions, not asynchronous CPU uploads.
            // Finish view setup, then give every mip a known nonzero input on the card.
            images::flush_uploads();
            let d = &crate::gpu::vk::ctx().device;
            unsafe { d.device_wait_idle().unwrap(); }
            images::with(|im| im.one_shot(|cmd| unsafe {
                let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(3).layer_count(1);
                let barrier = |src, dst| vk::ImageMemoryBarrier::default().image(image).subresource_range(range)
                    .old_layout(vk::ImageLayout::GENERAL).new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .src_access_mask(src).dst_access_mask(dst);
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[barrier(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE, vk::AccessFlags::TRANSFER_WRITE)]);
                d.cmd_clear_color_image(cmd, image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [0.25, 0.5, 0.75, 1.0] }, &[range]);
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[], &[], &[barrier(vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::SHADER_READ)]);
            }));
            let before_dim = if t.ty == 8 { ImageDim::D1 } else { ImageDim::D2 };
            let before = translated_fetch_config(&raws[i], publication, Some(v), false, before_dim, ImageDim::D1, query, false).0.map(f32::to_bits);
            let (after, spirv) = translated_fetch_config(&raws[i], publication, Some(v), false, ImageDim::D2, ImageDim::D1, query, true);
            assert_eq!(after.map(f32::to_bits), before, "same DIM0 shader, descriptor{i}, query{query:?}");
            assert!(before.iter().any(|&v| v != 0), "nonzero oracle: descriptor{i}, query{query:?}, reference{before:?}");
            if let Some(mip) = query {
                let height = if t.ty == 8 { 1 } else { (t.height >> mip).max(1) };
                assert_eq!(before, [(t.width >> mip).max(1), height, 1, 3], "absolute resource-info oracle");
            }
            if let Some(first) = &first_spirv { assert_eq!(&spirv, first, "mixed 1D/2D entries use identical SPIR-V"); }
            else { first_spirv = Some(spirv); }
        }
    }
    eprintln!("DIM0 D2 table oracle: unchanged 1D/2D texels and full resinfo at mips0/1/2 byte-identical; one SPIR-V for mixed entries; ignored 1D HEIGHT preserved");
}


#[test]
#[ignore = "requires a Vulkan GPU; run under the GPU lock"]
fn masked_descriptor_choices_select_complete_words_on_first_use() {
    crate::hle::kernel::time::init();
    super::super::super::vk::init().unwrap();
    crate::mem::reserve_guest_range().unwrap();
    #[cfg(unix)] crate::platform::signals::ensure_installed().unwrap();
    let base = crate::mem::MMAP_BASE + 0x9f00_0000;
    crate::mem::MEM.lock().map(base, 0x10000, crate::mem::VmaKind::Flexible,
        crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE,
        0, 0, "descriptor choices test").unwrap();
    let texture = |a: u64| [(a >> 8) as u32, ((a >> 40) as u32) | 56 << 20, 0, 9 << 28 | 0xfac, 0, 0, 0, 0];
    let raw = [texture(base + 0x4000), texture(base + 0x8000)];
    unsafe {
        std::ptr::write_volatile(::platform::guestspace::host(base + 0x4000) as *mut u32, 0xff00_00ff);
        std::ptr::write_volatile(::platform::guestspace::host(base + 0x8000) as *mut u32, 0xff00_ff00);
    }
    let views = super::super::super::images::with(|im| {
        let red = im.view(&super::super::super::desc::Tsharp::decode(&raw[0]), false, 1)?.0;
        let green = im.view(&super::super::super::desc::Tsharp::decode(&raw[1]), false, 1)?.0;
        let empty = im.dummy_view((ImageDim::D2, NumClass::Float))?;
        Ok::<_, String>([red, green, empty])
    }).unwrap();
    let mut shader = None;
    let mut run = |selected, mismatch| {
        let result = translated_fetch_config_choices(&raw[0], Publication { generation: 0, directory_offset: 0 }, Some(views[0]), false,
            ImageDim::D2, ImageDim::D2, None, false, Some(DescriptorChoices { raw: &raw, views: &views, selected, mismatch }));
        if let Some(old) = &shader { assert_eq!(&result.1, old, "same shader for every input and negative control"); }
        else { shader = Some(result.1.clone()); }
        result.0.map(f32::to_bits)
    };
    assert_eq!(run(false, None), [1., 0., 0., 1.].map(f32::to_bits));
    assert_eq!(run(true, None), [0., 1., 0., 1.].map(f32::to_bits));
    for word in 0..8 {
        assert_eq!(run(true, Some(word)), [0.; 4].map(f32::to_bits), "word {word} mismatch must miss the entire descriptor");
    }
    eprintln!("one shader: first-use red/green and every descriptor-word mismatch match exact RGBA bytes");
}
