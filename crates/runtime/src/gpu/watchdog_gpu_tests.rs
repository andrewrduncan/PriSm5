use super::*;
use rdna::translate::{self as tr, BindingKind};
use ash::vk;

/// Synthetic loop and store, with the same program and inputs on both paths.
/// The old shared payload lets the second dispatch replace the first sample.
#[test]
#[ignore = "requires a Vulkan GPU; run alone under the EVO and GPU locks"]
fn watchdog_sample_keeps_its_first_owner_and_stopped_work_does_not_store() {
    crate::hle::kernel::time::init();
    super::super::vk::init().unwrap();
    tr::set_loop_limit(32);
    let store = rdna::tables::MUBUF.iter().find(|(_, n)| n.split('/').next() == Some("buffer_store_dword")).unwrap().0 as u32;
    let code = rdna::decode_program(&[
        0xbe850304, // s_mov_b32 s5,s4 (loop count from user data)
        0x80858105, // s_sub_u32 s5,s5,1
        0xbf078005, // s_cmp_lg_u32 s5,0
        0xbf85fffd, // s_cbranch_scc1 back to the subtraction
        0x7e020206, // v_mov_b32 v1,s6 (user payload)
        (0x38<<26)|(store<<18)|(1<<13), (1<<8)|(0x80<<24),
        0xbf810000,
    ]).unwrap();
    let plan = rdna::analysis::analyze(&code, 8, 0);
    assert!(plan.errors.is_empty(), "{:?}", plan.errors);
    for dispatcher in [false, true] {
        let mut spec = tr::Spec::from_words("s1 c 12 0 0 0 614c01e1 64,1,1 152 0 - - - - 1 0 0 - 0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0 - b0.0,b20.4,b20.4").unwrap();
        spec.user_sgprs=8; spec.wave64=false; spec.cs_local_size=[64,1,1]; spec.addresses=false;
        spec.gpu_res=0; spec.gpu_loads=0; spec.sgpr_ubo=0; spec.write_marks=false;
        spec.dispatcher_for_loops=dispatcher;
        spec.tr_set |= tr::tr_set::WATCHDOG_REGS;
        spec.resources=plan.resources.iter().map(|_|tr::ResSpec::Buffer{format:0,dst_sel:0}).collect();
        let shader=tr::translate(&code,&plan,&spec).unwrap();
        let c=super::super::vk::ctx();let dev=&c.device;
        let record=WatchdogRecord::new().unwrap();
        let (out,om,op)=hal::host_buffer(256,hal::BufUsage::STORAGE).unwrap();
        let len=tr::sgpr_data_dwords(&plan) as usize;
        let (sgpr,sm,sp)=hal::host_buffer(4*len as u64,hal::BufUsage::STORAGE).unwrap();
        unsafe {
            let bindings:Vec<_>=shader.bindings.iter().map(|b| {
                assert!(matches!(b.kind,BindingKind::SgprData|BindingKind::Buffer(_)|BindingKind::Watchdog),"{:?}",b.kind);
                vk::DescriptorSetLayoutBinding::default().binding(b.binding).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)
            }).collect();
            let own=dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),None).unwrap();
            let layout=dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[own]),None).unwrap();
            let module=dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&shader.spirv),None).unwrap();
            let stage=vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let pipeline=dev.create_compute_pipelines(vk::PipelineCache::null(),&[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],None).unwrap()[0];
            let sizes=[vk::DescriptorPoolSize{ty:vk::DescriptorType::STORAGE_BUFFER,descriptor_count:bindings.len() as u32}];
            let pool=dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes),None).unwrap();
            let set=dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[own])).unwrap()[0];
            for b in &shader.bindings {
                let (buffer,range)=match b.kind {
                    BindingKind::SgprData=>(sgpr,4*len as u64), BindingKind::Buffer(_)=>(out,256),
                    BindingKind::Watchdog=>(record.buffer,tr::WATCHDOG_DWORDS as u64*4),_=>unreachable!(),
                };
                let info=[vk::DescriptorBufferInfo{buffer,offset:0,range}];
                dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(b.binding).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&info)],&[]);
            }
            let launch=|loops:u32,program:u32,payload:u32| {
                let mut data=vec![0u32;len];data[..8].copy_from_slice(&[0,4<<16,64,0xfac,loops,0,payload,0]);
                let ri=tr::res_info_offset(&plan) as usize;
                data[ri..ri+4].copy_from_slice(&[0,4,256,64]);
                let ci=tr::code_base_offset(&plan) as usize;data[ci]=program;
                std::ptr::copy_nonoverlapping(data.as_ptr(),sp as *mut u32,len);
                super::super::resident::one_off_now(|cmd| {
                    dev.cmd_bind_pipeline(cmd,vk::PipelineBindPoint::COMPUTE,pipeline);
                    dev.cmd_bind_descriptor_sets(cmd,vk::PipelineBindPoint::COMPUTE,layout,0,&[set],&[]);
                    dev.cmd_dispatch(cmd,1,1,1);
                    let mb=hal::MemoryBarrier::new(hal::Access::SHADER_WRITE,hal::Access::HOST_READ);
                    hal::Cmd::raw(cmd).barrier(hal::Stages::COMPUTE,hal::Stages::HOST,&[mb],&[]);
                }).unwrap();
            };
            // Finite control: an independent byte oracle for unchanged outputs.
            std::ptr::write_bytes(op,0,256);launch(3,0x123000,0x12345678);
            let actual=std::slice::from_raw_parts(op as *const u32,64);
            assert_eq!(actual,&[0x12345678;64],"finite output, dispatcher={dispatcher}");
            assert_eq!(*record.ptr(),0,"a finite loop tripped");
            record.clear();std::ptr::write_bytes(op,0,256);
            launch(1_000_000,0x123000,0x11223344);
            let first_count=*record.ptr();assert!(first_count>0);
            assert_eq!(*record.ptr().add(1),0x123000);
            assert_eq!(*record.ptr().add(tr::WATCHDOG_USER_META_AT as usize)&0xffff,8);
            assert_eq!(*record.ptr().add(tr::WATCHDOG_USER_AT as usize+4),1_000_000,"initial count lost after live s5 changed");
            assert_eq!(*record.ptr().add(tr::WATCHDOG_USER_AT as usize+6),0x11223344);
            assert_eq!(*record.ptr().add(tr::WATCHDOG_SGPRS_AT as usize+6),0x11223344);
            launch(1_000_000,0x456000,0xaabbccdd);
            assert!(*record.ptr()>first_count,"second dispatch was not counted");
            assert_eq!(*record.ptr().add(1),0x123000,"second dispatch replaced the first program");
            assert_eq!(*record.ptr().add(tr::WATCHDOG_SGPRS_AT as usize+6),0x11223344,"mixed payload");
            assert_eq!(std::slice::from_raw_parts(op as *const u32,64),&[0;64],"stopped invocation stored after its loop");
            eprintln!("watchdog dispatcher={dispatcher}: finite64 byte oracle PASS; stopped counts {} -> {}; first program+SGPR retained; no later store",first_count,*record.ptr());
            dev.destroy_pipeline(pipeline,None);dev.destroy_shader_module(module,None);dev.destroy_pipeline_layout(layout,None);
            dev.destroy_descriptor_pool(pool,None);dev.destroy_descriptor_set_layout(own,None);
        }
        hal::free_buffer(out,om);hal::free_buffer(sgpr,sm);
    }
}

/// All buffers are synthetic. The entry flags are the runtime updater's output;
/// each dispatch completes before the test reads its record or changes a flag.
#[test]
#[ignore = "requires a Vulkan GPU; run alone under the EVO and GPU locks"]
fn rejected_stores_keep_their_first_owner_and_read_only_pages_still_load() {
    crate::hle::kernel::time::init();
    super::super::vk::init().unwrap();
    tr::set_mirror_pages(false);
    let atomic = rdna::tables::MUBUF.iter().find(|(_, n)| n.split('/').next() == Some("buffer_atomic_add")).unwrap().0 as u32;
    let cases = [
        ("global store", vec![0x7e000204, 0x7e020205, 0x7e040206, 0xdc708000, 0x007d0200, 0xbf810000], false, false, false),
        ("flat store", vec![0x7e000204, 0x7e020205, 0x7e040206, 0xdc700000, 0x007d0200, 0xbf810000], false, false, false),
        ("global atomic", vec![0x7e000204, 0x7e020205, 0x7e040206, 0xdcc98000, 0x047d0200, 0xbf810000], false, true, false),
        ("flat atomic", vec![0x7e000204, 0x7e020205, 0x7e040206, 0xdcc90000, 0x047d0200, 0xbf810000], false, true, false),
        ("resolved store", vec![0x7e020206, 0xe0700000, 0x80000100, 0xbf810000], true, false, false),
        ("resolved atomic", vec![0x7e020206, (0x38<<26)|(atomic<<18), 0x80000100, 0xbf810000], true, true, false),
        ("load protected page", vec![0x7e000204, 0x7e020205, 0xdc308000, 0x027d0000, 0xe0700000, 0x80000200, 0xbf810000], false, false, true),
    ];
    for (name, words, resolved, atomic, load) in cases {
        let code = rdna::decode_program(&words).unwrap();
        let mut plan = rdna::analysis::analyze(&code, 8, 0);
        // Writable GPU-selected V#s use the runtime-resource path. gpu_res
        // is deliberately restricted to read-only CPU-resolved buffers.
        if resolved { assert_eq!(plan.resources.len(),1); plan.resources[0].runtime=true; }
        assert!(plan.errors.is_empty(), "{name}: {:?}", plan.errors);
        for linear in [false, true] {
            let mut spec = tr::Spec::compute([1,1,1]);
            spec.user_sgprs=8; spec.wave64=false; spec.addresses=true;
            spec.gpu_res=0; spec.sgpr_ubo=0;
            spec.pt_linear=linear; spec.tr_set=tr::tr_set::GIVEN;
            spec.resources=plan.resources.iter().map(|_|tr::ResSpec::Buffer{format:0,dst_sel:0xfac}).collect();
            let shader=tr::translate(&code,&plan,&spec).unwrap();
            assert!(shader.warnings.is_empty(), "{name}: {:?}",shader.warnings);
            assert!(shader.guest_reads,"{name} must actually use guest-address translation");
            let c=super::super::vk::ctx(); let dev=&c.device;
            let record=WatchdogRecord::new().unwrap();
            let (target,tm,tp)=hal::host_buffer(4096,hal::BufUsage::STORAGE).unwrap();
            let (output,om,op)=hal::host_buffer(4096,hal::BufUsage::STORAGE).unwrap();
            let (table,pm,pp)=hal::host_buffer(tr::PT_FEEDBACK+16,hal::BufUsage::STORAGE).unwrap();
            let (feedback,fm,fp)=hal::host_buffer(4096,hal::BufUsage::STORAGE).unwrap();
            let (zero,zm,zp)=hal::host_buffer(4096,hal::BufUsage::STORAGE).unwrap();
            let len=tr::sgpr_data_dwords(&plan) as usize;
            let (sgpr,sm,sp)=hal::host_buffer(4*len as u64,hal::BufUsage::STORAGE).unwrap();
            let target_va=hal::buffer_address(target); let table_va=hal::buffer_address(table);
            let zero_va=hal::buffer_address(zero); let guest=tr::PT_BASE;
            unsafe {
                std::ptr::write_bytes(zp,0,4096); std::ptr::write_bytes(pp,0,4096);
                std::ptr::write_bytes(fp,0,4096);
                *(pp.add(tr::PT_FEEDBACK as usize) as *mut u64)=hal::buffer_address(feedback);
                *(fp.add(tr::PT_MISS_MIX as usize) as *mut u64)=0x9e3779b97f4a7c15;
                let bindings:Vec<_>=shader.bindings.iter().filter(|b| !matches!(b.kind,BindingKind::Address(_))).map(|b| {
                    assert!(matches!(b.kind,BindingKind::SgprData|BindingKind::Buffer(_)|BindingKind::Address(_)|BindingKind::Watchdog),"{name}: {:?}",b.kind);
                    vk::DescriptorSetLayoutBinding::default().binding(b.binding).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)
                }).collect();
                let own=dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),None).unwrap();
                let layout=dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[own]),None).unwrap();
                let module=dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&shader.spirv),None).unwrap();
                let stage=vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
                let pipeline=dev.create_compute_pipelines(vk::PipelineCache::null(),&[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],None).unwrap()[0];
                let sizes=[vk::DescriptorPoolSize{ty:vk::DescriptorType::STORAGE_BUFFER,descriptor_count:bindings.len() as u32}];
                let pool=dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes),None).unwrap();
                let set=dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[own])).unwrap()[0];
                for b in shader.bindings.iter().filter(|b| !matches!(b.kind,BindingKind::Address(_))) {
                    let (buffer,range)=match b.kind {
                        BindingKind::SgprData=>(sgpr,4*len as u64),
                        BindingKind::Buffer(_)|BindingKind::Address(_)=>(output,4096),
                        BindingKind::Watchdog=>(record.buffer,tr::WATCHDOG_DWORDS as u64*4),_=>unreachable!(),
                    };
                    let info=[vk::DescriptorBufferInfo{buffer,offset:0,range}];
                    dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(b.binding).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&info)],&[]);
                }
                let launch=|guard:u32,entry:u64,program:u32,payload:u32,guest_at:u64| {
                    *(pp as *mut u64)=entry;
                    let mut data=vec![0u32;len];
                    data[..8].copy_from_slice(&[guest_at as u32,(guest_at>>32) as u32,4,0xfac,guest_at as u32,(guest_at>>32) as u32,payload,0]);
                    let ai=tr::addr_info_offset(&plan) as usize;
                    let address=if linear {target_va} else {table_va};
                    data[ai..ai+8].copy_from_slice(&[zero_va as u32,(zero_va>>32) as u32,address as u32,(address>>32) as u32,table_va as u32,(table_va>>32) as u32,guard,0]);
                    for i in 0..plan.resources.len() {
                        let ri=tr::res_info_offset(&plan) as usize+4*i;
                        data[ri..ri+4].copy_from_slice(&[0,0,4,u32::MAX]);
                        let at=ai+tr::ADDR_HEADER_DWORDS as usize+tr::ADDR_INFO_DWORDS as usize*i;
                        let resource_va=if resolved {target_va} else {hal::buffer_address(output)};
                        data[at..at+4].copy_from_slice(&[resource_va as u32,(resource_va>>32) as u32,4096,u32::MAX]);
                    }
                    let ci=tr::code_base_offset(&plan) as usize; data[ci]=program;
                    std::ptr::copy_nonoverlapping(data.as_ptr(),sp as *mut u32,len);
                    super::super::resident::one_off_now(|cmd| {
                        dev.cmd_bind_pipeline(cmd,vk::PipelineBindPoint::COMPUTE,pipeline);
                        dev.cmd_bind_descriptor_sets(cmd,vk::PipelineBindPoint::COMPUTE,layout,0,&[set],&[]);
                        dev.cmd_dispatch(cmd,1,1,1);
                        let mb=hal::MemoryBarrier::new(hal::Access::SHADER_WRITE,hal::Access::HOST_READ);
                        hal::Cmd::raw(cmd).barrier(hal::Stages::COMPUTE,hal::Stages::HOST,&[mb],&[]);
                    }).unwrap();
                };
                let count=|| *record.ptr().add(tr::STORE_MISS_COUNT_AT as usize);
                let read64=|at:u32| *record.ptr().add(at as usize) as u64|(*record.ptr().add(at as usize+1) as u64)<<32;
                let rw=target_va|tr::PT_KNOWN; let ro=rw|tr::PT_READ_ONLY;
                if load {
                    *(tp as *mut u32)=0x12345678; *(op as *mut u32)=0;
                    launch(1,ro,0x123000,9,guest);
                    assert_eq!(*(op as *const u32),0x12345678,"{name} linear={linear}: protection broke a load");
                    assert_eq!(count(),0);
                } else {
                    for (guard,entry,denied) in [(0,rw,false),(1,ro,true),(1,rw,false),(1,0,true)] {
                        record.clear(); *(tp as *mut u32)=7; *(tp as *mut u32).add(1)=7; *(fp as *mut u32)=0;
                        launch(guard,entry,0x123000,9,guest);
                        assert_eq!(*(tp as *const u32),if denied {7} else if atomic {16} else {9},"{name} linear={linear} guard={guard} entry={entry:#x}");
                        assert_eq!(count(),denied as u32,"{name} linear={linear}: count");
                        assert_eq!(*(fp as *const u32),(resolved && !linear && entry==0) as u32,"{name}: preserve legacy page-in feedback separately");
                        if denied {
                            assert_eq!(read64(tr::STORE_MISS_ADDRESS_AT),guest);
                            assert_eq!(read64(tr::STORE_MISS_PROGRAM_AT),0x123000);
                            assert_eq!(*record.ptr().add(tr::STORE_MISS_USER_AT as usize+6),9);
                            launch(guard,entry,0x456000,17,guest+4);
                            assert_eq!(count(),2);
                            assert_eq!(read64(tr::STORE_MISS_ADDRESS_AT),guest,"first address replaced");
                            assert_eq!(*(tp as *const u32).add(1),7,"second rejected address stored");
                            assert_eq!(read64(tr::STORE_MISS_PROGRAM_AT),0x123000,"first owner replaced");
                            assert_eq!(*record.ptr().add(tr::STORE_MISS_USER_AT as usize+6),9,"first payload replaced");
                            assert_eq!(*(tp as *const u32),7);
                        }
                    }
                }
                eprintln!("store guard {name} linear={linear}: PASS (accepted/rejected bytes, first immutable payload, protected load)");
                dev.destroy_pipeline(pipeline,None); dev.destroy_shader_module(module,None); dev.destroy_pipeline_layout(layout,None);
                dev.destroy_descriptor_pool(pool,None); dev.destroy_descriptor_set_layout(own,None);
            }
            for (b,m) in [(target,tm),(output,om),(table,pm),(feedback,fm),(zero,zm),(sgpr,sm)] {hal::free_buffer(b,m);}
        }
    }
}
