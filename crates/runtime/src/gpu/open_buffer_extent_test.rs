//! Accesses past a length that only the GPU knows do nothing, whatever size the buffer is bound with.
use super::*;
use crate::gpu;
use crate::hle::libs::agc_cmd as agc;

#[test]
#[ignore = "requires a Vulkan card and DS_SECTIONS=1; run alone under the machine turn lock"]
fn accesses_past_a_gpu_written_length_do_nothing() {
    stores_up_to_a_gpu_written_length(64 << 10, [0, 32 << 10, (64 << 10) - 8]);
}

fn stores_up_to_a_gpu_written_length(bytes: u32, points: [u32; 3]) {
    unsafe { for (k,v) in [("DS_GPU","1"),("DS_FE2","1"),("DS_GPU_LENGTHS","1")] { std::env::set_var(k,v); } }
    crate::mem::reserve_guest_range().unwrap();
    assert!(crate::sections::on());
    assert!(gpu::tune::set("par",0));
    use rdna::asm::{Asm,Src::*};
    const GUARD:u32=0xfeed_cafe;
    let mem=|len,name|super::guest(len,name).unwrap();
    let put=|a:u64,v:&[u32]|unsafe{std::ptr::copy_nonoverlapping(v.as_ptr(),::platform::guestspace::host(a) as *mut u32,v.len());};
    let header=mem(0x1000,"open length header");put(header+0x60,&[0]);
    let out=mem(bytes as u64+0x1000,"open length output");
    put(out,&vec![GUARD;(bytes as usize+0x1000)/4]);
    let mut w=Asm::new();
    w.vop1("v_mov_b32",0,L(bytes/8));
    w.mubuf("buffer_store_dword",0,0,0,I(0),0x60,false,false);
    w.end();
    let w=w.words();let writer=mem(w.len()as u64*4,"open length producer");put(writer,&w);
    let mut a=Asm::new();
    a.sop1("s_mov_b32",8,S(2));
    a.sop2("s_or_b32",9,S(3),L(8<<16));
    a.raw(&[0xf400_0280,0xfa00_0060]); // s_load_dword s10, s[0:1], 0x60
    a.sop1("s_mov_b32",11,L(0x0001_6204));
    a.sopp("s_waitcnt",0);
    a.vop1("v_mov_b32",0,L(0x1357_2468));
    a.vop1("v_mov_b32",1,L(0x89ab_cdef));
    // An extra attempted store just outside the live descriptor must remain a guard,
    // even when the mapped allocation is larger than that descriptor.
    // And a load there gives 0, not what lies behind: stored as the last record's first dword.
    a.vop1("v_mov_b32",2,L(bytes/8));
    a.mubuf("buffer_load_dword",5,2,8,I(0),0,false,true);
    a.sopp("s_waitcnt",0);
    for at in points.into_iter().chain([bytes, bytes + 8 * 40]) {
        a.vop1("v_mov_b32",2,L(at/8));
        a.mubuf("buffer_store_dwordx2",0,2,8,I(0),0,false,true);
    }
    a.vop1("v_mov_b32",2,L(bytes/8-2));
    a.mubuf("buffer_store_dword",5,2,8,I(0),0,false,true);
    a.end();
    let code=a.words();let consumer=mem(code.len()as u64*4,"open length consumer");put(consumer,&code);
    let hash=code.iter().fold(0xcbf29ce484222325u64,|h,w|(h^*w as u64).wrapping_mul(0x100000001b3));
    let plan=rdna::analysis::analyze_opts(&rdna::decode_program(&code).unwrap(),4,0,rdna::analysis::GpuLoads::Data,true);
    assert!(plan.resources.iter().any(|r|r.open&&r.written),"fixture must produce an open written resource");
    let label=mem(0x1000,"open length completion");put(label,&[0]);
    let cb_mem=mem(0x10000,"open length command buffer");
    let mut cb=[cb_mem,cb_mem+0x10000,cb_mem,cb_mem+0x10000,0,0,0u64,0];
    let cbp=cb.as_mut_ptr()as u64;
    let set=|off:u32,v:&[u32]|unsafe{agc::sceAgcCbSetShRegisterRangeDirect(cbp,off,v.as_ptr(),v.len()as u32)};
    let mut ok=set(NUM_THREAD_X,&[1,1,1])!=0;
    ok&=set(RESOURCE_LIMITS,&[0])!=0;
    ok&=set(PGM_LO,&[(writer>>8)as u32,(writer>>40)as u32])!=0;
    ok&=set(PGM_RSRC1,&[RSRC1_TITLE,4<<1])!=0;
    ok&=set(USER_DATA_0,&rdna::conformance::raw_buffer(header,256))!=0;
    ok&=unsafe{agc::sceAgcCbDispatch(cbp,1,1,1,0)}!=0;
    ok&=unsafe{agc::sceAgcDcbEventWrite(cbp,7,0)}!=0;
    ok&=unsafe{agc::sceAgcDcbAcquireMem(cbp,0,0,0x380,0,u64::MAX,400)}!=0;
    ok&=set(PGM_LO,&[(consumer>>8)as u32,(consumer>>40)as u32])!=0;
    ok&=set(PGM_RSRC1,&[RSRC1_TITLE,4<<1])!=0;
    ok&=set(USER_DATA_0,&[header as u32,(header>>32)as u32,out as u32,(out>>32)as u32])!=0;
    ok&=unsafe{agc::sceAgcCbDispatch(cbp,1,1,1,0)}!=0;
    ok&=unsafe{agc::sceAgcCbReleaseMem(cbp,0x28,0,0,0,label,1,1,0,0,0,0)}!=0;
    assert!(ok);
    let dwords=((unsafe{std::ptr::read_volatile((cbp+16)as *const u64)}-cb_mem)/4)as u32;
    gpu::submit(gpu::GFX,vec![(cb_mem,dwords)]);
    gpu::enqueue(gpu::GFX,Vec::new(),Some(gpu::Ctl::Finish));
    super::wait_label(label,cb_mem,dwords).unwrap();
    let read=|a:u64|unsafe{std::ptr::read_volatile(::platform::guestspace::host(a)as *const u32)};
    assert_eq!(read(header+0x60),bytes/8,"the GPU really wrote the new length");
    let got:Vec<u32>=(0..(bytes as usize+0x1000)/4).map(|k|read(out+4*k as u64)).collect();
    let mut expected=vec![GUARD;got.len()];
    for at in points {expected[at as usize/4..at as usize/4+2].copy_from_slice(&[0x1357_2468,0x89ab_cdef]);}
    expected[(bytes as usize - 16) / 4] = 0;
    let wrong:Vec<_>=got.iter().zip(&expected).enumerate().filter(|(_, (a,b))|a!=b).map(|(i,(a,b))|(i,*a,*b)).collect();
    eprintln!("open-length shader={hash:016x} data_mode={:?} wrong_words={} first={:?}",std::env::var("DS_GPU_DATA_LOADS"),wrong.len(),wrong.first());
    for at in points {eprintln!("at {at:#x}: {:08x} {:08x}",got[at as usize/4],got[at as usize/4+1]);}
    assert!(wrong.is_empty(),"stores past the length landed, or valid ones were dropped: {:?}",&wrong[..wrong.len().min(8)]);
}
