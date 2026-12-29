//! The reference and mixed register paths execute exactly the same guest shader and inputs.
use super::*;
use rdna::conformance as c;

fn has_register_array(words: &[u32]) -> bool {
    use std::collections::HashMap;
    let mut types=HashMap::new();let mut constants=HashMap::new();let mut vars=Vec::new();let mut at=5;
    while at<words.len() {
        let n=(words[at]>>16) as usize;let op=words[at]&65535;assert!(n>0 && at+n<=words.len());
        let v=&words[at+1..at+n];
        if matches!(op,28|32) {types.insert(v[0],(op,v[1..].to_vec()));}
        if op==43 {constants.insert(v[1],v[2]);}
        if op==59 && v[2]==7 {vars.push(v[0]);}
        at+=n;
    }
    vars.into_iter().any(|t| {
        let Some((32,p))=types.get(&t) else {return false};
        let Some((28,a))=types.get(&p[1]) else {return false};
        constants.get(&a[1])==Some(&256)
    })
}
fn copy(words: &[u32]) -> u64 {
    let at=rundispatch::guest(4*words.len() as u64,"relative register fixture").unwrap();
    unsafe {std::ptr::copy_nonoverlapping(words.as_ptr(),platform::guestspace::host(at) as *mut u32,words.len());}
    at
}
fn prepared_array(case: &c::Case) -> bool {
    let code=copy(&case.code);let input=copy(&case.input);let output=copy(&vec![c::UNWRITTEN;case.expect.len()]);
    let mut cp=cp::Cp::new("relative register fixture",false);
    cp.regs.sh[0x207..0x20a].copy_from_slice(&[case.threads(),1,1]);
    cp.regs.sh[0x20c..0x20e].copy_from_slice(&[(code>>8) as u32,(code>>40) as u32]);
    cp.regs.sh[0x212..0x214].copy_from_slice(&[rundispatch::RSRC1_TITLE,case.rsrc2()]);
    cp.regs.sh[0x240..0x248].copy_from_slice(&case.user_data(input,output));
    let p=shaders::prepare_compute(&cp,case.wave64).unwrap();
    has_register_array(&p.tr.spirv())
}
fn execute(case: &c::Case) -> Vec<u8> {
    let bytes=|v: &[u32]| v.iter().flat_map(|w|w.to_le_bytes()).collect();
    let d=rundispatch::Dispatch {wave64:case.wave64,rsrc1:rundispatch::RSRC1_TITLE,rsrc2:case.rsrc2(),threads:[case.threads(),1,1],groups:[1,1,1],sized:None,lds:0,code_orig:0,code:case.code.clone(),user:case.user_data(c::INPUT_BASE,c::OUTPUT_BASE),buffers:vec![(c::INPUT_BASE,bytes(&case.input)),(c::OUTPUT_BASE,bytes(&vec![c::UNWRITTEN;case.expect.len()]))],computes_addresses:false,from:None};
    d.run().unwrap().remove(1)
}
#[test]
#[ignore="requires Vulkan, DS_SECTIONS=1 and DS_TRACK=1; run alone under the GPU turn"]
fn bounded_relative_destinations_match_the_array_path() {
    unsafe {for (k,v) in [("DS_GPU","1"),("DS_FE2","1"),("DS_TRACK","1"),("DS_GPU_CHECKPOINTS","1")] {std::env::set_var(k,v);}}
    crate::mem::reserve_guest_range().unwrap();assert!(crate::sections::on());hal::init().unwrap();assert!(tune::set("par",0));
    use rdna::translate::tr_set as bit;
    let mut optimized=0;let mut pairs=0;
    for undef in [0,bit::UNDEF_REGS] {for wave64 in [false,true] {for base in [250,254] {for bound in [0,1,3,u32::MAX] {for index in [0,1,2,3,5,6,7,256,257,u32::MAX] {
        let case=c::relative_mixed_case(wave64,base,bound,index);
        let expected:Vec<u8>=case.expect.iter().flat_map(|w|w.to_le_bytes()).collect();
        assert!(tune::set("tr_set",(bit::GIVEN|undef|bit::RELATIVE_ARRAYS) as u64));
        assert!(prepared_array(&case),"the reference must use the register array");
        let reference=execute(&case);assert_eq!(reference,expected,"reference {}",case.name);
        assert!(tune::set("tr_set",(bit::GIVEN|undef|bit::RELATIVE_MIXED) as u64));
        let scalar=!prepared_array(&case);let fast=execute(&case);
        assert_eq!(fast,reference,"all output bytes {}",case.name);
        optimized+=scalar as usize;pairs+=1;
        eprintln!("RELATIVE_OUTPUT_EQUAL {} bytes={} scalar={scalar}",case.name,fast.len());
    }}}}}
    assert_eq!(optimized,pairs,"mixed cases must actually remove the register array");
}
