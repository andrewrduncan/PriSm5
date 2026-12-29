//! Indexed writes through a bounded counter, followed by an unknown-index read.
use super::Case;
use crate::asm::{Asm, Mods, Src::*};

pub(super) fn case(wave64: bool, base: u16, bound: u32, index: u32) -> Case {
    let lanes=if wave64 {64} else {32};
    let mut a=Asm::new();
    // The bounds and read index arrive in memory; neither becomes a specialization constant.
    a.raw(&[0xF400_0000 | 9 << 18 | 8 << 6, 0xFA00_0000]);
    a.sopp("s_waitcnt",0);
    a.vop1("v_mov_b32",3,V(0));
    a.vop2("v_lshlrev_b32",1,I(2),3);
    a.vop2("v_and_b32",2,I(1),3);
    a.sop2("s_min_u32",10,S(8),I(3));
    a.sop1("s_mov_b32",11,I(0));
    let head=a.words().len();
    a.sopc("s_cmp_lt_i32",S(11),S(10));
    let skip=a.words().len();a.sopp("s_cbranch_scc0",0);
    a.vop3("v_mul_lo_u32",4,&[V(3),I(17)],Mods::default());
    a.vop2("v_add_u32",4,L(1000),4);
    a.vop2("v_add_u32",4,S(11),4);
    a.vopc("v_cmp_eq_u32",I(0),2);
    a.sop1(if wave64 {"s_and_saveexec_b64"} else {"s_and_saveexec_b32"},12,S(crate::OP_VCC_LO));
    a.sop1("s_mov_b32",crate::OP_M0,S(11));
    a.vop1("v_movreld_b32",base,V(4));
    a.sop1(if wave64 {"s_mov_b64"} else {"s_mov_b32"},crate::OP_EXEC_LO,S(12));
    a.sop2("s_add_i32",11,S(11),I(1));
    a.sopp("s_branch",(head as i32-a.words().len() as i32-1) as i16 as u16);
    let done=a.words().len();
    a.sop1("s_mov_b32",crate::OP_M0,S(9));
    a.vop1("v_movrels_b32",30,V(249));
    a.mubuf("buffer_store_dword",30,1,4,I(0),0,true,false);
    a.end();
    let mut code=a.words();code[skip]|=(done-skip-1) as u32;
    let expect=(0..lanes).map(|lane| {
        let mut regs=[0u32;256];regs[0]=lane;regs[1]=lane*4;regs[2]=lane&1;regs[3]=lane;
        for k in 0..bound.min(3) {
            regs[4]=1000+17*lane+k;
            if lane&1==0 {regs[(base as usize+k as usize)&255]=regs[4];}
        }
        regs[249u32.wrapping_add(index) as usize&255]
    }).collect();
    Case {name:format!("bounded relative destinations, wave{} base{base} bound{bound} index{index}",lanes),wave64,waves:1,lds:0,code,input:vec![bound,index],expect,slots:vec![]}
}
